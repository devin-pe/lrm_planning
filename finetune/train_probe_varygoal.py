#!/usr/bin/env python3
"""Train a 2D distance-matching probe at decoder MODULE 28 on the VARYING-GOAL
train split (Path B in-distribution).

Unlike probe.py (which enumerates the 81 FIXED-GOAL states), this trains the
frozen probe on the actual varying-goal problems used for the geometric-loss
LoRA fine-tune, so the probe is in-distribution for Path B.

The geometric target between two examples i,j is the graph shortest-path
distance between their INITIAL states s_I, read out of the 81x81 normalized
graph-distance matrix. The probe (nn.Linear(5120, 2)) is trained with the
pairwise distance-matching loss (reused from probe.train_distance_probe).

All model / GPU work lives inside main(); importing this module needs no GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# Reuse probe.py utilities — do NOT reimplement.
from probe import (  # noqa: E402
    build_graph_and_distances,
    enumerate_states,
    evaluate_layer,  # noqa: F401  (imported per spec; available for downstream use)
    extract_hidden_states_last_prompt_token,
    normalize_distances,
    state_tuple_to_pegs,  # noqa: F401  (imported per spec)
    train_distance_probe,
)

N_DISKS = 4
HIDDEN_SIZE = 5120


# ══════════════════════════════════════════════════════════════════════════════
# Data helpers (CPU-only; safe at import time)
# ══════════════════════════════════════════════════════════════════════════════

def load_rows(path: Path) -> List[dict]:
    rows: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def subsample(rows: List[dict], max_n: int, seed: int) -> List[dict]:
    """Deterministically subsample rows to at most max_n (0 = keep all)."""
    if max_n is None or max_n <= 0 or max_n >= len(rows):
        return list(rows)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(rows), size=max_n, replace=False)
    idx.sort()
    return [rows[int(i)] for i in idx]


def build_prompt_from_row(tokenizer, row: dict) -> str:
    """Chat-templated prompt string for a varying-goal row (matches probe.py)."""
    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": row["system_prompt"]},
            {"role": "user", "content": row["user_prompt"]},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


def build_target_matrix(
    rows: Sequence[dict],
    norm_matrix: np.ndarray,
    state_to_idx: Dict[Tuple[int, ...], int],
) -> np.ndarray:
    """N×N normalized graph-distance target, indexing the 81x81 matrix by each
    row's INITIAL state s_I."""
    idxs = [state_to_idx[tuple(int(v) for v in r["s_I"])] for r in rows]
    idxs = np.asarray(idxs, dtype=np.int64)
    return norm_matrix[np.ix_(idxs, idxs)].astype(np.float32)


def spearman_offdiag(coords: np.ndarray, true_dist_norm: np.ndarray) -> float:
    """Spearman rho between predicted and true OFF-DIAGONAL pairwise distances."""
    from scipy.stats import spearmanr

    pred = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    iu = np.triu_indices(pred.shape[0], k=1)
    rho, _ = spearmanr(pred[iu], true_dist_norm[iu])
    return float(rho)


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train a 2D distance probe at module 28 on the varying-goal train split."
    )
    p.add_argument("--model_id", type=str, default="/scratch-shared/dpereira/qwen3.6-27b")
    p.add_argument("--output_dir", type=str, default="outputs/qwen_probe_module28_vg")
    p.add_argument("--data_dir", type=str, default="hanoi_data")
    p.add_argument("--train_file", type=str, default="train.jsonl")
    p.add_argument("--eval_file", type=str, default="test.jsonl")
    p.add_argument("--geometric_layer", type=int, default=28,
                   help="0-indexed decoder MODULE whose output feeds the probe.")
    p.add_argument("--max_train", type=int, default=2000,
                   help="Subsample this many train rows (fixed seed). 0 = all 5184.")
    p.add_argument("--max_eval", type=int, default=512)
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=8,
                   help="Batch size for activation extraction (not probe training).")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
# Main (all model / GPU work here)
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # ── graph distances (81 nodes) ───────────────────────────────────────────
    states = enumerate_states(N_DISKS)
    if len(states) != 81:
        raise RuntimeError(f"Expected 81 states, got {len(states)}")
    state_to_idx = {s: i for i, s in enumerate(states)}
    true_dist, _edges, _neighbors = build_graph_and_distances(states, N_DISKS)
    norm_matrix, dist_mu, dist_std = normalize_distances(true_dist)  # (81,81)

    # ── data ─────────────────────────────────────────────────────────────────
    train_rows = load_rows(data_dir / args.train_file)
    eval_rows = load_rows(data_dir / args.eval_file)
    train_rows = subsample(train_rows, args.max_train, args.seed)
    eval_rows = subsample(eval_rows, args.max_eval, args.seed)
    n_train = len(train_rows)
    n_eval = len(eval_rows)
    print(f"[INFO] train rows={n_train} (max_train={args.max_train}), "
          f"eval rows={n_eval} (max_eval={args.max_eval})")

    # ── model / tokenizer ────────────────────────────────────────────────────
    print("[INFO] Loading tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[INFO] Loading {args.model_id} on {device} in bf16")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
    )
    model.eval()

    train_prompts = [build_prompt_from_row(tokenizer, r) for r in train_rows]
    eval_prompts = [build_prompt_from_row(tokenizer, r) for r in eval_rows]

    # ── extract module-28 last-prompt-token activations ──────────────────────
    # extract_hidden_states_last_prompt_token is 1-indexed and hooks
    # layers_list[l-1]; module 28 (0-indexed) == internal 1-based id 29.
    gl = args.geometric_layer
    lid = gl + 1
    print(f"[INFO] Extracting module {gl} (internal 1-based id {lid}) last-token activations")
    train_x = extract_hidden_states_last_prompt_token(
        model=model, tokenizer=tokenizer, prompts=train_prompts,
        layer_ids_1based=[lid], device=device,
        batch_size=args.batch_size, hidden_size=HIDDEN_SIZE,
    )[lid]
    eval_x = extract_hidden_states_last_prompt_token(
        model=model, tokenizer=tokenizer, prompts=eval_prompts,
        layer_ids_1based=[lid], device=device,
        batch_size=args.batch_size, hidden_size=HIDDEN_SIZE,
    )[lid]

    # ── build targets and train the probe ────────────────────────────────────
    train_td_np = build_target_matrix(train_rows, norm_matrix, state_to_idx)
    train_td = torch.tensor(train_td_np, dtype=torch.float32)

    print("[INFO] Training distance-matching probe")
    probe, coords, probe_loss = train_distance_probe(
        x=train_x, true_dist_norm=train_td,
        epochs=args.epochs, lr=args.lr, device=device,
    )

    train_rho = spearman_offdiag(coords, train_td_np)

    # ── eval Spearman ────────────────────────────────────────────────────────
    eval_td_np = build_target_matrix(eval_rows, norm_matrix, state_to_idx)
    with torch.no_grad():
        eval_coords = probe(eval_x.to(device)).detach().cpu().numpy().astype(np.float32)
    eval_rho = spearman_offdiag(eval_coords, eval_td_np)

    print(f"[INFO] probe_loss={probe_loss:.6f} "
          f"train_spearman={train_rho:.4f} eval_spearman={eval_rho:.4f}")

    # ── save probe checkpoint (probe.py convention) ──────────────────────────
    probe_path = out_dir / f"probe_layer_{gl}.pt"
    torch.save(
        {
            "layer": gl,
            "state_dict": probe.state_dict(),
            "trained_on": "varying_goal_train",
            "n_train": n_train,
            "model_id": args.model_id,
        },
        probe_path,
    )
    print(f"[INFO] saved probe to {probe_path}")

    # ── summary json ─────────────────────────────────────────────────────────
    summary = {
        "model_id": args.model_id,
        "geometric_layer": gl,
        "trained_on": "varying_goal_train",
        "n_train": n_train,
        "n_eval": n_eval,
        "max_train": args.max_train,
        "max_eval": args.max_eval,
        "epochs": args.epochs,
        "lr": args.lr,
        "seed": args.seed,
        "distance_normalization": {"mean": dist_mu, "std": dist_std},
        "probe_loss": float(probe_loss),
        "train_spearman_rho": train_rho,
        "eval_spearman_rho": eval_rho,
        "probe_checkpoint": str(probe_path),
    }
    (out_dir / "probe_summary_vg.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[INFO] wrote {out_dir / 'probe_summary_vg.json'}")


if __name__ == "__main__":
    main()
