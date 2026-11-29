#!/usr/bin/env python3
"""Cross-validation of the distance-matching probe with held-out configurations.

Motivation (reviewer question): "Were the linear probes trained and evaluated using
cross-validation with held-out configurations?"

The per-disk logistic probes in the paper are already cross-validated (LOO for the
toy SEP token, stratified 80/20 for move tokens, 5-fold sklearn CV for the LRMs).
The distance-matching probe (Eq. 1) was originally trained and evaluated on the full
set of 81 configurations. This script re-runs that probe under a proper K-fold
protocol over *configurations*:

  - each fold holds out a subset of the 81 states;
  - the probe (nn.Linear(d -> 2), identical to the paper) is trained ONLY on
    pairwise distances among training states;
  - the FROZEN probe is applied to held-out states and evaluated on
      (a) held-out pairs: pairs with at least one member in the held-out fold
          (Spearman rho / Pearson r between predicted and true graph distance),
      (b) held-out nearest-state accuracy: for each held-out state, its nearest
          neighbour in the 2D embedding among all other states must be a true
          graph neighbour.

For reference, each run also trains a "full" probe on all states with the original
in-sample protocol, reproducing the paper's numbers (sanity check), and reports
in-sample metrics for each fold's probe.

Data sources (all reuse previously extracted activations; no GPU model needed):
  --mode lrm_pos_a   --hidden outputs/<model>_probe/hidden_states.pt
      Position A (final prompt token), 81 states, per-layer (81, d) tensors.
  --mode generation  --hidden outputs/<model>_probe_generation/generation_hidden_states.pt
      Positions A/B/C through generation. Position C vectors are averaged per
      true state (as in probe_qwen_generation.py) before CV.
  --mode toy         --checkpoint toh_transformer/checkpoints/n4/epoch_0050.pt
      SEP-token activations of the toy Transformer, extracted on the fly
      (small model, CPU-friendly).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict, deque
from itertools import product
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr

State = Tuple[int, ...]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="K-fold CV of distance-matching probe over configurations")
    p.add_argument("--mode", choices=["lrm_pos_a", "generation", "toy"], required=True)
    p.add_argument("--hidden", type=str, default=None,
                   help="Path to hidden_states.pt (lrm_pos_a) or generation_hidden_states.pt (generation)")
    p.add_argument("--checkpoint", type=str, default=None, help="Toy Transformer checkpoint (toy mode)")
    p.add_argument("--toy_n_disks", type=int, default=4)
    p.add_argument("--name", type=str, default=None, help="Run name (output subdir); defaults per mode")
    p.add_argument("--output_dir", type=str, default="outputs/probe_cv")
    p.add_argument("--positions", type=str, default="A,B,C", help="Positions to CV (generation mode)")
    p.add_argument("--layers", type=str, default=None, help="Comma-separated layer ids to probe (default: all)")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--cv_seeds", type=str, default="0,1,2", help="Fold-shuffle seeds; results aggregated over all (seed, fold) replicates")
    p.add_argument("--epochs", type=int, default=2000, help="Probe training epochs (same as paper)")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--probe_seed", type=int, default=42, help="Init seed for the probe itself (fixed across folds)")
    p.add_argument("--probe_dim", type=int, default=2,
                   help="Output dimension of the probe (rank-k distance probe; paper used 2)")
    p.add_argument("--per_disk_cv", action="store_true",
                   help="Also compute cross-validated per-disk logistic accuracy (LOO for n<=128)")
    p.add_argument("--skip_full_probe", action="store_true", help="Skip the full-data in-sample reference probe")
    return p.parse_args()


# ── ToH graph (self-contained; mirrors probe.py) ──────────────────────────────

def enumerate_states(n_disks: int) -> List[State]:
    return [tuple(int(v) for v in s) for s in product(range(3), repeat=n_disks)]


def legal_neighbors(state: State) -> List[State]:
    n = len(state)
    tops: List[int | None] = [None, None, None]
    for disk in range(1, n + 1):
        peg = int(state[disk - 1])
        if tops[peg] is None:
            tops[peg] = disk
    out: List[State] = []
    for src in range(3):
        if tops[src] is None:
            continue
        for dst in range(3):
            if src != dst and (tops[dst] is None or tops[src] < tops[dst]):
                nxt = list(state)
                nxt[tops[src] - 1] = dst
                out.append(tuple(nxt))
    return out


def build_graph(n_disks: int) -> Tuple[List[State], np.ndarray, List[Set[int]]]:
    states = enumerate_states(n_disks)
    idx = {s: i for i, s in enumerate(states)}
    adj: List[List[int]] = [[] for _ in states]
    for i, s in enumerate(states):
        for nbr in legal_neighbors(s):
            adj[i].append(idx[nbr])
    n = len(states)
    dist = np.zeros((n, n), dtype=np.float32)
    for src in range(n):
        seen = np.zeros(n, bool)
        seen[src] = True
        q = deque([src])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    dist[src, v] = dist[src, u] + 1.0
                    q.append(v)
    nbrs = [set(a) for a in adj]
    return states, dist, nbrs


# ── Probe (identical family to the paper's Eq. 1 probe) ───────────────────────

def train_probe_on_pairs(
    x: torch.Tensor,          # (n_train, d)
    true_dist_norm: torch.Tensor,  # (n_train, n_train), normalized
    epochs: int,
    lr: float,
    device: torch.device,
    seed: int,
    dim: int = 2,
) -> nn.Linear:
    torch.manual_seed(seed)
    probe = nn.Linear(x.shape[1], dim, bias=True).to(device)
    opt = torch.optim.Adam(probe.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        z = probe(x)
        loss = torch.mean((torch.cdist(z, z, p=2) - true_dist_norm) ** 2)
        loss.backward()
        opt.step()
    return probe


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64) - a.mean()
    b = b.astype(np.float64) - b.mean()
    den = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    return float(np.sum(a * b) / den) if den > 0 else float("nan")


# ── CV core ────────────────────────────────────────────────────────────────────

def eval_coords(
    coords: np.ndarray,       # (n, 2), frozen-probe embeddings of ALL n states
    sub_dist: np.ndarray,     # (n, n) true graph distances among present states
    sub_nbrs: List[Set[int]], # graph neighbours intersected with present states
    val_mask: np.ndarray,     # (n,) bool: held-out states
) -> Dict[str, float]:
    n = coords.shape[0]
    pred = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    ui, uj = np.triu_indices(n, k=1)
    pred_p, true_p = pred[ui, uj], sub_dist[ui, uj]

    held = val_mask[ui] | val_mask[uj]          # >= one member held out
    insample = ~held                            # both members in training set

    rho_h, _ = spearmanr(pred_p[held], true_p[held])
    rho_i, _ = spearmanr(pred_p[insample], true_p[insample])

    # Held-out nearest-state accuracy: nearest among ALL other present states.
    correct, total = 0, 0
    for i in np.where(val_mask)[0]:
        row = pred[i].copy()
        row[i] = np.inf
        nn_idx = int(np.argmin(row))
        if sub_nbrs[i]:  # only scoreable if >=1 true neighbour is present
            correct += int(nn_idx in sub_nbrs[i])
            total += 1
    ns_h = correct / total if total else float("nan")

    return {
        "spearman_heldout": float(rho_h),
        "pearson_heldout": pearson(pred_p[held], true_p[held]),
        "spearman_insample_pairs": float(rho_i),
        "pearson_insample_pairs": pearson(pred_p[insample], true_p[insample]),
        "ns_acc_heldout": float(ns_h),
        "n_heldout_states": int(val_mask.sum()),
        "n_heldout_pairs": int(held.sum()),
    }


def run_cv(
    x_all: np.ndarray,        # (n, d) float32, one row per present state
    state_idxs: List[int],    # global state index of each row
    true_dist: np.ndarray,    # (81, 81) global
    nbrs: List[Set[int]],     # global neighbour sets
    folds: int,
    seeds: Sequence[int],
    epochs: int,
    lr: float,
    device: torch.device,
    probe_seed: int,
    probe_dim: int = 2,
) -> Dict[str, object]:
    n = len(state_idxs)
    sub_dist = true_dist[np.ix_(state_idxs, state_idxs)]
    present = set(state_idxs)
    pos = {g: i for i, g in enumerate(state_idxs)}
    sub_nbrs = [{pos[j] for j in nbrs[g] if j in present} for g in state_idxs]

    x_t = torch.tensor(x_all, dtype=torch.float32, device=device)

    replicates: List[Dict[str, object]] = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        for f, val_idx in enumerate(np.array_split(perm, folds)):
            val_mask = np.zeros(n, bool)
            val_mask[val_idx] = True
            train_idx = np.where(~val_mask)[0]

            # Train ONLY on train-train pairs (normalization from train pairs).
            tr_dist = sub_dist[np.ix_(train_idx, train_idx)]
            mu, sd = float(tr_dist.mean()), float(tr_dist.std())
            sd = sd if sd > 1e-8 else 1.0
            tr_norm = torch.tensor((tr_dist - mu) / sd, dtype=torch.float32, device=device)

            t0 = time.time()
            probe = train_probe_on_pairs(
                x=x_t[train_idx], true_dist_norm=tr_norm,
                epochs=epochs, lr=lr, device=device, seed=probe_seed + f,
                dim=probe_dim,
            )
            with torch.no_grad():
                coords = probe(x_t).cpu().numpy().astype(np.float32)

            res = eval_coords(coords, sub_dist, sub_nbrs, val_mask)
            res.update({"seed": seed, "fold": f, "train_time_s": round(time.time() - t0, 1)})
            replicates.append(res)
            print(f"    seed={seed} fold={f} (held-out {res['n_heldout_states']:2d} states, "
                  f"{res['n_heldout_pairs']:5d} pairs): "
                  f"rho_h={res['spearman_heldout']:.4f} r_h={res['pearson_heldout']:.4f} "
                  f"NS_h={res['ns_acc_heldout']:.3f}  [{res['train_time_s']}s]")

    def agg(key: str) -> Tuple[float, float]:
        vals = np.array([r[key] for r in replicates], dtype=np.float64)
        return float(vals.mean()), float(vals.std())

    summary = {
        "n_states": n,
        "folds": folds,
        "seeds": list(seeds),
        "epochs": epochs,
        "probe_dim": probe_dim,
        "n_replicates": len(replicates),
        "heldout": {k: {"mean": agg(k)[0], "std": agg(k)[1]} for k in
                    ["spearman_heldout", "pearson_heldout", "ns_acc_heldout",
                     "spearman_insample_pairs", "pearson_insample_pairs"]},
        "replicates": replicates,
    }
    return summary


def full_probe_reference(
    x_all: np.ndarray,
    state_idxs: List[int],
    true_dist: np.ndarray,
    nbrs: List[Set[int]],
    epochs: int,
    lr: float,
    device: torch.device,
    probe_seed: int,
    probe_dim: int = 2,
) -> Dict[str, float]:
    """Original in-sample protocol (train & evaluate on all states) — sanity check
    against the paper's reported numbers."""
    n = len(state_idxs)
    sub_dist = true_dist[np.ix_(state_idxs, state_idxs)]
    present = set(state_idxs)
    pos = {g: i for i, g in enumerate(state_idxs)}
    sub_nbrs = [{pos[j] for j in nbrs[g] if j in present} for g in state_idxs]

    mu, sd = float(sub_dist.mean()), float(sub_dist.std())
    y = torch.tensor((sub_dist - mu) / sd, dtype=torch.float32, device=device)
    x_t = torch.tensor(x_all, dtype=torch.float32, device=device)
    probe = train_probe_on_pairs(x_t, y, epochs, lr, device, probe_seed, dim=probe_dim)
    with torch.no_grad():
        coords = probe(x_t).cpu().numpy().astype(np.float32)

    val_mask = np.zeros(n, bool)  # all pairs in-sample
    res = eval_coords(coords, sub_dist, sub_nbrs, val_mask)
    out = {
        "spearman": res["spearman_insample_pairs"],
        "pearson": res["pearson_insample_pairs"],
        "probe_dim": probe_dim,
    }
    # full-set NS accuracy (same as original evaluate_probe)
    pred = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    correct = sum(int(np.argmin(np.where(np.arange(n) == i, np.inf, pred[i]))) in sub_nbrs[i]
                  for i in range(n))
    out["ns_acc"] = correct / n
    return out


# ── Data loading ───────────────────────────────────────────────────────────────

def load_lrm_pos_a(path: Path) -> Tuple[List[State], Dict[int, Tuple[np.ndarray, List[int]]]]:
    d = torch.load(path, map_location="cpu", weights_only=False)
    states = [tuple(int(v) for v in s) for s in d["states"]]
    out = {}
    for layer, vecs in d["hidden_states"].items():
        out[int(layer)] = (vecs.numpy().astype(np.float32), list(range(len(states))))
    return states, out


def load_generation(path: Path, positions: Sequence[str]) -> Tuple[List[State], Dict[Tuple[str, int], Tuple[np.ndarray, List[int]]]]:
    d = torch.load(path, map_location="cpu", weights_only=False)
    states = [tuple(int(v) for v in s) for s in d["states"]]
    state_to_idx = {s: i for i, s in enumerate(states)}
    out: Dict[Tuple[str, int], Tuple[np.ndarray, List[int]]] = {}
    for pos in positions:
        key = f"pos_{pos}"
        if key not in d or not d[key]:
            print(f"[WARN] {key} empty/missing in {path}; skipping")
            continue
        for layer, entries in d[key].items():
            if pos == "C":
                # average per true state (mirrors probe_qwen_generation.py)
                grouped: Dict[State, List[torch.Tensor]] = defaultdict(list)
                for true_st, vec in entries:
                    grouped[tuple(int(v) for v in true_st)].append(vec)
                valid = sorted((s for s in grouped if s in state_to_idx),
                               key=lambda s: state_to_idx[s])
                if len(valid) < 4:
                    continue
                x = torch.stack([torch.stack(grouped[s]).mean(0) for s in valid]).numpy().astype(np.float32)
                idxs = [state_to_idx[s] for s in valid]
            else:
                idxs = [int(i) for i, _ in entries]
                if len(set(idxs)) != len(idxs):
                    print(f"[WARN] pos {pos} layer {layer}: duplicate states; averaging")
                    grouped2: Dict[int, List[torch.Tensor]] = defaultdict(list)
                    for i, v in entries:
                        grouped2[int(i)].append(v)
                    idxs = sorted(grouped2)
                    x = torch.stack([torch.stack(grouped2[i]).mean(0) for i in idxs]).numpy().astype(np.float32)
                else:
                    x = torch.stack([v for _, v in entries]).numpy().astype(np.float32)
            out[(pos, int(layer))] = (x, idxs)
    return states, out


def load_toy_sep(checkpoint: Path, n_disks: int, device_str: str) -> Tuple[List[State], Dict[int, Tuple[np.ndarray, List[int]]]]:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from toh_transformer import utils as toh_utils
    from toh_transformer.probe import confirm_tokenizer_mapping, extract_layer_activations

    device = torch.device(device_str)
    model = toh_utils.load_model(checkpoint_path=checkpoint, n_disks=n_disks, device=device)
    vocab = confirm_tokenizer_mapping()
    states = enumerate_states(n_disks)
    acts = extract_layer_activations(model, states, vocab, n_disks, device)  # {layer: (81, d)}
    out = {int(l): (v.numpy().astype(np.float32), list(range(len(states)))) for l, v in acts.items()}
    return states, out


# ── Cross-validated per-disk logistic probes (the paper's CV'd protocol) ──────

def per_disk_cv_accuracy(
    x_all: np.ndarray,
    state_idxs: List[int],
    all_states: List[State],
    n_disks: int,
    loo_threshold: int = 128,
) -> List[float]:
    """Per-disk peg-classification accuracy under cross-validation.
    LeaveOneOut for small n (matching the toy SEP protocol in
    representation_analysis.py), stratified 5-fold otherwise (matching
    probe_qwen_generation.py)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import LeaveOneOut, StratifiedKFold, cross_val_score
    from sklearn.preprocessing import StandardScaler

    X = StandardScaler().fit_transform(x_all)
    y_all = np.array([[int(v) for v in all_states[g]] for g in state_idxs])
    accs: List[float] = []
    for disk in range(n_disks):
        y = y_all[:, disk]
        clf = LogisticRegression(max_iter=1000, C=1.0)
        if X.shape[0] <= loo_threshold:
            scores = cross_val_score(clf, X, y, cv=LeaveOneOut(),
                                     scoring="accuracy", n_jobs=4)
        else:
            scores = cross_val_score(clf, X, y,
                                     cv=StratifiedKFold(5, shuffle=True, random_state=0),
                                     scoring="accuracy", n_jobs=4)
        accs.append(float(scores.mean()))
    return accs


# ── Reporting ──────────────────────────────────────────────────────────────────

def print_table(rows: List[Dict[str, object]], title: str) -> None:
    print(f"\n### {title}")
    print(f"{'key':>10} | {'n':>3} | {'full rho (insample)':>20} | "
          f"{'heldout rho':>22} | {'heldout r':>20} | {'heldout NS acc':>22}")
    print("-" * 112)
    for r in rows:
        h = r["cv"]["heldout"]
        full = r.get("full", {})
        fr = f"{full.get('spearman', float('nan')):.3f}" if full else "  -  "
        print(f"{str(r['key']):>10} | {r['cv']['n_states']:3d} | {fr:>20} | "
              f"{h['spearman_heldout']['mean']:.3f} ± {h['spearman_heldout']['std']:.3f}   | "
              f"{h['pearson_heldout']['mean']:.3f} ± {h['pearson_heldout']['std']:.3f} | "
              f"{h['ns_acc_heldout']['mean']:.3f} ± {h['ns_acc_heldout']['std']:.3f}")


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(max(1, min(16, torch.get_num_threads())))

    if args.mode == "toy":
        assert args.checkpoint, "--checkpoint required for toy mode"
        states, datasets = load_toy_sep(Path(args.checkpoint), args.toy_n_disks, args.device)
        name = args.name or f"toy_{Path(args.checkpoint).stem}"
    elif args.mode == "lrm_pos_a":
        assert args.hidden, "--hidden required for lrm_pos_a mode"
        states, datasets = load_lrm_pos_a(Path(args.hidden))
        name = args.name or Path(args.hidden).parent.name
    else:
        assert args.hidden, "--hidden required for generation mode"
        positions = [p.strip().upper() for p in args.positions.split(",") if p.strip()]
        states, datasets = load_generation(Path(args.hidden), positions)
        name = args.name or f"{Path(args.hidden).parent.name}_gen"

    _, true_dist, nbrs = build_graph(len(states[0]))
    seeds = [int(s) for s in args.cv_seeds.split(",") if s.strip()]

    layer_filter = None
    if args.layers:
        layer_filter = {int(x) for x in args.layers.split(",") if x.strip()}

    out_dir = Path(args.output_dir) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows: List[Dict[str, object]] = []
    for key, (x, idxs) in sorted(datasets.items(), key=lambda kv: str(kv[0])):
        if layer_filter is not None:
            layer = key if isinstance(key, int) else key[1]
            if layer not in layer_filter:
                continue
        print(f"\n[INFO] CV for {key} ({x.shape[0]} states, dim {x.shape[1]}, probe_dim {args.probe_dim})")
        cv = run_cv(x, idxs, true_dist, nbrs, args.folds, seeds,
                    args.epochs, args.lr, device, args.probe_seed,
                    probe_dim=args.probe_dim)
        full = None
        if not args.skip_full_probe:
            full = full_probe_reference(x, idxs, true_dist, nbrs,
                                        args.epochs, args.lr, device, args.probe_seed,
                                        probe_dim=args.probe_dim)
            print(f"    full-data reference (original protocol, k={args.probe_dim}): "
                  f"rho={full['spearman']:.4f} r={full['pearson']:.4f} NS={full['ns_acc']:.3f}")
        disk_accs = None
        if args.per_disk_cv:
            disk_accs = per_disk_cv_accuracy(x, idxs, states, len(states[0]))
            print(f"    per-disk CV accuracy: {[f'{a:.3f}' for a in disk_accs]}")
        row = {"key": key, "cv": cv, "full": full, "per_disk_cv": disk_accs}
        all_rows.append(row)

        # incremental save so long runs can be inspected mid-way
        (out_dir / "cv_results.json").write_text(
            json.dumps({"name": name, "mode": args.mode, "rows": all_rows}, indent=2),
            encoding="utf-8")

    print_table(all_rows, f"Held-out-configuration CV — {name} "
                          f"({args.folds}-fold, seeds {list(seeds)}, {args.epochs} epochs, "
                          f"probe_dim={args.probe_dim})")
    print(f"\n[INFO] Results saved to {out_dir / 'cv_results.json'}")


if __name__ == "__main__":
    main()
