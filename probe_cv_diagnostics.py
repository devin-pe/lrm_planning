#!/usr/bin/env python3
"""Diagnostics for the held-out CV collapse of the distance-matching probe.

Separates three explanations for the gap between the paper's in-sample
rho (~0.935, NS=1.0) and held-out-configuration CV rho (~0.55, NS~0.15):

  D1  Seed sensitivity of the FULL probe: train on all 81 states with many
      init seeds; if in-sample rho varies widely, the 0.935 is partly a
      lucky draw and fold-vs-full comparisons are confounded by init.

  D2  Restarts for FOLD probes: per fold, train with many init seeds and keep
      the best by TRAIN-pair Spearman. If best-train-fit probes still fail on
      held-out pairs, the gap is genuine overfitting, not undertraining.

  D3  Shuffled-label control: relabel states with a random permutation and
      train the full probe on the shuffled distances. In-sample rho under
      shuffled labels quantifies how much spurious correlation the
      in-sample protocol can manufacture (should be ~0 for an honest
      protocol; any value > 0 is pure overfitting capacity).

  D4  Train-size curve: held-out rho as a function of the number of training
      configurations (with a fixed held-out set).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr

from probe_cv import build_graph, load_lrm_pos_a, train_probe_on_pairs, pearson


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Distance-probe CV diagnostics")
    p.add_argument("--hidden", type=str, required=True, help="hidden_states.pt (lrm_pos_a schema)")
    p.add_argument("--layer", type=int, default=32)
    p.add_argument("--output", type=str, required=True)
    p.add_argument("--full_seeds", type=int, default=20, help="init seeds for D1")
    p.add_argument("--restarts", type=int, default=10, help="restart seeds per fold for D2")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--fold_seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--epochs_long", type=int, default=6000, help="long-training variant for D2")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--shuffle_seeds", type=int, default=5, help="shuffles for D3")
    p.add_argument("--train_sizes", type=str, default="27,54,65",
                   help="training-set sizes for D4 (held-out set fixed)")
    p.add_argument("--stages", type=str, default="D1,D2,D3,D4",
                   help="Comma-separated diagnostics to run (D1 seed sweep, "
                        "D2 fold restarts, D3 shuffled labels, D4 train-size)")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def fit_and_eval(
    x_all: torch.Tensor,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    sub_dist: np.ndarray,
    init_seed: int,
    epochs: int,
    lr: float,
    device: torch.device,
) -> Dict[str, float]:
    """Train probe on train-train pairs; return train-pair and held-out-pair rho."""
    n = x_all.shape[0]
    tr = sub_dist[np.ix_(train_idx, train_idx)]
    mu, sd = float(tr.mean()), float(tr.std())
    sd = sd if sd > 1e-8 else 1.0
    tr_norm = torch.tensor((tr - mu) / sd, dtype=torch.float32, device=device)
    probe = train_probe_on_pairs(x_all[train_idx], tr_norm, epochs, lr, device, init_seed)
    with torch.no_grad():
        coords = probe(x_all).cpu().numpy().astype(np.float32)
    pred = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    ui, uj = np.triu_indices(n, k=1)
    pred_p, true_p = pred[ui, uj], sub_dist[ui, uj]
    val_mask = np.zeros(n, bool)
    val_mask[val_idx] = True
    held = val_mask[ui] | val_mask[uj]
    ins = ~held
    rho_tr, _ = spearmanr(pred_p[ins], true_p[ins])
    rho_ho, _ = spearmanr(pred_p[held], true_p[held])
    return {"rho_train_pairs": float(rho_tr), "rho_heldout_pairs": float(rho_ho),
            "pearson_heldout": pearson(pred_p[held], true_p[held])}


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(max(1, min(16, torch.get_num_threads())))

    states, datasets = load_lrm_pos_a(Path(args.hidden))
    _, true_dist, _ = build_graph(len(states[0]))
    x, idxs = datasets[args.layer]
    n = len(idxs)
    sub_dist = true_dist[np.ix_(idxs, idxs)]
    x_all = torch.tensor(x, dtype=torch.float32, device=device)
    out: Dict[str, object] = {"layer": args.layer, "n_states": n}
    stages = {s.strip().upper() for s in args.stages.split(",") if s.strip()}

    # ── D1: full-probe seed sensitivity (train = all 81, eval in-sample) ──────
    print(f"[D1] full-probe seed sweep ({args.full_seeds} seeds, {args.epochs} epochs)")
    full_rhos = []
    if "D1" in stages:
        for s in range(args.full_seeds):
            r = fit_and_eval(x_all, np.arange(n), np.array([], dtype=int),
                            sub_dist, s, args.epochs, args.lr, device)
            full_rhos.append(r["rho_train_pairs"])
            print(f"  seed={s:2d}: in-sample rho={r['rho_train_pairs']:.4f}")
    if full_rhos:
        full_arr = np.array(full_rhos)
        out["D1_full_seed_sweep"] = {
            "rhos": full_rhos,
            "mean": float(full_arr.mean()), "std": float(full_arr.std()),
            "min": float(full_arr.min()), "max": float(full_arr.max()),
        }

    # ── D2: fold probes with restarts, best by train-pair rho ─────────────────
    print(f"[D2] fold probes with {args.restarts} restarts (+ long-training variant)")
    rng = np.random.default_rng(args.fold_seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, args.folds)
    d2 = []
    for f, val_idx in enumerate(folds if "D2" in stages else []):
        val_mask = np.zeros(n, bool)
        val_mask[val_idx] = True
        train_idx = np.where(~val_mask)[0]
        best, best_long = None, None
        for s in range(args.restarts):
            r = fit_and_eval(x_all, train_idx, val_idx, sub_dist,
                             1000 + s, args.epochs, args.lr, device)
            if best is None or r["rho_train_pairs"] > best["rho_train_pairs"]:
                best = r
            rl = fit_and_eval(x_all, train_idx, val_idx, sub_dist,
                              1000 + s, args.epochs_long, args.lr, device)
            if best_long is None or rl["rho_train_pairs"] > best_long["rho_train_pairs"]:
                best_long = rl
        d2.append({"fold": f, "best": best, "best_long": best_long})
        print(f"  fold={f}: best train rho={best['rho_train_pairs']:.4f} -> heldout "
              f"{best['rho_heldout_pairs']:.4f} | long: train {best_long['rho_train_pairs']:.4f} "
              f"-> heldout {best_long['rho_heldout_pairs']:.4f}")
    out["D2_fold_restarts"] = d2

    # ── D3: shuffled-label control (train = all 81, shuffled distances) ───────
    print(f"[D3] shuffled-label control ({args.shuffle_seeds} shuffles)")
    shuf_rhos = []
    for s in range(args.shuffle_seeds if "D3" in stages else 0):
        rs = np.random.default_rng(500 + s)
        pi = rs.permutation(n)
        shuf_dist = sub_dist[np.ix_(pi, pi)]  # consistent relabeling
        r = fit_and_eval(x_all, np.arange(n), np.array([], dtype=int),
                         shuf_dist, s, args.epochs, args.lr, device)
        shuf_rhos.append(r["rho_train_pairs"])
        print(f"  shuffle={s}: in-sample rho={r['rho_train_pairs']:.4f}")
    if shuf_rhos:
        out["D3_shuffled_control"] = {"rhos": shuf_rhos, "mean": float(np.mean(shuf_rhos)),
                                      "max": float(np.max(shuf_rhos))}

    # ── D4: held-out rho vs training-set size ─────────────────────────────────
    print(f"[D4] train-size curve (held-out set fixed)")
    rng4 = np.random.default_rng(args.fold_seed)
    perm4 = rng4.permutation(n)
    val_idx = perm4[:16]
    train_pool = perm4[16:]
    d4 = []
    for size in ([int(s) for s in args.train_sizes.split(",")] if "D4" in stages else []):
        train_idx = train_pool[:size]
        # restarts, keep best train fit
        best = None
        for s in range(max(3, args.restarts // 2)):
            r = fit_and_eval(x_all, train_idx, val_idx, sub_dist,
                             2000 + s, args.epochs, args.lr, device)
            if best is None or r["rho_train_pairs"] > best["rho_train_pairs"]:
                best = r
        d4.append({"n_train": size, **best})
        print(f"  n_train={size:3d}: train rho={best['rho_train_pairs']:.4f} "
              f"heldout rho={best['rho_heldout_pairs']:.4f}")
    out["D4_train_size"] = d4

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[INFO] saved {args.output}")


if __name__ == "__main__":
    main()
