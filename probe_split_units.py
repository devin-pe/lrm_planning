#!/usr/bin/env python3
"""Per-disk probes under different split units: samples vs configurations vs trajectories.

Motivation (reviewer question): "Were probe training and evaluation separated by
configurations or trajectories? Please clarify the splits and regularization."

As submitted, the per-disk logistic probes were cross-validated over *samples*
(individual activations):
  - Position A / toy SEP: one activation per configuration, so the sample split
    IS a configuration split (and each problem is a distinct configuration, so
    configuration = trajectory there).
  - Position B: one activation per problem (the token before the final move
    list), so configuration = trajectory = sample.
  - Position C: one activation per MOVE TOKEN, pooled across the 81 generation
    trajectories. The as-submitted StratifiedKFold(5) split individual tokens,
    so the same configuration (from different trajectories) AND the same
    trajectory (different move tokens) could appear on both sides.

This script re-runs the Position-C per-disk probes (and A/B for reference) under
three split units on the saved activations:
  - sample      : StratifiedKFold over individual activations   (as submitted)
  - config      : StratifiedGroupKFold grouped by true state      (held-out configs)
  - traj        : StratifiedGroupKFold grouped by problem        (held-out trajectories)

plus an L2-strength sweep (sklearn C) under each split unit, to show the per-disk
conclusions do not hinge on the regularization choice. Regularization as
submitted: LogisticRegression(C=1.0) => L2 penalty, lambda=1, on standardized
activations; the distance-matching probe is unregularized (see probe_cv.py).

Trajectory labels for Position C are recovered WITHOUT re-running the model: the
C entries were appended problem-by-problem in enumerate order, and within each
problem in move order, so re-parsing each problem's saved generated text with the
same move-tracking semantics as probe_qwen_generation.find_positions_C (pure
regex + symbolic replay; no tokenizer needed) reproduces the stored true-state
sequence exactly. The script VERIFIES this match and aborts loudly on divergence.

No GPU / large-model forward passes are needed; everything runs on saved
activations (outputs/<model>_probe_generation/generation_hidden_states.pt).

Usage (see jobs/probe_split_units.job):
  python probe_split_units.py \
    --hidden outputs/qwen_probe_generation/generation_hidden_states.pt \
    --generated_texts outputs/qwen_probe/generated_texts.json \
    --name qwen36_gen --output_dir outputs/probe_split_units
"""

from __future__ import annotations

import argparse
import json
import re
import time
from itertools import product
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

State = Tuple[int, ...]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Split-unit comparison for per-disk probes")
    p.add_argument("--hidden", type=str, required=True,
                   help="generation_hidden_states.pt from probe_qwen_generation.py")
    p.add_argument("--generated_texts", type=str, required=True,
                   help="generated_texts.json used to produce the hidden states")
    p.add_argument("--name", type=str, default=None, help="Output subdir (default: hidden's parent)")
    p.add_argument("--output_dir", type=str, default="outputs/probe_split_units")
    p.add_argument("--positions", type=str, default="A,B,C")
    p.add_argument("--layers", type=str, default=None, help="Comma-separated layer ids (default: all saved)")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--fold_seeds", type=str, default="0,1,2")
    p.add_argument("--l2_cs", type=str, default="0.01,0.1,1,10,100,10000",
                   help="sklearn C sweep (C = 1/lambda); 1.0 = as submitted")
    p.add_argument("--skip_l2_sweep", action="store_true")
    p.add_argument("--skip_submitted_check", action="store_true",
                  help="Skip the as-submitted unshuffled StratifiedKFold(5) replicate")
    p.add_argument("--n_jobs", type=int, default=4)
    return p.parse_args()


# ── ToH basics ────────────────────────────────────────────────────────────────

def enumerate_states(n_disks: int) -> List[State]:
    return [tuple(int(v) for v in s) for s in product(range(3), repeat=n_disks)]


def state_to_pegs(state: State) -> List[List[int]]:
    pegs: List[List[int]] = [[], [], []]
    for d in range(len(state), 0, -1):
        pegs[int(state[d - 1])].append(d)
    return pegs


def pegs_to_state(pegs: List[List[int]], n_disks: int) -> State:
    st = [0] * n_disks
    for p in range(3):
        for d in pegs[p]:
            st[d - 1] = p
    return tuple(int(v) for v in st)


# ── Trajectory-label reconstruction for Position C ──────────────────────────

def true_states_along(gen_text: str, start_state: State, n_disks: int) -> List[State]:
    """True intermediate states after each legal move of the LAST complete
    moves=[...] block, tracking symbolically from start_state — the same
    semantics as probe_qwen_generation.find_positions_C (token positions are
    not needed for the state sequence)."""
    last_block_text: Optional[str] = None
    for m in re.finditer(r"moves\s*=\s*\[", gen_text, re.IGNORECASE):
        bs = gen_text.find("[", m.start())
        if bs < 0:
            continue
        depth = 0
        for idx in range(bs, len(gen_text)):
            c = gen_text[idx]
            if c == "[":
                depth += 1
            elif c == "]":
                depth -= 1
                if depth == 0:
                    cand = gen_text[bs:idx + 1]
                    if cand != "[]":
                        last_block_text = cand
                    break
    if last_block_text is None:
        return []
    move_re = re.compile(r"\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]")
    pegs = state_to_pegs(start_state)
    out: List[State] = []
    for mm in move_re.finditer(last_block_text):
        disk, fp, tp = int(mm.group(1)), int(mm.group(2)), int(mm.group(3))
        if (1 <= disk <= n_disks and 0 <= fp <= 2 and 0 <= tp <= 2
                and pegs[fp] and pegs[fp][-1] == disk
                and (not pegs[tp] or pegs[tp][-1] > disk)):
            pegs[tp].append(pegs[fp].pop())
            out.append(pegs_to_state(pegs, n_disks))
        else:
            break  # stop tracking at the first illegal move
    return out


def reconstruct_c_trajectory_labels(
    states: Sequence[State],
    generated_texts: Dict[str, str],
    stored_c_true_states: Sequence[State],
    n_disks: int,
) -> np.ndarray:
    """Recover the problem (trajectory) index of every Position-C entry.

    The extraction loop appended C entries problem-by-problem (enumerate order,
    skipping problems without generated text) and within a problem in move
    order, so the concatenation of per-problem true-state sequences must equal
    the stored sequence. We verify that match exactly and abort otherwise."""
    recon: List[State] = []
    labels: List[int] = []
    per_problem: Dict[int, int] = {}
    for pi, s in enumerate(states):
        key = str(tuple(int(x) for x in s))
        gt = generated_texts.get(key, "")
        seq = true_states_along(gt, s, n_disks) if gt else []
        recon.extend(seq)
        labels.extend([pi] * len(seq))
        if seq:
            per_problem[pi] = len(seq)
    ok = recon == [tuple(int(v) for v in s) for s in stored_c_true_states]
    if not ok:
        for i, (a, b) in enumerate(zip(recon, stored_c_true_states)):
            if tuple(a) != tuple(b):
                raise RuntimeError(
                    f"C-entry trajectory reconstruction diverged at index {i}: "
                    f"reconstructed {a} vs stored {b}. Aborting rather than "
                    f"mislabelling split units.")
        raise RuntimeError(
            f"C-entry count mismatch: reconstructed {len(recon)} vs stored "
            f"{len(stored_c_true_states)} entries.")
    print(f"    [OK] trajectory labels verified: {len(recon)} C entries, "
          f"{len(per_problem)} trajectories, exact state-sequence match")
    return np.array(labels, dtype=np.int64)


# ── Per-disk CV under a split unit ───────────────────────────────────────────

def per_disk_cv(
    X: np.ndarray,
    y_disk: np.ndarray,
    groups: Optional[np.ndarray],
    folds: int,
    seed: int,
    C: float = 1.0,
    n_jobs: int = 4,
) -> float:
    """Mean held-out accuracy of the per-disk logistic probe (L2, inverse
    strength C) under one fold split. Standardization is fit on the training
    fold only (the as-submitted code standardized on the full set; the
    submitted-replicate below reproduces that protocol instead)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
    from sklearn.preprocessing import StandardScaler

    if groups is None:
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        splits = splitter.split(X, y_disk)
    else:
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
        splits = splitter.split(X, y_disk, groups=groups)

    accs = []
    for tr, te in splits:
        scaler = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000, C=C)
        clf.fit(scaler.transform(X[tr]), y_disk[tr])
        accs.append(float(clf.score(scaler.transform(X[te]), y_disk[te])))
    return float(np.mean(accs))


def submitted_replicate(X: np.ndarray, y_disk: np.ndarray, folds: int, C: float = 1.0,
                        n_jobs: int = 4) -> float:
    """As-submitted protocol exactly: StandardScaler fit on the FULL set
    (minor leakage in the scaling statistics), StratifiedKFold via cv=int
    (unshuffled), LogisticRegression(C=1.0, max_iter=1000).
    NOTE: as submitted, n_splits = min(5, n_classes) = 3 for peg labels,
    NOT 5 — see the call site."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.preprocessing import StandardScaler

    Xs = StandardScaler().fit_transform(X)
    clf = LogisticRegression(max_iter=1000, C=C)
    return float(cross_val_score(clf, Xs, y_disk, cv=folds,
                                 scoring="accuracy", n_jobs=n_jobs).mean())


def leakage_stats(groups_train_eval: Sequence[Tuple[np.ndarray, np.ndarray]]) -> Dict[str, float]:
    """Mean fraction of eval groups that also appear in train."""
    fracs = []
    for tr, te in groups_train_eval:
        if len(te) == 0:
            continue
        fracs.append(float(len(set(te.tolist()) & set(tr.tolist())) / len(set(te.tolist()))))
    return {"frac_eval_groups_in_train": float(np.mean(fracs)) if fracs else float("nan")}


def split_schemes(X: np.ndarray, y_disk: np.ndarray, groups: Optional[np.ndarray],
                  folds: int, seed: int):
    from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
    if groups is None:
        sp = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        return list(sp.split(X, y_disk))
    sp = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    return list(sp.split(X, y_disk, groups))


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    t0 = time.time()
    seeds = [int(s) for s in args.fold_seeds.split(",") if s.strip()]
    l2_cs = [float(c) for c in args.l2_cs.split(",") if c.strip()]
    positions = [p.strip().upper() for p in args.positions.split(",") if p.strip()]

    hidden_path = Path(args.hidden)
    name = args.name or hidden_path.parent.name
    d = torch.load(hidden_path, map_location="cpu", weights_only=False)
    states = [tuple(int(v) for v in s) for s in d["states"]]
    n_disks = len(states[0])
    n_states = len(states)
    state_to_idx = {s: i for i, s in enumerate(states)}
    layers_all = sorted(int(l) for l in d["layer_ids"])
    layers = ([int(x) for x in args.layers.split(",") if x.strip()]
              if args.layers else layers_all)

    print(f"[INFO] {name}: {n_states} configurations, n_disks={n_disks}, "
          f"saved layers={layers_all}, probing layers={layers}, "
          f"positions={positions}, folds={args.folds}, seeds={seeds}")

    with open(args.generated_texts) as f:
        generated_texts: Dict[str, str] = json.load(f)

    out_dir = Path(args.output_dir) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    meta: Dict[str, object] = {
        "name": name, "hidden": str(hidden_path),
        "generated_texts": args.generated_texts,
        "folds": args.folds, "seeds": seeds,
        "l2_cs": l2_cs, "n_disks": n_disks, "n_states": n_states,
        "positions": positions, "layers": layers,
    }

    for pos in positions:
        key = f"pos_{pos}"
        if key not in d or not d[key]:
            print(f"[WARN] {key} missing; skipping")
            continue
        # Verify trajectory reconstruction once (layer-independent labels).
        c_labels: Optional[np.ndarray] = None
        if pos == "C":
            stored_seq = [tuple(int(v) for v in s) for s, _ in d[key][layers_all[0]]]
            c_labels = reconstruct_c_trajectory_labels(
                states, generated_texts, stored_seq, n_disks)

        for layer in layers:
            entries = d[key][layer]
            if pos == "A" or pos == "B":
                prob_idx = np.array([int(i) for i, _ in entries])
                X = np.stack([v.numpy() for _, v in entries]).astype(np.float32)
                y_all = np.array([[int(v) for v in states[i]] for i in prob_idx])
                groups_cfg = prob_idx.copy()          # configuration == problem here
                groups_traj = prob_idx.copy()         # 1 activation per problem
                unit_groups = {"config": groups_cfg, "traj": groups_traj}
                n_samples = len(prob_idx)
            else:  # C: move tokens, many per trajectory
                true_states = [tuple(int(v) for v in s) for s, _ in entries]
                X = np.stack([v.numpy() for _, v in entries]).astype(np.float32)
                y_all = np.array([[int(v) for v in s] for s in true_states])
                groups_cfg = np.array([state_to_idx[s] for s in true_states])
                groups_traj = c_labels
                unit_groups = {"config": groups_cfg, "traj": groups_traj}
                n_samples = len(true_states)

            row: Dict[str, object] = {
                "position": pos, "layer": layer, "n_samples": n_samples,
                "n_configs": int(len(set(groups_cfg.tolist()))),
                "n_traj": int(len(set(groups_traj.tolist()))),
            }
            print(f"\n=== {name} | Position {pos} | layer {layer} | "
                  f"{n_samples} samples, {row['n_configs']} configs, {row['n_traj']} trajectories ===")

            # split units: sample (as submitted), config, traj
            for unit in ["sample", "config", "traj"]:
                groups = unit_groups.get(unit) if unit != "sample" else None
                per_disk_mean, per_disk_std = [], []
                for disk in range(n_disks):
                    accs = [per_disk_cv(X, y_all[:, disk], groups,
                                         args.folds, seed, C=1.0, n_jobs=args.n_jobs)
                            for seed in seeds]
                    per_disk_mean.append(float(np.mean(accs)))
                    per_disk_std.append(float(np.std(accs)))
                chance = [float(max(np.bincount(y_all[:, disk], minlength=3))
                                 / len(y_all[:, disk])) for disk in range(n_disks)]
                row[unit] = {"per_disk_mean": per_disk_mean,
                              "per_disk_std": per_disk_std,
                              "chance_majority": chance}
                print(f"  split={unit:6s} per-disk acc: "
                      + " ".join(f"D{k}={m:.3f}±{s:.3f}"
                                 for k, (m, s) in enumerate(zip(per_disk_mean, per_disk_std)))
                      + f"   chance(maj)={[f'{c:.2f}' for c in chance]}")

            # group-leakage diagnostics for grouped units
            for unit in ["config", "traj"]:
                groups = unit_groups[unit]
                fr = []
                for seed in seeds:
                    for tr, te in split_schemes(X, y_all[:, 0], groups, args.folds, seed):
                        te_g = groups[te]
                        tr_g = groups[tr]
                        fr.append(len(set(te_g.tolist()) & set(tr_g.tolist()))
                                  / max(1, len(set(te_g.tolist()))))
                row[f"{unit}_leak_frac_eval_groups_in_train"] = float(np.mean(fr))
            print(f"    leakage: frac of eval config-groups also in train="
                  f"{row['config_leak_frac_eval_groups_in_train']:.2f}, "
                  f"frac of eval traj-groups also in train="
                  f"{row['traj_leak_frac_eval_groups_in_train']:.2f}")

            # as-submitted replicate (global scaling, unshuffled StratifiedKFold,
            # n_splits = min(5, n_classes) = 3 as submitted)
            if not args.skip_submitted_check:
                rep = [submitted_replicate(X, y_all[:, disk], folds=3,
                                           n_jobs=args.n_jobs) for disk in range(n_disks)]
                row["submitted_replicate"] = rep
                print(f"  as-submitted StratifiedKFold(3, shuffle=False, "
                      f"C=1.0, global scaler): "
                      + " ".join(f"D{k}={a:.3f}" for k, a in enumerate(rep)))

            # L2 sweep under each split unit
            if not args.skip_l2_sweep:
                sweep: Dict[str, Dict[str, List[float]]] = {}
                for unit in ["sample", "config", "traj"]:
                    groups = unit_groups.get(unit) if unit != "sample" else None
                    sweep[unit] = {}
                    for disk in range(n_disks):
                        sweep[unit][f"D{disk}"] = [
                            float(np.mean([per_disk_cv(X, y_all[:, disk], groups,
                                                       args.folds, seed, C=c,
                                                       n_jobs=args.n_jobs)
                                           for seed in seeds]))
                            for c in l2_cs]
                row["l2_sweep"] = sweep
                print(f"  L2 sweep (C={l2_cs}): "
                      + "; ".join(f"{u}: D3=" +
                                  ", ".join(f"{a:.2f}" for a in sweep[u]["D3"])
                                  for u in ["sample", "config", "traj"]))

            rows.append(row)
            (out_dir / "split_units_results.json").write_text(
                json.dumps({"meta": meta, "rows": rows}, indent=2), encoding="utf-8")

    # summary table
    print(f"\n\n### Summary — {name} ({args.folds}-fold, seeds {seeds})")
    hdr = (f"{'pos':>4} {'layer':>5} {'n':>5} | " +
           " | ".join(f"{u+' per-disk D0..D3':>28}" for u in ["sample", "config", "traj"]))
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        cells = []
        for u in ["sample", "config", "traj"]:
            m = r[u]["per_disk_mean"]
            cells.append(" ".join(f"{v:.3f}" for v in m))
        print(f"{r['position']:>4} {r['layer']:>5} {r['n_samples']:>5} | " +
              " | ".join(f"{c:>28}" for c in cells))
    print(f"\n[INFO] Saved {out_dir / 'split_units_results.json'} "
          f"[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()