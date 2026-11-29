#!/usr/bin/env python3
"""Align the Eq.-2 steering direction with distance/per-disk probe weight vectors.

Reviewer question (ThrX follow-up): "Did you compute the cosine similarity between
the steering direction used in Eq. 2 and the weight vectors of the distance/per-disk
probes? If the steering direction strongly aligns with the probe subspace, it would
provide much stronger evidence that you are restoring the world model specifically,
rather than just injecting a generic 'clean prompt' signal."

Everything here is same-model, same-layer, same-position (Position A = final prompt
token), same vector space:
  - steering direction  v(s) = (h_prompt(s) - h_mean) / ||h_prompt(s) - h_mean||   (Eq. 2)
    built from cached Position-A activations (hidden_states.pt, layer L);
  - distance-matching probe weights W_dist in R^{2 x d} (probe_layer_L.pt), trained
    by probe.py on the SAME cached activations;
  - per-disk logistic probes W_k in R^{3 x d}, trained here on the SAME activations
    (the paper's per_disk_accuracy only reported CV accuracy, never saved weights).

No GPU, no model weights needed. Metrics:

  1. Per-state subspace projection  ||P_S v(s)||  (v unit) for
     S = span(distance rows) (k=2), span(per-disk rows) (k=3 each),
     and the union probe subspace (k<=14), plus per-row |cos|.
  2. Correct-class alignment: |cos(v(s), W_k[row of disk k's TRUE peg])| vs the
     other two rows of W_k -- does the steering direction point at the rows that
     read out the state it is supposed to restore?
  3. Nulls (essential, cosines in d=5120 are tiny in absolute value):
     - DATA null: random unit vectors inside the span of the centered activations
       (rank <= 80) -- the subspace v(s) actually lives in; probe rows live there
       too, so this is the honest chance level;
     - ISOTROPIC null: random unit vectors in R^d (for reference only).

Outputs JSON + a printed markdown table. Per-disk weights are saved for reuse.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def parse_args():
    p = argparse.ArgumentParser(description="Steering-direction vs probe-subspace alignment")
    p.add_argument("--hidden", type=str, required=True,
                   help="hidden_states.pt with Position-A activations (probe.py output)")
    p.add_argument("--probe", type=str, default=None,
                   help="probe_layer_L.pt (distance probe). Default: <hidden_dir>/probe_layer_<L>.pt")
    p.add_argument("--layer", type=int, required=True, help="1-indexed steering/probe layer")
    p.add_argument("--n_disks", type=int, default=4)
    p.add_argument("--cv_folds", type=int, default=5, help="stratified CV folds for per-disk probes")
    p.add_argument("--null_reps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", type=str, required=True, help="run name / output subdir")
    p.add_argument("--output_dir", type=str, default="outputs/steer_alignment")
    return p.parse_args()


def orthonormalize(rows: np.ndarray) -> np.ndarray:
    """Return orthonormal column basis (d x k) of the row span of `rows` (k x d)."""
    q, _ = np.linalg.qr(rows.T.astype(np.float64), mode="reduced")  # (d, k)
    # drop near-degenerate directions
    keep = np.linalg.norm(q, axis=0) > 1e-10
    return q[:, keep]


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    hidden_path = Path(args.hidden)
    probe_path = Path(args.probe) if args.probe else hidden_path.parent / f"probe_layer_{args.layer}.pt"

    data = torch.load(hidden_path, map_location="cpu", weights_only=False)
    states = [tuple(int(x) for x in s) for s in data["states"]]
    H = data["hidden_states"][args.layer].float().numpy().astype(np.float64)  # (81, d)
    n, d = H.shape
    assert len(states) == n

    # ── steering directions (Eq. 2), unit vectors ───────────────────────────
    h_mean = H.mean(axis=0)
    delta = H - h_mean[None, :]
    v = delta / np.linalg.norm(delta, axis=1, keepdims=True)  # (n, d), unit

    # data subspace: span of centered activations, basis in R^d (v lives exactly here)
    U, Sv, Vt = np.linalg.svd(delta, full_matrices=False)  # U:(n,r), Vt:(r,d)
    rank = int((Sv > 1e-8 * Sv[0]).sum())
    Q = Vt[:rank].T  # (d, r), orthonormal columns spanning the corner
    del U

    # ── distance probe weights ─────────────────────────────────────────────
    pdata = torch.load(probe_path, map_location="cpu", weights_only=False)
    sd = pdata["state_dict"]
    W_dist = sd["weight"].float().numpy().astype(np.float64)  # (2, d)
    dist_meta = {k: float(pdata[k]) for k in
                 ("spearman_rho", "pearson_r", "nearest_state_acc", "probe_loss") if k in pdata}

    # ── per-disk logistic probes on the SAME activations ──────────────────
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    per_disk = {}
    for k in range(args.n_disks):
        y = np.array([s[k] for s in states])
        clf = LogisticRegression(C=1.0, max_iter=2000)
        clf.fit(H, y)  # raw activations: same space as v(s)
        Wk = clf.coef_.astype(np.float64)  # (3, d), rows = clf.classes_
        classes = [int(c) for c in clf.classes_]
        # CV accuracies: raw (steering space) and standardized (paper protocol)
        acc_raw = float(cross_val_score(LogisticRegression(C=1.0, max_iter=2000),
                                        H, y, cv=args.cv_folds, scoring="accuracy").mean())
        acc_std = float(cross_val_score(
            make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
            H, y, cv=args.cv_folds, scoring="accuracy").mean())
        per_disk[k] = {"classes": classes, "W": Wk, "acc_cv_raw": acc_raw, "acc_cv_std": acc_std}

    # ── subspaces ───────────────────────────────────────────────────────────
    subspaces = {"dist": orthonormalize(W_dist)}
    for k in range(args.n_disks):
        subspaces[f"D{k}"] = orthonormalize(per_disk[k]["W"])
    all_rows = np.vstack([W_dist] + [per_disk[k]["W"] for k in range(args.n_disks)])
    subspaces["union"] = orthonormalize(all_rows)

    def proj_norms(Vmat: np.ndarray, S: np.ndarray) -> np.ndarray:
        """||P_S v|| for each unit row of Vmat (n, d); S: (d, k) orthonormal."""
        return np.linalg.norm(Vmat @ S, axis=1)  # rows of Vmat are unit

    def row_cosines(Vmat: np.ndarray) -> np.ndarray:
        """|cos(v, w)| for each v (rows) against all probe rows (14, n)."""
        return np.abs(Vmat @ all_rows.T)  # (n, 14)

    # ── nulls ───────────────────────────────────────────────────────────────
    def sample_null(kind: str) -> np.ndarray:
        m = args.null_reps
        if kind == "data":
            z = rng.standard_normal((m, rank))
            u = z @ Q.T
        else:
            u = rng.standard_normal((m, d))
        return u / np.linalg.norm(u, axis=1, keepdims=True)

    nulls = {}
    for kind in ("data", "isotropic"):
        Umat = sample_null(kind)
        nulls[kind] = {
            name: {"mean": float(proj_norms(Umat, S).mean()),
                   "std": float(proj_norms(Umat, S).std())}
            for name, S in subspaces.items()
        }
        nulls[kind]["row_cos"] = {"mean": float(row_cosines(Umat).mean()),
                                  "std": float(row_cosines(Umat).std())}

    # ── real metrics ────────────────────────────────────────────────────────
    real = {}
    for name, S in subspaces.items():
        pn = proj_norms(v, S)
        real[name] = {"mean": float(pn.mean()), "std": float(pn.std()),
                      "min": float(pn.min()), "max": float(pn.max()), "k": int(S.shape[1])}
    rc = row_cosines(v)
    real["row_cos"] = {"mean": float(rc.mean()), "std": float(rc.std()),
                       "min": float(rc.min()), "max": float(rc.max())}

    # per-row detail: distance rows 1-2, then D0..D3 rows (3 each)
    row_labels = ["dist.w1", "dist.w2"]
    for k in range(args.n_disks):
        row_labels += [f"D{k}.peg{c}" for c in per_disk[k]["classes"]]
    real["rows"] = {
        lab: {"mean_abs_cos": float(rc[:, j].mean()),
              "std": float(rc[:, j].std()),
              "mean_cos": float((v @ all_rows[j]).mean())}
        for j, lab in enumerate(row_labels)
    }

    # ── correct-class vs other-class row alignment ─────────────────────────
    # For each state s and disk k: |cos(v(s), W_k[row of s's true peg])| vs the
    # mean |cos| with W_k's other two rows.
    cc = {"true": [], "other": []}
    for i, s in enumerate(states):
        for k in range(args.n_disks):
            Wk = per_disk[k]["W"]
            r_true = per_disk[k]["classes"].index(s[k])
            others = [j for j in range(Wk.shape[0]) if j != r_true]
            cc["true"].append(abs(float(v[i] @ Wk[r_true])))
            cc["other"].append(float(np.mean(np.abs(Wk[others] @ v[i]))))
    real["correct_class"] = {
        "mean_abs_cos_true_row": float(np.mean(cc["true"])),
        "mean_abs_cos_other_rows": float(np.mean(cc["other"])),
    }

    # ── save ────────────────────────────────────────────────────────────────
    out_dir = Path(args.output_dir) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({k: torch.from_numpy(per_disk[k]["W"]) for k in per_disk},
               out_dir / f"perdisk_weights_L{args.layer}.pt")
    payload = {
        "name": args.name, "hidden": str(hidden_path), "probe": str(probe_path),
        "layer": args.layer, "n_states": n, "d_model": d,
        "data_subspace_rank": rank, "null_reps": args.null_reps, "seed": args.seed,
        "distance_probe": dist_meta,
        "per_disk_cv": {f"D{k}": {"acc_cv_raw": per_disk[k]["acc_cv_raw"],
                                   "acc_cv_std": per_disk[k]["acc_cv_std"]}
                         for k in per_disk},
        "real": real, "nulls": nulls,
    }
    with open(out_dir / "alignment.json", "w") as f:
        json.dump(payload, f, indent=2)

    # ── report ─────────────────────────────────────────────────────────────
    print(f"\n===== {args.name} (layer {args.layer}, d={d}, data-subspace rank {rank}) =====")
    print(f"distance probe: rho={dist_meta.get('spearman_rho', float('nan')):.3f} "
          f"ns_acc={dist_meta.get('nearest_state_acc', float('nan')):.3f}")
    print("per-disk CV acc (raw | standardized): "
          + " ".join(f"D{k}={per_disk[k]['acc_cv_raw']:.3f}|{per_disk[k]['acc_cv_std']:.3f}"
                     for k in per_disk))
    print(f"\n{'subspace':<8}{'k':>4}{'||P v(s)|| mean±std':>24}{'data null':>12}{'ratio':>8}")
    for name in ("dist", "D0", "D1", "D2", "D3", "union"):
        r, nd = real[name], nulls["data"][name]
        print(f"{name:<8}{r['k']:>4}{r['mean']:>13.4f}±{r['std']:<10.4f}"
              f"{nd['mean']:>12.4f}{r['mean'] / max(nd['mean'], 1e-12):>8.2f}x")
    print(f"\nmean |cos| per probe row: real {real['row_cos']['mean']:.4f} "
          f"vs data null {nulls['data']['row_cos']['mean']:.4f} "
          f"(isotropic {nulls['isotropic']['row_cos']['mean']:.4f})")
    cc = real["correct_class"]
    print(f"correct-class row |cos|: true {cc['mean_abs_cos_true_row']:.4f} "
          f"vs other rows {cc['mean_abs_cos_other_rows']:.4f}")
    print(f"\nsaved: {out_dir}/alignment.json, {out_dir}/perdisk_weights_L{args.layer}.pt")


if __name__ == "__main__":
    main()