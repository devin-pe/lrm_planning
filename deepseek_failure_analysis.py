#!/usr/bin/env python3
"""Qualitative breakdown of DeepSeek-R1-Distill-Qwen-32B's failures + does the
state survive to the commitment point? (reviewer ThrX, question 3)

Reviewer question: "Can you provide a brief qualitative breakdown of DeepSeek's
failures? Specifically, does the external symbolic tracker indicate that DeepSeek
loses the board state before it fails to emit a parseable move list? If DeepSeek's
failures are entirely due to output formatting despite maintaining the state, this
significantly qualifies the paper's general 'failure to maintain' narrative."

All inputs are SAVED artifacts of the paper's unsteered probe-generation runs
(no model, CPU only):

  --texts        outputs/<model>_probe/generated_texts.json   (81 generations)
  --validation   outputs/<model>_probe/validation_results.json (per-problem eval)
  --hidden       outputs/<model>_probe_generation/generation_hidden_states.pt
                 (Position A/B/C residual streams, same generations; probe_
                  qwen_generation.py loads the very same texts file)

Analyses:
  1. Taxonomy. Replay every generation with the paper's tracker logic
     (steer_qwen.classify: last 'moves=[...]' block, legal-prefix replay,
     category PARSE_ERROR / ILLEGAL_* / CORRECT_* ...), cross-checked against
     validation_results.json.
  2. Qualitative detail per failure mode: illegal-move subcategory, position of
     the first illegal move, emitted- vs optimal move count, trace length, and
     the speculative 'moves=[...]' blocks written *inside* the reasoning: how
     many problems contain a fully-legal speculative plan; do parse-error
     problems have a legal plan in the trace (formatting-only failure)?
  3. The reviewer's key question: is the board state already lost at Position B
     (the last token before the emitted move list = the commitment point), split
     by outcome? Per-problem cross-validated per-disk logistic probes (paper
     protocol: standardized, StratifiedKFold(5)) and cross-validated
     distance-matching probes (probe_cv.py protocol: K-fold over problems,
     frozen probe applied to held-out problems) -> per-problem nearest-state
     accuracy and per-disk accuracy, aggregated by outcome group
     (optimal / suboptimal / illegal / parse-error).
  4. Position C (move-emission tokens, one vector per move, labelled by the true
     intermediate state): per-disk accuracy by outcome group.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

import probe_cv
import steer_qwen
from steer_qwen import (
    CORRECT_OPTIMAL, CORRECT_SUBOPTIMAL, ILLEGAL_BAD_FORMAT,
    ILLEGAL_EMPTY_SOURCE, ILLEGAL_LARGER_ON_SMALLER, ILLEGAL_WRONG_DISK,
    MOVES_BLOCK_RE, MOVE_RE, PARSE_ERROR, classify, find_last_moves_block,
    replay_block, state_tuple_to_pegs,
)

State = steer_qwen.State


def parse_args():
    p = argparse.ArgumentParser(description="DeepSeek failure breakdown + state-at-commitment analysis")
    p.add_argument("--name", required=True, help="run name (output subdir), e.g. deepseek32b")
    p.add_argument("--texts", required=True)
    p.add_argument("--validation", required=True)
    p.add_argument("--hidden", required=True)
    p.add_argument("--n_disks", type=int, default=4)
    p.add_argument("--goal_state", default="2,2,2,2",
                   help="goal peg per disk (largest disk last), paper's fixed goal")
    p.add_argument("--layers", default=None,
                   help="comma-separated layers to analyse at B/C (default: all in file)")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--disk_folds", type=int, default=5)
    p.add_argument("--disk_seed", type=int, default=0)
    p.add_argument("--output_dir", default="outputs/failure_analysis")
    return p.parse_args()


# ── speculative moves blocks ─────────────────────────────────────────────────

def all_moves_blocks(text: str) -> List[Tuple[int, str]]:
    """All 'moves=[...]' blocks in the text (balanced brackets), in order."""
    blocks: List[Tuple[int, str]] = []
    for m in MOVES_BLOCK_RE.finditer(text):
        bracket = text.find("[", m.start())
        if bracket < 0:
            continue
        depth = 0
        for idx in range(bracket, len(text)):
            c = text[idx]
            if c == "[":
                depth += 1
            elif c == "]":
                depth -= 1
                if depth == 0:
                    blocks.append((bracket, text[bracket: idx + 1]))
                    break
    return blocks


def block_stats(block_text: str, start_pegs, n_disks, goal_pegs, opt_len):
    """Replay one block from the start state; return a small stat dict."""
    pegs, n_legal, illegal_cat, n_total = replay_block(block_text, start_pegs, n_disks)
    reached = pegs == [list(p) for p in goal_pegs]
    return {
        "n_moves": n_total,
        "n_legal": n_legal,
        "first_illegal_at": (n_legal + 1) if illegal_cat else None,
        "illegal_cat": illegal_cat,
        "reaches_goal": bool(reached),
        "is_optimal": bool(reached and n_total == opt_len),
    }


# ── per-problem cross-validated probes at one position ────────────────────────

def per_disk_cv_predictions(x: np.ndarray, y_states: List[State], n_disks: int,
                            folds: int, seed: int) -> np.ndarray:
    """Per-problem predicted peg for each disk under StratifiedKFold CV.
    Returns (n_problems, n_disks) array of predicted pegs."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.preprocessing import StandardScaler

    X = StandardScaler().fit_transform(x)
    preds = np.zeros((len(y_states), n_disks), dtype=int)
    for disk in range(n_disks):
        y = np.array([s[disk] for s in y_states])
        clf = LogisticRegression(max_iter=2000, C=1.0)
        if len(np.unique(y)) < 2:
            preds[:, disk] = -1
            continue
        cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
        preds[:, disk] = cross_val_predict(clf, X, y, cv=cv)
    return preds


def distance_probe_cv_per_problem(
    x: np.ndarray,                # (n, d) activations at this position
    y_states: List[State],        # labels of those rows
    all_states: List[State],
    dist: np.ndarray,            # graph distances over all_states
    nbrs_full: List[set],         # graph neighbours over all_states
    folds: int, seeds: Sequence[int], epochs: int, lr: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """K-fold CV of the distance probe over PROBLEMS (probe_cv.py protocol).
    For each held-out problem: nearest-state accuracy (its nearest embedded
    neighbour among the present states is a true graph neighbour) and the rank
    of its true nearest graph neighbour. Aggregated over (seed, fold).
    Returns (ns_acc_per_problem (n,), rank_per_problem (n,))."""
    device = torch.device("cpu")
    n = x.shape[0]
    state_to_idx = {s: i for i, s in enumerate(all_states)}
    present = [state_to_idx[s] for s in y_states]
    sub_dist = dist[np.ix_(present, present)]
    # neighbour sets in SUB-position space (0..n-1 rows of x)
    pos_of = {g: p for p, g in enumerate(present)}
    sub_nbrs = [{pos_of[j] for j in nbrs_full[g] if j in pos_of} for g in present]

    ns_acc = np.zeros(n)
    rank = np.zeros(n)
    reps = 0
    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        fold_idx = np.array_split(perm, folds)
        for f, val_idx in enumerate(fold_idx):
            val_mask = np.zeros(n, bool)
            val_mask[val_idx] = True
            xt = torch.from_numpy(x[~val_mask]).float()
            dsub = sub_dist[np.ix_(~val_mask, ~val_mask)]
            mu, sd = float(dsub.mean()), float(dsub.std())
            sd = sd if sd > 1e-8 else 1.0
            probe = probe_cv.train_probe_on_pairs(
                xt, torch.from_numpy(((dsub - mu) / sd)).float(),
                epochs, lr, device, seed=seed * 100 + f)
            with torch.no_grad():
                coords = probe(torch.from_numpy(x).float()).numpy()
            pred = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
            for i in np.where(val_mask)[0]:
                row = pred[i].copy()
                row[i] = np.inf
                order = np.argsort(row)
                nn_idx = int(order[0])
                if sub_nbrs[i]:
                    ns_acc[i] += float(nn_idx in sub_nbrs[i])
                    rank[i] += float(np.where(order == min(sub_nbrs[i], key=lambda j: row[j]))[0][0]) + 1
            reps += 1
    return ns_acc / reps, rank / reps


def group_stats(values: Dict[int, float], groups: Dict[str, List[int]]) -> Dict[str, Dict[str, float]]:
    out = {}
    for g, idxs in groups.items():
        vs = [values[i] for i in idxs]
        out[g] = {"n": len(idxs),
                  "mean": float(np.mean(vs)) if vs else float("nan"),
                  "median": float(np.median(vs)) if vs else float("nan")}
    return out


def main() -> None:
    args = parse_args()
    n_disks = args.n_disks
    goal = tuple(int(v) for v in args.goal_state.split(","))
    goal_pegs = state_tuple_to_pegs(goal, n_disks)

    all_states, dist, nbrs = probe_cv.build_graph(n_disks)
    state_to_idx = {s: i for i, s in enumerate(all_states)}

    texts: Dict[str, str] = json.load(open(args.texts))
    validation = json.load(open(args.validation))
    val_by_state = {tuple(r["state_tuple"]): r for r in validation}

    seeds = [int(s) for s in args.seeds.split(",")]

    # ── 1+2. taxonomy and qualitative detail ────────────────────────────────
    records = []
    mismatch = 0
    for key, text in texts.items():
        state = tuple(int(v) for v in key.strip("()").split(","))
        start_pegs = state_tuple_to_pegs(state, n_disks)
        opt_len = val_by_state[state]["optimal_move_count"]
        if opt_len is None:
            # validation stores None on failures; recompute from the graph
            opt_len = int(dist[state_to_idx[state], state_to_idx[goal]])
        else:
            opt_len = int(opt_len)
        rec = classify(text, start_pegs, n_disks, opt_len, goal_pegs)
        blocks = all_moves_blocks(text)
        spec = blocks[:-1] if blocks else []
        spec_stats = [block_stats(b, start_pegs, n_disks, goal_pegs, opt_len)
                      for _, b in spec]
        best_spec_legal = max((s["n_legal"] for s in spec_stats), default=0)
        has_legal_spec = any(s["n_legal"] == s["n_moves"] and s["n_moves"] > 0
                             for s in spec_stats)
        has_optimal_spec = any(s["is_optimal"] for s in spec_stats)
        # validation agreement
        val_pass = bool(val_by_state[state]["passed"])
        val_reason = val_by_state[state]["failure_reason"]
        my_pass = rec["category"] == CORRECT_OPTIMAL
        if my_pass != val_pass:
            mismatch += 1
        records.append({
            "state": list(state), "opt_len": opt_len,
            "category": rec["category"], "n_moves": rec["n_moves"],
            "n_legal": rec["n_legal"],
            "first_illegal_at": rec["first_illegal_at"],
            "final_state": rec["final_state"],
            "text_len": len(text), "n_blocks": len(blocks),
            "n_spec_blocks": len(spec),
            "best_spec_legal_prefix": best_spec_legal,
            "has_legal_spec_plan": has_legal_spec,
            "has_optimal_spec_plan": has_optimal_spec,
            "val_pass": val_pass, "val_reason": val_reason,
        })

    by_state = {tuple(r["state"]): r for r in records}
    cat_counts = Counter(r["category"] for r in records)
    n = len(records)

    illegal = [r for r in records if r["category"] in
               {ILLEGAL_WRONG_DISK, ILLEGAL_LARGER_ON_SMALLER, ILLEGAL_EMPTY_SOURCE, ILLEGAL_BAD_FORMAT}]
    parse_err = [r for r in records if r["category"] == PARSE_ERROR]
    optimal = [r for r in records if r["category"] == CORRECT_OPTIMAL]
    subopt = [r for r in records if r["category"] == CORRECT_SUBOPTIMAL]
    other = [r for r in records if r["category"] not in
             {CORRECT_OPTIMAL, CORRECT_SUBOPTIMAL, PARSE_ERROR} | {ILLEGAL_WRONG_DISK, ILLEGAL_LARGER_ON_SMALLER, ILLEGAL_EMPTY_SOURCE, ILLEGAL_BAD_FORMAT}]

    def med(v):
        return float(np.median(v)) if v else float("nan")

    taxonomy = {
        "n_problems": n, "validation_mismatch": mismatch,
        "counts": dict(cat_counts),
        "illegal_subcategories": dict(Counter(r["category"] for r in illegal)),
        "illegal_detail": {
            "median_first_illegal_at": med([r["first_illegal_at"] for r in illegal]),
            "first_illegal_at_hist": dict(Counter(r["first_illegal_at"] for r in illegal)),
            "median_moves_emitted": med([r["n_moves"] for r in illegal]),
            "median_opt_len": med([r["opt_len"] for r in illegal]),
            "frac_moves_equal_optlen": float(np.mean([r["n_moves"] == r["opt_len"] for r in illegal])) if illegal else float("nan"),
            "median_legal_prefix": med([r["n_legal"] for r in illegal]),
            "frac_first_move_illegal": float(np.mean([r["first_illegal_at"] == 1 for r in illegal])) if illegal else float("nan"),
            "median_text_len": med([r["text_len"] for r in illegal]),
        },
        "speculative_plans": {
            "illegal": {
                "frac_with_legal_spec_plan": float(np.mean([r["has_legal_spec_plan"] for r in illegal])) if illegal else float("nan"),
                "frac_with_optimal_spec_plan": float(np.mean([r["has_optimal_spec_plan"] for r in illegal])) if illegal else float("nan"),
                "median_best_legal_prefix": med([r["best_spec_legal_prefix"] for r in illegal]),
            },
            "parse_error": {
                "frac_with_legal_spec_plan": float(np.mean([r["has_legal_spec_plan"] for r in parse_err])) if parse_err else float("nan"),
                "frac_with_optimal_spec_plan": float(np.mean([r["has_optimal_spec_plan"] for r in parse_err])) if parse_err else float("nan"),
                "states": [r["state"] for r in parse_err],
            },
            "optimal": {
                "frac_with_legal_spec_plan": float(np.mean([r["has_legal_spec_plan"] for r in optimal])) if optimal else float("nan"),
            },
        },
    }

    # ── 3. hidden states ────────────────────────────────────────────────────
    hs_states, pos = probe_cv.load_generation(Path(args.hidden), ["B", "C"])
    has_B = {tuple(int(v) for v in s): i for i, s in enumerate(hs_states)}
    layers_avail = sorted({l for (p, l) in pos})
    layers = ([int(v) for v in args.layers.split(",")] if args.layers
               else layers_avail)

    groups: Dict[str, List[int]] = defaultdict(list)   # group -> row indices into B rows
    row_to_state: List[State] = []

    def outcome_group(r) -> str:
        c = r["category"]
        if c == CORRECT_OPTIMAL:
            return "optimal"
        if c == CORRECT_SUBOPTIMAL:
            return "suboptimal"
        if c == PARSE_ERROR:
            return "parse_error"
        return "illegal"

    out = {"taxonomy": taxonomy, "positions": {}}
    for layer in layers:
        if ("B", layer) not in pos:
            continue
        xB, idxsB = pos[("B", layer)]           # (n_B, d), problem indices
        yB = [tuple(int(v) for v in hs_states[i]) for i in idxsB]  # label = initial state
        # NOTE: labels for B rows are the problem's *initial* state (the true
        # board at the commitment point: no moves emitted yet).
        preds = per_disk_cv_predictions(xB, yB, n_disks, args.disk_folds, args.disk_seed)
        disk_correct = np.zeros(xB.shape[0])
        for k in range(n_disks):
            disk_correct += (preds[:, k] == np.array([s[k] for s in yB])).astype(float)
        ns_acc, rank = distance_probe_cv_per_problem(
            xB, yB, all_states, dist, nbrs, args.folds, seeds, args.epochs, args.lr)

        # group rows by outcome of that problem
        gidx = defaultdict(list)
        for row, prob in enumerate(idxsB):
            st = tuple(int(v) for v in hs_states[prob])
            gidx[outcome_group(by_state[st])].append(row)
        layer_out = {
            "n_B": int(xB.shape[0]),
            "per_disk_acc": {g: {f"D{k}": float(np.mean([preds[i, k] == yB[i][k] for i in idxs]))
                                  for k in range(n_disks)}
                              for g, idxs in gidx.items()},
            "all_disks_correct": group_stats({i: float(disk_correct[i] / n_disks) for i in range(xB.shape[0])}, gidx),
            "ns_acc": group_stats({i: float(ns_acc[i]) for i in range(xB.shape[0])}, gidx),
            "nn_rank": group_stats({i: float(rank[i]) for i in range(xB.shape[0])}, gidx),
        }
        # Position C: per-move vectors labelled by true intermediate state
        if ("C", layer) in pos:
            xC, idxsC = pos[("C", layer)]
            yC = [tuple(int(v) for v in hs_states[i]) for i in idxsC]
            predsC = per_disk_cv_predictions(xC, yC, n_disks, args.disk_folds, args.disk_seed)
            # group moves by the *problem*'s outcome
            gC = defaultdict(list)
            for row, prob in enumerate(idxsC):
                st = tuple(int(v) for v in hs_states[prob])
                gC[outcome_group(by_state[st])].append(row)
            layer_out["C"] = {
                "n_moves": int(xC.shape[0]),
                "per_disk_acc": {g: {f"D{k}": float(np.mean([predsC[i, k] == yC[i][k] for i in idxs]))
                                      for k in range(n_disks)}
                                  for g, idxs in gC.items()},
            }
        out["positions"][f"L{layer}"] = layer_out

    # ── save + report ───────────────────────────────────────────────────────
    out_dir = Path(args.output_dir) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "failure_analysis.json").write_text(json.dumps(out, indent=2))

    t = taxonomy
    print(f"\n===== {args.name}: taxonomy ({t['n_problems']} problems, "
          f"{t['validation_mismatch']} validation mismatches) =====")
    for c, k in sorted(t["counts"].items(), key=lambda kv: -kv[1]):
        print(f"  {c:<28} {k:3d}  ({100 * k / t['n_problems']:.1f}%)")
    print("\n  illegal-move detail:")
    for k, v in t["illegal_detail"].items():
        print(f"    {k:<32} {v}")
    print("\n  speculative plans inside the reasoning:")
    for g in ("illegal", "parse_error", "optimal"):
        print(f"    {g:<12} {t['speculative_plans'][g]}")
    print("\n===== Position B (commitment point) by outcome group =====")
    for lname, L in out["positions"].items():
        print(f"\n--- {lname} (n_B={L['n_B']}) ---")
        gs = sorted(L["per_disk_acc"])
        print(f"{'group':<12}{'n':>4}" + "".join(f"{d:>8}" for d in ("D0", "D1", "D2", "D3"))
              + f"{'all4':>8}{'NSacc':>8}{'rank':>8}")
        for g in gs:
            pd = L["per_disk_acc"][g]
            a4 = L["all_disks_correct"][g]
            ns = L["ns_acc"][g]
            rk = L["nn_rank"][g]
            print(f"{g:<12}{a4['n']:>4}" + "".join(f"{pd[d]:>8.2f}" for d in ("D0", "D1", "D2", "D3"))
                  + f"{a4['mean']:>8.2f}{ns['mean']:>8.2f}{rk['mean']:>8.1f}")
        if "C" in L:
            print(f"  Position C per-move per-disk accuracy by problem outcome:")
            for g, pd in sorted(L["C"]["per_disk_acc"].items()):
                print(f"    {g:<12} n_moves={sum(1 for _ in pd)} "
                      + " ".join(f"{d}={pd[d]:.2f}" for d in ("D0", "D1", "D2", "D3")))
    print(f"\nsaved: {out_dir}/failure_analysis.json")


if __name__ == "__main__":
    main()