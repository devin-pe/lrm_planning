#!/usr/bin/env python3
"""Geometric-only LoRA fine-tune of Qwen3.6-27B (NO LM loss, NO generation).

This trains LoRA adapters using ONLY:
  1. A geometric distance-matching loss at a target decoder layer. A FROZEN 2D
     linear probe (trained by probe.py) maps the last-prompt-token activation of
     decoder MODULE 28 (a Gated DeltaNet / "linear_attention" layer) to 2D. The
     pairwise Euclidean distances between those 2D points are pushed toward the
     (normalized) graph shortest-path distances between the corresponding ToH
     states. This directly optimises the model's internal geometry.
  2. An activation-preservation regulariser: the relative squared change of the
     module-28 activation vs. the frozen base model (LoRA disabled), keeping the
     representation close to the pretrained one.

Only prompt-only forward passes are used (no decoding, no labels, no LM loss).

Design notes / deviations from the original spec:
  - SINGLE GPU (no FSDP). The 27B fits on one H100 80GB in bf16 for a prompt-only
    forward, and single-GPU avoids the FSDP + `disable_adapter()` fragility the
    spec itself flags. `device_map={"":0}`.
  - Training data = the VARYING-GOAL standard split (hanoi_data/train.jsonl for
    training, hanoi_data/test.jsonl for validation). Each row carries its own
    chat-templated prompt; the geometric target is the graph distance between the
    rows' INITIAL states s_I (read from the 81-node normalized distance matrix).
  - decoder MODULE 28 == probe.py's "layer 29" (probe.py is 1-indexed; layer L
    hooks decoder module L-1). AutoModelForCausalLM loads the text-only
    Qwen3_5ForCausalLM (VLM weights `model.visual.*` are ignored), so the decoder
    layers live at model.model.layers and layers[28] is the DeltaNet layer.

Reuses from probe.py: enumerate_states, state_tuple_to_pegs,
build_graph_and_distances, normalize_distances (do NOT reimplement).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# Reuse probe utilities — do not reimplement graph distances.
from probe import (  # noqa: E402
    build_graph_and_distances,
    enumerate_states,
    normalize_distances,
    state_tuple_to_pegs,  # noqa: F401  (kept for parity)
)

N_DISKS = 4
HIDDEN_SIZE = 5120
MAX_GRAD_NORM = 1.0


def load_rows(path: Path) -> List[dict]:
    """Load a .jsonl split (one problem per line)."""
    rows: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ══════════════════════════════════════════════════════════════════════════════
# Pure loss math (importable + CPU-testable; no GPU / model needed)
# ══════════════════════════════════════════════════════════════════════════════

def geometric_loss(z: torch.Tensor, true_dist: torch.Tensor) -> torch.Tensor:
    """Mean squared error over OFF-DIAGONAL pairs between the probe's pairwise
    2D distances and the (normalized) graph distances.

    z:         (B, 2)   probe outputs for the batch states.
    true_dist: (B, B)   normalized graph distances for the batch states.
    """
    b = z.shape[0]
    pred_dist = torch.cdist(z, z, p=2)  # (B, B)
    eye = torch.eye(b, device=z.device, dtype=torch.bool)
    off = ~eye
    diff = (pred_dist - true_dist)[off]
    return torch.mean(diff * diff)


def preserve_loss(h_lora: torch.Tensor, h_base: torch.Tensor) -> torch.Tensor:
    """Mean over the batch of the relative squared residual change of the
    activation: ||h_lora - h_base||^2 / ||h_base||^2.

    h_lora, h_base: (B, H).
    """
    num = (h_lora - h_base).pow(2).sum(dim=1)
    den = h_base.pow(2).sum(dim=1).clamp_min(1e-12)
    return torch.mean(num / den)


def relative_delta_norm(h_lora: torch.Tensor, h_base: torch.Tensor) -> torch.Tensor:
    """Per-row ||h_lora - h_base|| / ||h_base|| -> (B,)."""
    num = (h_lora - h_base).norm(dim=1)
    den = h_base.norm(dim=1).clamp_min(1e-12)
    return num / den


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Geometric-only LoRA fine-tune (no LM loss)")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--lora_rank", type=int, default=4)
    p.add_argument("--lora_alpha", type=int, default=8)
    p.add_argument("--lora_dropout", type=float, default=0.0)
    p.add_argument("--lora_layers", type=str, default="22,23,24,25,26,27,28",
                   help="Comma-separated 0-indexed decoder modules to apply LoRA to.")
    p.add_argument("--lora_target_modules", type=str,
                   default="in_proj_qkv,in_proj_z,out_proj,q_proj,k_proj,v_proj,o_proj",
                   help="Comma-separated linear submodule names (union of DeltaNet + attention).")
    p.add_argument("--geometric_layer", type=int, default=28,
                   help="0-indexed decoder module whose output feeds the frozen probe.")
    p.add_argument("--lambda_reg", type=float, default=100.0,
                   help="Weight on the activation-preservation regulariser.")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup_steps", type=int, default=50)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--per_device_batch_size", type=int, default=32)
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--probe_checkpoint", type=str,
                   default="outputs/qwen_probe_module28_vg/probe_layer_28.pt")
    p.add_argument("--model_id", type=str, default="/scratch-shared/dpereira/qwen3.6-27b")
    p.add_argument("--adapter_out", type=str, default="runs/alignment_loss_L28_no_LM")
    p.add_argument("--val_every_steps", type=int, default=20)
    # ── varying-goal standard-split data ─────────────────────────────────────
    p.add_argument("--data_dir", type=str, default="hanoi_data")
    p.add_argument("--train_file", type=str, default="train.jsonl")
    p.add_argument("--eval_file", type=str, default="test.jsonl")
    p.add_argument("--n_problems", type=int, default=0,
                   help="Subsample this many train rows (fixed seed). 0 = all train rows.")
    return p.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════

def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_layers_list(model) -> nn.ModuleList:
    """Locate the decoder-layer ModuleList, drilling through PEFT / VLM wrappers
    (base_model -> model -> language_model -> ... -> .layers)."""
    ref = model
    for _ in range(8):
        if hasattr(ref, "layers") and isinstance(getattr(ref, "layers"), nn.ModuleList):
            return ref.layers
        advanced = False
        for attr in ("base_model", "model", "language_model"):
            sub = getattr(ref, attr, None)
            if sub is not None:
                ref = sub
                advanced = True
                break
        if not advanced:
            break
    raise RuntimeError("Could not locate decoder layers (.layers ModuleList).")


def get_layer_types(model) -> List[str]:
    cfg = model.config
    lt = getattr(cfg, "layer_types", None)
    if lt is None:
        tc = getattr(cfg, "text_config", None)
        if tc is not None:
            lt = getattr(tc, "layer_types", None)
    if lt is None:
        raise RuntimeError("config has no layer_types")
    return list(lt)


def last_prompt_token_index(attention_mask: torch.Tensor) -> torch.Tensor:
    """Index of the last real (non-pad) token per row. Robust to left/right
    padding (same method probe.py uses)."""
    seq_len = attention_mask.shape[1]
    ar = torch.arange(seq_len, device=attention_mask.device)
    return (attention_mask * ar).argmax(dim=1)


class LayerCapture:
    """Forward hook capturing the (bare-tensor OR tuple) output of one layer."""

    def __init__(self):
        self.output = None
        self._handle = None

    def install(self, layer: nn.Module) -> None:
        def hook(_module, _inp, out):
            h = out[0] if isinstance(out, (tuple, list)) else out
            self.output = h
            return None
        self._handle = layer.register_forward_hook(hook)

    def gather_last_token(self, attention_mask: torch.Tensor) -> torch.Tensor:
        """Return (B, H): the captured activation at each row's last prompt token."""
        h = self.output  # (B, T, H)
        idx = last_prompt_token_index(attention_mask)
        b = h.shape[0]
        return h[torch.arange(b, device=h.device), idx, :]

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


def load_frozen_probe(path: str, hidden_size: int, device, dtype=torch.float32) -> nn.Linear:
    ckpt = torch.load(path, map_location="cpu")
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    probe = nn.Linear(hidden_size, 2, bias=True)
    probe.load_state_dict(sd)
    probe.requires_grad_(False)
    probe.eval()
    probe.to(device=device, dtype=dtype)
    return probe


def build_scheduler(optimizer, warmup_steps: int, total_steps: int):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args = parse_args()
    _seed_everything(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_out = Path(args.adapter_out)
    adapter_out.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("This script requires a CUDA GPU (single-GPU, no FSDP).")
    device = torch.device("cuda:0")

    lora_layers = [int(x) for x in args.lora_layers.split(",") if x.strip() != ""]
    target_modules = [x.strip() for x in args.lora_target_modules.split(",") if x.strip() != ""]

    # ── 81-node graph distances (target lookup by initial state s_I) ─────────
    states = enumerate_states(N_DISKS)
    if len(states) != 81:
        raise RuntimeError(f"Expected 81 states, got {len(states)}")
    state_to_idx = {s: i for i, s in enumerate(states)}

    true_dist, edges, neighbor_sets = build_graph_and_distances(states, N_DISKS)
    true_dist_norm_np, dist_mu, dist_std = normalize_distances(true_dist)
    true_dist_norm = torch.tensor(true_dist_norm_np, dtype=torch.float32, device=device)  # (81,81)

    print("[INFO] Loading tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── varying-goal standard split ──────────────────────────────────────────
    data_dir = Path(args.data_dir)
    train_rows = load_rows(data_dir / args.train_file)
    eval_rows = load_rows(data_dir / args.eval_file)
    if args.n_problems and args.n_problems > 0 and args.n_problems < len(train_rows):
        rng = np.random.default_rng(args.seed)
        sel = rng.choice(len(train_rows), size=args.n_problems, replace=False)
        sel.sort()
        train_rows = [train_rows[int(i)] for i in sel]

    def _row_prompt(row: dict) -> str:
        return tokenizer.apply_chat_template(
            [
                {"role": "system", "content": row["system_prompt"]},
                {"role": "user", "content": row["user_prompt"]},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )

    print(f"[INFO] Building prompts (varying goal): "
          f"train={len(train_rows)} eval={len(eval_rows)}")
    train_prompts = [_row_prompt(r) for r in train_rows]
    train_sI_idx = [state_to_idx[tuple(int(v) for v in r["s_I"])] for r in train_rows]
    eval_prompts = [_row_prompt(r) for r in eval_rows]
    eval_sI_idx = [state_to_idx[tuple(int(v) for v in r["s_I"])] for r in eval_rows]

    # Fixed held-out validation subset (first min(256, len(eval)) eval rows).
    n_val = min(256, len(eval_prompts))
    val_prompts = eval_prompts[:n_val]
    val_sI_idx = eval_sI_idx[:n_val]
    val_td = true_dist_norm[val_sI_idx][:, val_sI_idx]  # (n_val, n_val)

    # ── model (single GPU, bf16) ────────────────────────────────────────────
    print(f"[INFO] Loading {args.model_id} on cuda:0 in bf16 (single GPU, no FSDP)")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        device_map={"": 0},
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    layer_types = get_layer_types(model)
    n_layers = len(layer_types)

    # ── STARTUP SANITY: layer type + submodule names ────────────────────────
    print("\n" + "=" * 78)
    print("STARTUP SANITY CHECKS")
    print("=" * 78)
    gl = args.geometric_layer
    ltype = layer_types[gl]
    print(f"[sanity] geometric_layer = module {gl} (0-indexed)")
    print(f"[sanity] config.layer_types[{gl}] = {ltype!r}")
    assert ltype in ("linear_attention", "linear_attn", "gated_delta_net"), (
        f"HALT: module {gl} is '{ltype}', expected a DeltaNet/linear_attention layer."
    )

    layers_list = find_layers_list(model)
    target_layer_module = layers_list[gl]
    present_linears = sorted(
        name.split(".")[-1]
        for name, m in target_layer_module.named_modules()
        if isinstance(m, nn.Linear)
    )
    print(f"[sanity] Linear submodules under layers[{gl}]: {present_linears}")
    matched = [t for t in target_modules if t in present_linears]
    print(f"[sanity] requested target_modules present in layer {gl}: {matched}")
    if not matched:
        raise SystemExit(
            f"HALT: none of target_modules={target_modules} exist under layers[{gl}] "
            f"(present={present_linears})."
        )

    # ── frozen probe ─────────────────────────────────────────────────────────
    print(f"[INFO] Loading frozen probe from {args.probe_checkpoint}")
    probe = load_frozen_probe(args.probe_checkpoint, HIDDEN_SIZE, device, dtype=torch.float32)
    assert all(not p.requires_grad for p in probe.parameters()), "HALT: probe not frozen"
    print("[sanity] probe frozen (all requires_grad=False): OK")

    # ── LoRA ────────────────────────────────────────────────────────────────
    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
        layers_to_transform=lora_layers,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Re-locate layers list through the PEFT wrapper and install the capture hook.
    layers_list = find_layers_list(model)
    capture = LayerCapture()
    capture.install(layers_list[gl])

    # Assert LoRA injected into the target module.
    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    injected_at_gl = [n for n in trainable_names if f".layers.{gl}." in n]
    print(f"[sanity] # trainable params tensors={len(trainable_names)}; "
          f"injected into module {gl}: {len(injected_at_gl)}")
    if not injected_at_gl:
        raise SystemExit(f"HALT: no LoRA params injected into layers.{gl}.")

    lora_params = [p for p in model.parameters() if p.requires_grad]

    # ── adapter-disable correctness (LoRA is identity at init) ───────────────
    print("[sanity] verifying disable_adapter() vs enabled at init (LoRA=identity)")
    model.eval()
    dummy = list(train_prompts[:3])
    enc = tokenizer(dummy, return_tensors="pt", padding=True, truncation=False)
    d_ids = enc["input_ids"].to(device)
    d_mask = enc["attention_mask"].to(device)
    with torch.no_grad():
        logits_on = model(input_ids=d_ids, attention_mask=d_mask, use_cache=False).logits.float()
        with model.disable_adapter():
            logits_off = model(input_ids=d_ids, attention_mask=d_mask, use_cache=False).logits.float()
    same = torch.allclose(logits_on, logits_off, atol=1e-3, rtol=1e-3)
    max_abs = float((logits_on - logits_off).abs().max())
    print(f"[sanity] init logits enabled vs disabled: allclose={same}  max_abs_diff={max_abs:.3e}")
    assert same, (
        "HALT: at init, LoRA should be identity so enabled==disabled logits. "
        f"max_abs_diff={max_abs}"
    )
    print("=" * 78 + "\n")

    # ── optimizer + scheduler ────────────────────────────────────────────────
    n_batches = math.ceil(len(train_prompts) / args.per_device_batch_size)
    steps_per_epoch = math.ceil(n_batches / args.grad_accum_steps)
    total_steps = max(1, steps_per_epoch * args.epochs)
    optimizer = torch.optim.AdamW(
        lora_params, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.999),
    )
    scheduler = build_scheduler(optimizer, args.warmup_steps, total_steps)
    print(f"[INFO] total optimizer steps = {total_steps} "
          f"(epochs={args.epochs}, batches/epoch={n_batches}, grad_accum={args.grad_accum_steps})")

    # ── forward helpers ──────────────────────────────────────────────────────
    def forward_capture(batch_prompts: Sequence[str], with_grad: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (h_lora, h_base) at the last prompt token for the given prompts.

        batch_prompts is a list of chat-templated prompt STRINGS.
        h_lora is grad-tracked iff with_grad; h_base is always detached (LoRA off).
        """
        batch_prompts = list(batch_prompts)
        enc = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=False)
        input_ids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)

        # LoRA ON.
        capture.output = None
        if with_grad:
            model(input_ids=input_ids, attention_mask=attn, use_cache=False)
        else:
            with torch.no_grad():
                model(input_ids=input_ids, attention_mask=attn, use_cache=False)
        h_lora = capture.gather_last_token(attn)

        # LoRA OFF (base model), always no-grad + detached.
        capture.output = None
        with model.disable_adapter():
            with torch.no_grad():
                model(input_ids=input_ids, attention_mask=attn, use_cache=False)
        h_base = capture.gather_last_token(attn).detach()
        return h_lora, h_base

    # ── L_preserve at step 0 (should be ~0 since LoRA=identity) ───────────────
    with torch.no_grad():
        b0 = train_prompts[:min(args.per_device_batch_size, len(train_prompts))]
        h_l0, h_b0 = forward_capture(b0, with_grad=False)
        lp0 = float(preserve_loss(h_l0.float(), h_b0.float()))
    print(f"[sanity] L_preserve at step 0 = {lp0:.3e} (expected ~0 at init)\n")

    # ── training loop ────────────────────────────────────────────────────────
    training_log: List[dict] = []
    validation_log: List[dict] = []

    def validate(step: int) -> dict:
        model.eval()
        with torch.no_grad():
            zs = []
            rel_deltas = []
            # Chunk over the fixed held-out eval subset to fit memory.
            for s in range(0, n_val, args.per_device_batch_size):
                chunk = val_prompts[s:s + args.per_device_batch_size]
                h_l, h_b = forward_capture(chunk, with_grad=False)
                zs.append(probe(h_l.float()))
                rel_deltas.append(relative_delta_norm(h_l.float(), h_b.float()))
            z_all = torch.cat(zs, dim=0)                       # (n_val,2)
            rel_all = torch.cat(rel_deltas, dim=0)             # (n_val,)
            l_geom = float(geometric_loss(z_all, val_td))
            pred = torch.cdist(z_all, z_all, p=2).cpu().numpy()
            true = val_td.cpu().numpy()
            iu = np.triu_indices(n_val, k=1)
            from scipy.stats import spearmanr
            rho, _ = spearmanr(pred[iu], true[iu])
        model.train()
        rec = {
            "step": step,
            "val_L_geom": l_geom,
            "val_mean_rel_delta_norm": float(rel_all.mean()),
            "val_spearman_rho": float(rho),
        }
        print(f"  [val] step={step} L_geom={l_geom:.5f} "
              f"mean_rel_delta={rec['val_mean_rel_delta_norm']:.4f} rho={rho:.4f}")
        return rec

    model.train()
    global_step = 0
    t0 = time.time()
    order = list(range(len(train_prompts)))

    for epoch in range(args.epochs):
        random.shuffle(order)
        raw_batches = [order[s:s + args.per_device_batch_size]
                       for s in range(0, len(order), args.per_device_batch_size)]
        # SKIP any batch with <2 examples: a 1-element batch has no pairs and
        # would make the off-diagonal geometric loss a NaN (mean of empty set).
        batches = [b for b in raw_batches if len(b) >= 2]
        optimizer.zero_grad(set_to_none=True)

        for bi, batch_idx in enumerate(batches):
            batch_prompts = [train_prompts[i] for i in batch_idx]
            sidx = [train_sI_idx[i] for i in batch_idx]
            h_lora, h_base = forward_capture(batch_prompts, with_grad=True)
            z = probe(h_lora.float())                                   # (B,2)
            td = true_dist_norm[sidx][:, sidx]                          # (B,B)
            l_geom = geometric_loss(z, td)
            l_preserve = preserve_loss(h_lora.float(), h_base.float())
            l_total = l_geom + args.lambda_reg * l_preserve

            (l_total / args.grad_accum_steps).backward()

            do_step = ((bi + 1) % args.grad_accum_steps == 0) or (bi + 1 == len(batches))
            if do_step:
                grad_norm = torch.nn.utils.clip_grad_norm_(lora_params, MAX_GRAD_NORM)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                with torch.no_grad():
                    mean_rel = float(relative_delta_norm(h_lora.float(), h_base.float()).mean())
                rec = {
                    "step": global_step,
                    "epoch": epoch,
                    "L_geom": float(l_geom.detach()),
                    "L_preserve": float(l_preserve.detach()),
                    "L_total": float(l_total.detach()),
                    "mean_rel_delta_norm": mean_rel,
                    "grad_norm": float(grad_norm),
                    "lr": float(scheduler.get_last_lr()[0]),
                }
                training_log.append(rec)
                print(f"  step={global_step:4d} ep={epoch} "
                      f"L_geom={rec['L_geom']:.5f} L_preserve={rec['L_preserve']:.3e} "
                      f"L_total={rec['L_total']:.5f} rel_delta={mean_rel:.4f} "
                      f"lr={rec['lr']:.2e}")

                if args.val_every_steps > 0 and global_step % args.val_every_steps == 0:
                    validation_log.append(validate(global_step))

    # ── final activation change over the eval subset ─────────────────────────
    model.eval()
    with torch.no_grad():
        rels = []
        for s in range(0, n_val, args.per_device_batch_size):
            chunk = val_prompts[s:s + args.per_device_batch_size]
            h_l, h_b = forward_capture(chunk, with_grad=False)
            rels.append(relative_delta_norm(h_l.float(), h_b.float()))
        rel_all = torch.cat(rels, dim=0).cpu().numpy()
    final_activation_change = {
        "mean_relative_delta_norm": float(np.mean(rel_all)),
        "p95_relative_delta_norm": float(np.percentile(rel_all, 95)),
    }

    # ── save adapter ─────────────────────────────────────────────────────────
    model.save_pretrained(str(adapter_out))
    tokenizer.save_pretrained(str(adapter_out))
    print(f"[INFO] saved LoRA adapter to {adapter_out}")

    # ── write run json ───────────────────────────────────────────────────────
    run = {
        "config": vars(args),
        "model": args.model_id,
        "data": {
            "source": "varying_goal_standard_split",
            "data_dir": str(data_dir),
            "train_file": args.train_file,
            "eval_file": args.eval_file,
            "n_train": len(train_prompts),
            "n_eval": len(eval_prompts),
            "n_val_subset": n_val,
            "n_problems_arg": args.n_problems,
        },
        "geometric_layer": gl,
        "layer_type": ltype,
        "num_layers": n_layers,
        "distance_normalization": {"mean": dist_mu, "std": dist_std},
        "lora_layers": lora_layers,
        "target_modules_matched_in_target_layer": matched,
        "L_preserve_step0": lp0,
        "training_log": training_log,
        "validation_log": validation_log,
        "final_activation_change": final_activation_change,
        "post_training_solve_rate": None,
        "post_training_solve_rate_note": f"run eval harness on {args.adapter_out} separately",
        "runtime_seconds": time.time() - t0,
    }
    (out_dir / "geometric_loss_run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    print(f"[INFO] wrote {out_dir / 'geometric_loss_run.json'}")

    # ── interpretation guide ─────────────────────────────────────────────────
    print("\n" + "=" * 78)
    print("INTERPRETATION GUIDE")
    print("=" * 78)
    if training_log:
        first_geom = training_log[0]["L_geom"]
        last_geom = training_log[-1]["L_geom"]
        drop = (first_geom - last_geom) / first_geom * 100 if first_geom > 0 else 0.0
        print(f"  L_geom: {first_geom:.5f} -> {last_geom:.5f}  ({drop:+.1f}%)")
        print("    * >30% drop = good (geometry is being reshaped toward graph distances).")
    print(f"  mean relative Δactivation over 81 states = "
          f"{final_activation_change['mean_relative_delta_norm']:.4f} "
          f"(p95={final_activation_change['p95_relative_delta_norm']:.4f})")
    print("    * <5% ideal, <10% acceptable (representation stays close to base).")
    print(f"  post-training solve rate: NOT measured here — "
          f"run the eval harness on {args.adapter_out} separately.")
    print("=" * 78)


if __name__ == "__main__":
    main()
