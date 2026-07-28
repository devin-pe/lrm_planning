# Transformers Struggle to Use Their Emergent World Models: A Case Study on the Tower of Hanoi

Reproduction guide for all experiments in the AAAI-2027 submission
(`AAAI_2027/AnonymousSubmission2027.tex`) and its technical appendix
(`AAAI_2027/Appendix.tex`).

The paper has two experimental tracks:

- **Small Transformers** (Sec. *Small Transformers*, Appendix A–C, G) — a 6-layer
  GPT-2-style model trained from scratch on 4-disk flat-to-flat traces, then
  probed / patched.
- **Large Reasoning Models** (Sec. *Large Reasoning Models*, Appendix D–F) —
  Qwen3.6-27B and DeepSeek-R1-Distill-Qwen-32B, probed through generation and
  steered at inference.

All experiments run on a SLURM cluster (`gpu_h100` / `gpu_a100` partitions) via
the job files in `jobs/`. Each job reads overridable environment variables;
override them at submission time with
`sbatch --export=ALL,VAR=value,... jobs/<file>.job`. Logs are written to
`work/<job-name>_<jobid>.out`.

> **Path conventions.** The commands below use two placeholders that you must
> export to match your environment before submitting jobs:
> - `REPO_ROOT` — the checkout of this repository.
> - `SCRATCH` — a large scratch directory for Hugging Face / Torch caches and
>   downloaded model weights.
>
> Set, for example:
> ```bash
> export REPO_ROOT=/path/to/lrm_planning
> export SCRATCH=/path/to/scratch
> ```
> The job scripts read `SCRATCH_DIR` for cache placement and `MODEL_PATH` /
> `MODEL_NAME` for model weights. Model weights are expected under
> `$SCRATCH/qwen3.6-27b` and `$SCRATCH/deepseek-r1-qwen32b` (see *Setup*).

---

## Paper artifact → command index

| Paper artifact | Track | Job |
|---|---|---|
| **Table 1** — flat-to-flat baselines | LRM | `jobs/new_baseline_vllm.job` (local: Qwen, DeepSeek-Distill); `jobs/new_baseline.job` (hosted: DeepSeek-R1, Kimi-K2, gpt-oss) |
| **Table 2 / Fig. 1** — SEP distance probe + Sierpiński 2D | Toy | `jobs/probe/probe.job` |
| **Table "per-disk"** — per-disk acc. + principal angles | Toy | `jobs/probe/representation_analysis.job` |
| **Table "patching"** — activation patching at SEP | Toy | `jobs/probe/activation_patching.job` |
| **Table "posA"** (Appendix E) — Position-A per-layer probe | LRM | `jobs/qwen_probe.job`, `jobs/deepseek_r1_qwen32b_probe.job` |
| **Table "posBC"** + **posBC-deepseek** (Appendix F) — through-generation probe | LRM | `jobs/qwen_probe_generation.job`, `jobs/deepseek_r1_qwen32b_probe_generation.job` |
| **Table "steering"** — activation steering (always-steer) | LRM | `jobs/steer_qwen.job`, `jobs/steer_deepseek_r1_qwen32b.job` |
| **Fig. "dimred"** (Appendix A) — PCA/t-SNE/UMAP grid | Toy | `jobs/analyze_toh_transformer.job` |
| **Table "move-probe"** (Appendix B) — move-token probes | Toy | `jobs/probe/probe_move_tokens.job`, `probe_nonlinear.job`, `probe_multi_position.job` |
| **Fig. "sae"** (Appendix C) — sparse-autoencoder control | Toy | `jobs/probe/sae_analysis.job` |
| Generation settings (Appendix D) | LRM | `T=1.0, top_p=0.95, top_k=20` (baked into the probe/baseline jobs) |

---

## 0. Setup

From the repository root:

```bash
cd "$REPO_ROOT"
module load 2025 Python/3.13.1-GCCcore-14.2.0 CUDA/12.8.0
python -m venv env && source env/bin/activate
pip install -r requirements.txt
```

The jobs load this module stack and activate `env/` themselves. Hugging Face /
Torch caches default to `$SCRATCH/*` via the `SCRATCH_DIR` env var.

A one-shot install/upgrade job (`jobs/install_env.job`) pins a vLLM nightly
wheel and a `transformers` main build that exposes the Qwen3.5 config, and
removes any externally-built `flash-attn` wheel:

```bash
sbatch --export=ALL,SCRATCH_DIR=$SCRATCH jobs/install_env.job
```

### Model weights (LRM track only — run once)

```bash
sbatch --export=ALL,TARGET_DIR=$SCRATCH/qwen3.6-27b,SCRATCH_DIR=$SCRATCH jobs/predownload_qwen36.job
sbatch --export=ALL,TARGET_DIR=$SCRATCH/deepseek-r1-qwen32b,SCRATCH_DIR=$SCRATCH jobs/predownload_deepseek_r1_qwen32b.job
```

---

## 1. Small-Transformer track

**Dependency order:** `train` → `evaluate` → {`probe`, `representation_analysis`,
move-token probes, `sae_analysis`}. `activation_patching` and `analyze`
need only the checkpoint (or nothing).

Model: 6 layers, `d_model=128`, 4 heads, 50 epochs, `n=4` (81 configs → 6,480
`(s_I,s_G)` pairs, 5,184 train / 1,296 val, seed 42). Training data is generated
**in-process** by `toh_transformer/data.py` — there is no separate data-gen job.

```bash
# 1a. Train (builds data internally) → toh_transformer/checkpoints/n4/{best,epoch_0005..0050}.pt
sbatch jobs/train/train.job

# 1b. Evaluate checkpoints → toh_transformer/eval_output/  (needed by probes below)
sbatch jobs/evaluate_toh_transformer.job

# 1c. SEP distance-matching probe — Table 2 + Fig. 1 (Sierpiński 2D, epochs 5/25/50)
sbatch jobs/probe/probe.job
#   loops over every epoch_*.pt; per-layer Spearman/Pearson + 2D plots in toh_transformer/probe/

# 1d. Per-disk probes + principal angles (unified→factored) — "per-disk" table
sbatch --export=ALL,CHECKPOINT=toh_transformer/checkpoints/n4/best.pt,LAYER=5 \
  jobs/probe/representation_analysis.job

# 1e. Activation patching at SEP (layers 4/5/6) — "patching" table
sbatch --export=ALL,CHECKPOINT=toh_transformer/checkpoints/n4/best.pt,FULL_SWEEP_LAYERS=4,5,6 \
  jobs/probe/activation_patching.job

# 1f. Move-token probes — "move-probe" table (Appendix B)
sbatch --export=ALL,CHECKPOINT=toh_transformer/checkpoints/n4/best.pt jobs/probe/probe_move_tokens.job
sbatch --export=ALL,CHECKPOINT=toh_transformer/checkpoints/n4/best.pt jobs/probe/probe_nonlinear.job
sbatch --export=ALL,CHECKPOINT=toh_transformer/checkpoints/n4/best.pt jobs/probe/probe_multi_position.job
#   probe_multi_position sweeps window sizes {1,2,3,5,8,15}; K=15 is the paper's best

# 1g. Sparse-autoencoder control at layers 4-5 — Fig. "sae" (Appendix C)
sbatch --export=ALL,CHECKPOINT=toh_transformer/checkpoints/n4/best.pt,LAYERS=4,5 \
  jobs/probe/sae_analysis.job

# 1h. PCA/t-SNE/UMAP grid — Fig. "dimred" (Appendix A)
sbatch --export=ALL,CHECKPOINTS_CSV=toh_transformer/checkpoints/n4/epoch_0005.pt,toh_transformer/checkpoints/n4/epoch_0025.pt,toh_transformer/checkpoints/n4/epoch_0050.pt \
  jobs/analyze_toh_transformer.job
```

> **Note:** jobs 1d/1f/1g read `evaluation_results.json` produced by 1b. Their
> default `EVAL_RESULTS` may point at a top-level path; if the file lives in a
> per-checkpoint subdir (`toh_transformer/eval_output/n4/<ckpt>/`), override
> `EVAL_RESULTS=` to the actual path.

---

## 2. Large Reasoning Model track

**Dependency order:** `predownload` → `probe` → `probe_generation` → `steer`.
Steering consumes `hidden_states.pt` (and the eval-results JSON) written by the
probe step.

Sampling for all generation (Appendix D): `T=1.0`, `top_p=0.95`, `top_k=20`.

### 2a. Baselines — Table 1

Local frontier models (vLLM). `PROBLEM_MODE=nonstandard` = flat-to-flat;
`standard` = tower-to-tower. Set `NUM_PROBLEMS=100`.

```bash
# Qwen3.6-27B, flat-to-flat, 100 instances over n=3,4,5
sbatch --export=ALL,MODEL_PATH=$SCRATCH/qwen3.6-27b,MODEL_ALIAS=qwen3.6-27b,\
NUM_PROBLEMS=100,DISK_RANGE=3,4,5,PROBLEM_MODE=nonstandard,SCRATCH_DIR=$SCRATCH \
  jobs/new_baseline_vllm.job

# DeepSeek-R1-Distill-Qwen-32B, flat-to-flat
sbatch --export=ALL,MODEL_PATH=$SCRATCH/deepseek-r1-qwen32b,MODEL_ALIAS=deepseek-r1-qwen32b,\
NUM_PROBLEMS=100,DISK_RANGE=3,4,5,PROBLEM_MODE=nonstandard,SCRATCH_DIR=$SCRATCH \
  jobs/new_baseline_vllm.job
```

Hosted models in Table 1 (DeepSeek-R1, Kimi-K2-Think, gpt-oss-120b) run through
`jobs/new_baseline.job` (OpenRouter; needs an API key in `.env`). Results →
`new_baseline_results/run_<ts>_<alias>/`, scored by `verify_optimality_results.py`
(auto-run at job end; also available standalone as `jobs/verify_optimality.job`).

### 2b. Position-A probe sweep — Table "posA" (Appendix E)

Generates traces (`generate.py`) then runs the Position-A per-layer distance +
per-disk probes (`probe.py`), writing `hidden_states.pt`.

```bash
sbatch --export=ALL,MODEL_NAME=$SCRATCH/qwen3.6-27b,\
OUTPUT_DIR=outputs/qwen_probe,SCRATCH_DIR=$SCRATCH jobs/qwen_probe.job

sbatch --export=ALL,MODEL_NAME=$SCRATCH/deepseek-r1-qwen32b,\
OUTPUT_DIR=outputs/deepseek_r1_qwen32b_probe,SCRATCH_DIR=$SCRATCH \
  jobs/deepseek_r1_qwen32b_probe.job
```

### 2c. Through-generation probe — Tables "posBC" + "posBC-deepseek"

Positions A/B/C probing. Override `LAYERS=24,36,48` to match the paper's tables.

```bash
sbatch --export=ALL,MODEL_NAME=$SCRATCH/qwen3.6-27b,\
GENERATED_TEXTS=outputs/qwen_probe/generated_texts.json,LAYERS=24,36,48,\
OUTPUT_DIR=outputs/qwen_probe_generation,SCRATCH_DIR=$SCRATCH \
  jobs/qwen_probe_generation.job

sbatch --export=ALL,MODEL_NAME=$SCRATCH/deepseek-r1-qwen32b,\
GENERATED_TEXTS=outputs/deepseek_r1_qwen32b_probe/generated_texts.json,LAYERS=24,36,48,\
OUTPUT_DIR=outputs/deepseek_r1_qwen32b_probe_generation,SCRATCH_DIR=$SCRATCH \
  jobs/deepseek_r1_qwen32b_probe_generation.job
```

### 2d. Activation steering — Table "steering"

The paper uses the **always-steer** regime (`ALWAYS_STEER=1`): the steering vector
is injected at every generated token, tracking the board via a symbolic tracker.
Qwen at layer 28, DeepSeek at layer 44. Applied only to failed problems
(`FAILED_ONLY=1`, the default).

```bash
# Qwen3.6-27B — layer 28, α sweep {0.5,1,2,5,10}; peaks at α=2 (33→59 optimal on 81 configs)
sbatch --export=ALL,MODEL_NAME=$SCRATCH/qwen3.6-27b,\
HIDDEN_STATES=outputs/qwen_probe/hidden_states.pt,PROBE_DIR=outputs/qwen_probe,\
EVAL_RESULTS=outputs/qwen_probe/evaluate_qwen_results.json,\
LAYER=28,ALPHAS=0.5,1,2,5,10,ALWAYS_STEER=1,SCRATCH_DIR=$SCRATCH,\
OUTPUT_DIR=outputs/qwen_steering_always \
  jobs/steer_qwen.job

# DeepSeek-R1-Distill-Qwen-32B — layer 44 (intervention does not transfer)
sbatch --export=ALL,MODEL_NAME=$SCRATCH/deepseek-r1-qwen32b,\
HIDDEN_STATES=outputs/deepseek_r1_qwen32b_probe/hidden_states.pt,\
PROBE_DIR=outputs/deepseek_r1_qwen32b_probe,\
EVAL_RESULTS=outputs/deepseek_r1_qwen32b_probe/validation_results.json,\
LAYER=44,ALPHAS=0.5,1,2,5,10,ALWAYS_STEER=1,BATCH_SIZE=2,SCRATCH_DIR=$SCRATCH,\
OUTPUT_DIR=outputs/deepseek_r1_qwen32b_steering_always \
  jobs/steer_deepseek_r1_qwen32b.job
```

> `ALPHAS` contains commas, which collide with `--export` parsing — the value
> above works because the job splits on it internally, but if you hit parsing
> issues, rely on the job's default `ALPHAS` instead of overriding it.
> DeepSeek always-steer at `BATCH_SIZE>2` OOMs on an H100 (the clone-and-return
> hook fires every token over the full trace); keep `BATCH_SIZE=2`.
>
> Layer 44 is DeepSeek's top Position-A probe layer (Appendix Table "posA":
> ρ=0.936, nearest-state acc 0.988). The paper's steering Table used layer 36;
> both are documented here — swap `LAYER=36` to reproduce the table exactly.

---

## Notes & caveats (from the paper)

- Several figures/tables are **single-seed**; the steering results are reported
  as lower bounds (one hyperparameter setting, constrained token budget for
  tractability).
- Steering peaks at an interior α (≈2 for Qwen) and destabilises generation at
  large α — the effect is non-monotonic.
- The steering method relies on an external symbolic state-tracker that recomputes
  the true board after each committed move.
