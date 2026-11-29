#!/usr/bin/env python3
"""Diagnostic smoke test: Gemma 4 31B-IT on ONE ToH prompt under three sampling modes.

Motivation: the Stage-1 run (job 28746016) shows 0/81 completions after ~30 min on
2x H100 while Qwen (same protocol) finished 81x32k in 88 min on 1x H100. Leading
hypothesis: the guided-regex FSM (`(?s)^.*?moves=...`) applied over the WHOLE output
masks Gemma's channel-switch tokens (`<|channel>`, `<channel|>` -- single vocab
tokens), trapping the model in an endless thought channel -> every trace runs to
the 32k cap. Qwen's think blocks are plain text (``), so the FSM never
blocked them.

Variants (run each in a fresh process; jobs/gemma4_smoke_test.job loops all three):
  A  guided_regex over whole output     -- the mode the main run uses
  B  no regex                          -- free-form
  C  engine-level reasoning_parser=gemma4 + guided_regex
                                       -- candidate fix: reasoning free,
                                         regex scoped outside the thought channel

A healthy trace should contain a channel switch (<channel|>) and a final
answer with `moves = [...]`, finishing at end_of_turn well before the cap.
"""

import argparse
import sys
import time

sys.path.insert(0, ".")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["A", "B", "C"], required=True)
    p.add_argument("--model", default="/scratch-shared/dpereira/gemma-4-31b-it")
    p.add_argument("--max_tokens", type=int, default=2048)
    p.add_argument("--max_model_len", type=int, default=16384)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.92)
    args = p.parse_args()

    from transformers import AutoTokenizer
    from generate import build_final_output_regex, build_prompts, enumerate_states

    tok = AutoTokenizer.from_pretrained(args.model)
    prompts, _ = build_prompts(tok, enumerate_states(4)[:1], 4, enable_thinking=True)
    prompt = prompts[0]  # a plain str (not the list!)
    n_tok = len(tok(prompt, add_special_tokens=False)["input_ids"])
    print(f"[prompt] {n_tok} tokens | tail={prompt[-40:]!r}", flush=True)

    from vllm import LLM, SamplingParams

    base = dict(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5,
                max_tokens=args.max_tokens)

    llm_kwargs = dict(model=args.model, dtype="bfloat16",
                      max_model_len=args.max_model_len,
                      gpu_memory_utilization=args.gpu_memory_utilization,
                      trust_remote_code=True, seed=42)

    if args.variant == "C":
        from vllm.config.structured_outputs import StructuredOutputsConfig
        llm_kwargs["structured_outputs_config"] = StructuredOutputsConfig(
            reasoning_parser="gemma4")
        print("[mode] C: engine reasoning_parser=gemma4 + guided_regex", flush=True)
    elif args.variant == "A":
        print("[mode] A: guided_regex over whole output (main-run mode)", flush=True)
    else:
        print("[mode] B: no regex (free-form)", flush=True)

    llm = LLM(**llm_kwargs)

    # Mirror generate.py create_sampling_params exactly (incl. its fallback
    # chain: the main run logs showed it lands on structured_outputs=...).
    if args.variant in ("A", "C"):
        regex = build_final_output_regex(4)
        try:
            sp = SamplingParams(**base, guided_regex=regex)
            print("[sp] via SamplingParams(guided_regex=...)", flush=True)
        except TypeError:
            from vllm.sampling_params import StructuredOutputsParams
            sp = SamplingParams(**base,
                                structured_outputs=StructuredOutputsParams(regex=regex))
            print("[sp] via SamplingParams(structured_outputs=...)", flush=True)
    else:
        sp = SamplingParams(**base)
        print("[sp] no regex", flush=True)

    t0 = time.time()
    outs = llm.generate([prompt], sp)
    o = outs[0].outputs[0]
    text = o.text
    print(f"\n===== variant {args.variant} ({time.time()-t0:.0f}s) =====", flush=True)
    print(f"  finish_reason={o.finish_reason}  tokens={len(o.token_ids)}")
    for m in ["<|channel>", "<channel|>", "moves"]:
        print(f"  contains {m!r}: {m in text}")
    print("  head:", repr(text[:160]))
    print("  tail:", repr(text[-240:]))
    healthy = ("<channel|>" in text) and ("moves" in text)
    print(f"\n[verdict {args.variant}] "
          + ("HEALTHY (channel switch + moves list)" if healthy
             else "TRAPPED/BLOCKED (no channel switch or no moves list)"), flush=True)


if __name__ == "__main__":
    main()