# Qwen3.5-0.8B draft + Qwen3.5-9B target: protocol

Reference protocol: lls's Qwen3-0.6B + Qwen3-8B large run (upstream/5test `run_large_four.sh`,
42226-row mix `mix_sg_gsm_he_mt_math_mbpp.jsonl`, 3 ep, LR 1e-6, T=1). User decision 2026-12-19:
align everything to it ("对齐lls的配置").

Only the data section is filled so far. Training and eval settings come next, once the regen is done.

## Data (regen with Qwen3.5-9B)

Same scripts as upstream/5test, same arguments, target swapped. Launcher: `sdpo/slurm/qwen35_regen.slurm`.
Output: `/scratch/yf3005/gto_data/qwen35_9b/` on Torch.

| source | Qwen3 rows | Qwen3.5 rows | settings | basis |
|---|---|---|---|---|
| alpaca ("sharegpt" in the mix) | 40000 (from 43552 kept) | **~19k expected, see D1** | thinking on, T 1.0, top-p 1, max 1800 tok, keep stop + `</think>` | inherited: gen_alpaca_regen.py + NYULAB prep_mix.log |
| gsm8k | 600 | 600 | thinking off, T 0.7, top-p 0.9, 2048 tok | inherited: run_kl0_trio_local_a6000.sh |
| humaneval (non-test) | 82 | 82 | same as gsm8k | inherited: same |
| mt_bench turn 1 | 80 (13 think closed) | 80 (9 think closed) | HF greedy, 512 tok, thinking on | inherited: build_mix regen_mt_bench |
| math500 | 500 | 500 (78 think closed) | vLLM greedy, 2048 tok, thinking on | inherited: regen_math_mbpp.py |
| mbpp | 964 | 964 (905 think closed) | same as math500 | inherited: same |
| val | mixed_val_80 | mixed_val_80 (md5 5848e844…) | original ShareGPT answers, not regenerated | inherited |

In the bench sources, a reply whose think block never closes is kept and the template wraps it, the same as in
the Qwen3 mix. This is not a deviation.

## Deviations from the reference

### D1: Alpaca keeps about half as many rows (forced; accepted 2026-12-20)

- What happened: under the same 1800-token cap and the same filter (finish_reason stop and `</think>` present),
  Qwen3.5-9B shard 0 kept **4795 / 13001 = 37%**. Qwen3-8B kept 43552 / 52002 = 84%.
  The smoke run on 256 prompts gave 109 / 256 = 43%. Qwen3.5 thinks longer.
- Effect: all 52002 unique Alpaca prompts are already used, so about 19k Alpaca rows instead of 40000.
  The mix is about 21.4k rows instead of 42226. Steps per epoch drop to about half of the Qwen3 run.
  The filter also prefers prompts with short reasoning, so the Alpaca part leans toward easier prompts.
- Decision (user, 2026-12-20): keep the 1800-token cap and accept the smaller mix.
  - Kept because the generation settings stay identical to lls's.
  - Every arm in this table (KL / D-PACE / D-PAL / GTO) trains on the same mix, so the arms stay comparable.
  - Rejected alternative: raising the cap to about 4096. All 4 shards would have to be redone, and many rows
    would then be longer than the training max_len of 2048.
- Basis type: fairness. All arms share the mix; the gap to Qwen3 is reported, not hidden.
- Report: fill in the final Alpaca and mix row counts after job 27347026, and state this on the sheet's protocol row.

### D2: MT-Bench is loaded through a wrapper

`sdpo/scripts/qwen35/regen_mt_bench_q35.py` runs lls's `regen_mt_bench` unchanged, but loads the model with
`qwen35_pair.load_qwen35`. `AutoModelForCausalLM` can silently load random weights for the composite Qwen3.5
checkpoint. Decoding is unchanged. This is a tooling change, not a protocol change.
