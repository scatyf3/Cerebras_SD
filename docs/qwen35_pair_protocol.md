# Qwen3.5-0.8B draft + Qwen3.5-9B target: protocol

Reference protocol: lls's Qwen3-0.6B + Qwen3-8B large run (upstream/5test `run_large_four.sh`,
42226-row mix `mix_sg_gsm_he_mt_math_mbpp.jsonl`, 3 ep, LR 1e-6, T=1). User decision 2026-12-19:
align everything to it ("对齐lls的配置").

Data (done 2026-12-21) and training (scripts written 2026-12-21, smoke pending) are filled in below.

## Data (regen with Qwen3.5-9B)

Same scripts as upstream/5test, same arguments, target swapped. Launcher: `sdpo/slurm/qwen35_regen.slurm`.
Output: `/scratch/yf3005/gto_data/qwen35_9b/` on Torch.

| source | Qwen3 rows | Qwen3.5 rows | settings | basis |
|---|---|---|---|---|
| alpaca ("sharegpt" in the mix) | 40000 (from 43552 kept) | **18621** (4795/4565/4612/4649 per shard), see D1 | thinking on, T 1.0, top-p 1, max 1800 tok, keep stop + `</think>` | inherited: gen_alpaca_regen.py + NYULAB prep_mix.log |
| gsm8k | 600 | 600 | thinking off, T 0.7, top-p 0.9, 2048 tok | inherited: run_kl0_trio_local_a6000.sh |
| humaneval (non-test) | 82 | 82 | same as gsm8k | inherited: same |
| mt_bench turn 1 | 80 (13 think closed) | 80 (9 think closed) | HF greedy, 512 tok, thinking on | inherited: build_mix regen_mt_bench |
| math500 | 500 | 500 (78 think closed) | vLLM greedy, 2048 tok, thinking on | inherited: regen_math_mbpp.py |
| mbpp | 964 | 964 (905 think closed) | same as math500 | inherited: same |
| val | mixed_val_80 | mixed_val_80 (md5 5848e844…) | original ShareGPT answers, not regenerated | inherited |
| **mix total** | 42226 | **20847** | `aligned_mix/mix_sg_gsm_he_mt_math_mbpp.jsonl` (mix job 27347026, 2026-12-21) | |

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

## Training (KL / D-PACE / D-PAL / GTO)

Launcher: `sdpo/slurm/qwen35_train.slurm` → `sdpo/main_gdn_eagle.py` with `sdpo/qwen35_pair_model.Qwen35PairModel`
(branch `qwen35-train`, which merges `gla-pair` for the shared trainer). Output `/scratch/yf3005/sdpo_qwen35/train/<tag>`.

| item | value | basis |
|---|---|---|
| draft init | Qwen/Qwen3.5-0.8B (pretrained, full model trained) | inherited: run_large_four.sh trains the pretrained Qwen3-0.6B |
| target | Qwen/Qwen3.5-9B, frozen, bf16 | pair definition |
| data | 20847-row mix above; val mixed_val_80 | inherited (regen of lls's mix) |
| tokenization | chat template, thinking on, lls's loss mask (`data_pipeline.build_dataset`, = main_small_lm.py); rows over 2048 tokens dropped; shuffle seed 42 | inherited: main_small_lm.py |
| LR / schedule | peak 1e-6, WarmupDecayLR, warmup min(20, max(2, steps/10)), total steps + 5 | inherited: run_large_four.sh ds_train.json |
| epochs / max_len / seed | 3 / 2048 / 0 | inherited: run_large_four.sh |
| batch | micro 1 x accum 8 x 1 GPU = 8 | fairness: = 4 GPU x micro 1 x accum 2 in run_large_four.sh |
| optimizer | AdamW (0.9, 0.95), wd 0.01, clip 1.0, ZeRO-2 bf16 | inherited: lls ds_zero2 configs (via ds_gla_1gpu.json) |
| KL row | `tf_kl`: mean over supervised rows (loss_mask[:, 1:]) of CE(p_target, log q_draft), fp32 logits | inherited: same loss as lls's `pure_kl` (small_lm_model.py `anchor='kl'`, `anchor_weight='none'`, `aux_loss='none'`: per_pos = -sum p log q, averaged over mask; logits `.float()`), checked against upstream/5test 2026-12-21 |
| D-PACE | `dpace`, alpha 0.1 | inherited: lls 10k bench `--t1_dpace_alpha 0.1` (GLA pair uses the same) |
| D-PAL | `dpal`, rho 0.3, local kl | fairness: GLA pair coefs; upstream Qwen value unknown (**待查**) |
| GTO | `gto`, coef 0.1, reference = initial draft, tree 4,3,2,1,1,1,1, path_topk 4, 2 groups x 4 rows | fairness: GLA pair (deck slide 189 lambda 0.1); never run on Qwen upstream |
| per-epoch eval | qwen35_eval.slurm on hf_epoch_N: T=1.0, thinking on, 40 prompts x 6 benches, tree 4,3,2,1,1,1,1, budget 128, path_topk 4, EAGLE verify | fairness: same as the non-SFT row `q35_0.8b_9b_t1.0_think40_a100` |

GTO trees come from `HybridLM.tree_step` (SpecLA tree-masked verify), the same trees the eval drafts.
CPU test `sdpo/scripts/qwen35/test_pair_model_cpu.py` (ALL PASS 2026-12-21) checks the contexts and trees against
full forwards, the KL loss against a direct computation, draft-only gradients in every mode and the hf_epoch round trip.

### D3: trainer differs from lls's (tooling; the KL loss is the same)

lls trains with `main_small_lm.py` (4 GPU, DeepSpeed). This pair uses `main_gdn_eagle.py` on 1 GPU, like the GLA pair,
because D-PACE / D-PAL / GTO only exist there and all four rows should share one trainer. Data, tokenization, LR schedule,
effective batch and epochs match, and `tf_kl` is the same loss as lls's `pure_kl` (fp32 logits in both). Open: D-PAL's rho has no
Qwen-side upstream value (GLA pair's 0.3 is used).
