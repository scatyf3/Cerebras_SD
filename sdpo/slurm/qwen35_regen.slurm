#!/bin/bash
# Qwen3.5-9B training data for the Qwen3.5-0.8B draft, built exactly like lls's Qwen3-8B mix
# (NYULAB /mnt/ssd_ext/lls/cerebras_sd/data/aligned_mix/mix_sg_gsm_he_mt_math_mbpp.jsonl, 42226 rows):
# the same scripts (upstream/5test, unchanged) with the same arguments, target swapped to Qwen3.5-9B.
#
#   source     rows  script                                   thinking  decoding                    max tokens  filter
#   alpaca     40000 tree_eal/gen_alpaca_regen.py, 4 shards   on        T 1.0, top-p 1, seed 1000+i 1800 (len 2560) stop + </think>
#              (mix label "sharegpt"; all unique Alpaca prompts, then build_mix reservoir-samples 40000 with seed 0)
#   gsm8k      600   data/prepare_bench_regen.py              off       T 0.7, top-p 0.9            2048        none
#   humaneval  82    data/prepare_bench_regen.py (non-test)   off       T 0.7, top-p 0.9            2048        none
#   mt_bench   80    build_mix regen_mt_bench (HF generate)   on        greedy                      512         none
#   math500    500   tree_eal/regen_math_mbpp.py              on        greedy, seed 0              2048        non-empty
#   mbpp       964   tree_eal/regen_math_mbpp.py              on        greedy, seed 0              2048        non-empty
#   val        mixed_val_80.jsonl as is (original ShareGPT answers, not regenerated; md5 5848e844...)
# Sources of these settings: run_kl0_trio_local_a6000.sh (gsm8k / humaneval / mt), the NYULAB logs
# logs/kl0_trio/prep_*.log and logs/aligned_rsd_trio/prep_mix.log, the 40k / 42k mix meta.json files.
# MT-Bench goes through sdpo/scripts/qwen35/regen_mt_bench_q35.py: same function, Qwen3.5 loader.
# The Qwen3.5 template puts "<think>\n" in the generation prompt, so replies start inside the think
# block; the template renders such a reply the same as one that starts with "<think>\n".
#
# Protocol card and deviations (D1: Alpaca keep rate 37% vs 84%): docs/qwen35_pair_protocol.md
# STEP=smoke  1 GPU: every generator on a few prompts -> $OUT/smoke
# STEP=alpaca array 0-3: one Alpaca shard per task
# STEP=bench  1 GPU: gsm8k, humaneval, math500, mbpp, mt_bench (resumable)
# STEP=mix    CPU: cat shards, build_mix_sg_gsm_he_mt.py (40k), build_mix_math_mbpp.py (42k)
#   sbatch -J q35_regen_smoke --export=ALL,STEP=smoke --time=02:00:00 sdpo/slurm/qwen35_regen.slurm
#   sbatch -J q35_regen_alpaca --array=0-3 --export=ALL,STEP=alpaca sdpo/slurm/qwen35_regen.slurm
#   sbatch -J q35_regen_bench --export=ALL,STEP=bench sdpo/slurm/qwen35_regen.slurm
#   sbatch -J q35_regen_mix -p cpu_short --gres=none --export=ALL,STEP=mix sdpo/slurm/qwen35_regen.slurm
#SBATCH --account=torch_pr_111_tandon_advanced
#SBATCH --partition=l40s_public,a100_tandon,h200_tandon
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yf3005/sdpo_qwen35/logs/regen_%x_%A_%a.log

set -uo pipefail
REPO=${REPO:-/scratch/yf3005/Cerebras_SD_gdn}
ENV=${ENV:-/scratch/yf3005/envs/cerebras-sd}
MODEL=${MODEL:-Qwen/Qwen3.5-9B}
OUT=${OUT:-/scratch/yf3005/gto_data/qwen35_9b}
P=$OUT/prompts   # math500_prompts.jsonl, mbpp_prompts.jsonl, mixed_val_80.jsonl copied from NYULAB aligned_mix/
STEP=${STEP:?set STEP=smoke|alpaca|bench|mix}

source "$ENV/bin/activate"
export HF_HOME=/scratch/yf3005/.huggingface HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_CACHE_ROOT=/scratch/yf3005/.cache/vllm TRITON_CACHE_DIR=/scratch/yf3005/.cache/triton
mkdir -p "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" /scratch/yf3005/sdpo_qwen35/logs
cd "$REPO"
echo "[q35_regen] STEP=$STEP host=$(hostname) job=${SLURM_JOB_ID:-none} task=${SLURM_ARRAY_TASK_ID:-} git=$(git log -1 --format=%h) dirty=$(git status --porcelain | wc -l) start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
fail=0
run() { echo "+ $*"; "$@" || { echo "FAILED rc=$? : $*"; fail=1; }; }

bench() {  # $1 = out dir, $2 = gsm8k n, $3 = humaneval limit ("" = all), $4 = math/mbpp prompt dir, $5 = mt limit
  local d=$1; mkdir -p "$d"
  run python -u sdpo/data/prepare_bench_regen.py --bench gsm8k --model "$MODEL" \
    --output "$d/gsm8k_qwen35_9b_regen.jsonl" --num-samples "$2" --tensor-parallel-size 1 \
    --max-tokens 2048 --gpu-mem-util 0.85 --no-thinking --resume
  run python -u sdpo/data/prepare_bench_regen.py --bench humaneval --model "$MODEL" \
    --output "$d/humaneval_qwen35_9b_regen.jsonl" ${3:+--num-samples $3} --tensor-parallel-size 1 \
    --max-tokens 2048 --gpu-mem-util 0.85 --no-thinking --resume \
    --humaneval-test-jsonl "$REPO/data/humaneval/question.jsonl"
  for b in math500 mbpp; do
    run python -u sdpo/scripts/tree_eal/regen_math_mbpp.py --model "$MODEL" \
      --prompts "$4/${b}_prompts.jsonl" --out "$d/${b}_qwen35_9b_regen.jsonl"
  done
  local mt=$d/mt_bench_qwen35_9b_regen.jsonl
  if [ -s "$mt" ]; then echo "[mt] reuse $mt"; else
    run python -u sdpo/scripts/qwen35/regen_mt_bench_q35.py --model "$MODEL" \
      --questions "$REPO/data/mt_bench/question.jsonl" --out "$mt" ${5:+--limit $5}
  fi
}

stats() {
  python - "$@" <<'PY'
import json, sys
for path in sys.argv[1:]:
    try:
        rows = [json.loads(l) for l in open(path)]
        a = [r["conversations"][1]["value"] for r in rows]
    except FileNotFoundError:
        print(f"{path}: missing"); continue
    except (KeyError, IndexError, json.JSONDecodeError) as e:
        print(f"{path}: not a regen file ({e!r})"); continue
    c = sorted(len(x) for x in a) or [0]
    print(f"{path}: rows {len(rows)} think_open {sum('<think>' in x for x in a)} "
          f"think_closed {sum('</think>' in x for x in a)} chars p50 {c[len(c)//2]} max {c[-1]}")
PY
}

# gen_alpaca_regen.py has no __main__ guard. Under Qwen3.5 CUDA is up before LLM(),
# vLLM switches to spawn, and the child re-runs the script as __main__ (smoke 27238206).
# Run it under a non-__main__ name from `python -c`, so the child has no main file to
# re-run. The script itself is unchanged from upstream/5test.
alpaca_gen() {
  run python -u -c 'import runpy, sys; p = sys.argv[1]; sys.argv = sys.argv[1:]; runpy.run_path(p, run_name="alpaca_regen")' \
    sdpo/scripts/tree_eal/gen_alpaca_regen.py "$@"
}

case $STEP in
  smoke)
    S=$OUT/smoke; mkdir -p "$S/prompts"
    head -8 "$P/math500_prompts.jsonl" > "$S/prompts/math500_prompts.jsonl"
    head -8 "$P/mbpp_prompts.jsonl" > "$S/prompts/mbpp_prompts.jsonl"
    alpaca_gen --model "$MODEL" --shard 0 --num_shards 4 \
      --limit "${SMOKE_ALPACA:-256}" --out "$S/alpaca_shard_0.jsonl"
    bench "$S" 16 8 "$S/prompts" 2
    stats "$S"/*.jsonl
    ;;
  alpaca)
    SHARD=${SLURM_ARRAY_TASK_ID:?array task id}
    mkdir -p "$OUT/alpaca_regen"
    alpaca_gen --model "$MODEL" --shard "$SHARD" --num_shards 4 \
      --out "$OUT/alpaca_regen/shard_$SHARD.jsonl"
    stats "$OUT/alpaca_regen/shard_$SHARD.jsonl"
    ;;
  bench)
    bench "$OUT/bench" 600 "" "$P" ""
    stats "$OUT"/bench/*.jsonl
    ;;
  mix)
    M=$OUT/aligned_mix; mkdir -p "$M"
    cat "$OUT"/alpaca_regen/shard_{0,1,2,3}.jsonl > "$OUT/alpaca_qwen35_9b_regen.jsonl"
    run python -u sdpo/scripts/tree_eal/build_mix_sg_gsm_he_mt.py --out-dir "$M" \
      --sharegpt "$OUT/alpaca_qwen35_9b_regen.jsonl" \
      --gsm8k "$OUT/bench/gsm8k_qwen35_9b_regen.jsonl" --humaneval "$OUT/bench/humaneval_qwen35_9b_regen.jsonl" \
      --mt-bench-questions "$REPO/data/mt_bench/question.jsonl" --mt-regen "$OUT/bench/mt_bench_qwen35_9b_regen.jsonl" \
      --n-sharegpt 40000 --n-gsm8k 600 --seed 0 --mix-name mix_sg_gsm_he_mt_40k.jsonl
    run python -u sdpo/scripts/tree_eal/build_mix_math_mbpp.py --base-mix "$M/mix_sg_gsm_he_mt_40k.jsonl" \
      --math-regen "$OUT/bench/math500_qwen35_9b_regen.jsonl" --mbpp-regen "$OUT/bench/mbpp_qwen35_9b_regen.jsonl" \
      --out "$M/mix_sg_gsm_he_mt_math_mbpp.jsonl"
    stats "$OUT/alpaca_qwen35_9b_regen.jsonl" "$M/mix_sg_gsm_he_mt_math_mbpp.jsonl"
    md5sum "$P/mixed_val_80.jsonl"
    ;;
  *) echo "unknown STEP=$STEP"; fail=1 ;;
esac
echo "[q35_regen] end=$(date -Is) rc=$fail"
exit $fail
