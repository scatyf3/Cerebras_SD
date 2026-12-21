#!/bin/bash
# Full tree eval of a Qwen3.5 draft / target pair (default zero-shot 0.8B / 9B), one temperature.
# NUM_SAMPLES (default 80) prompts x 6 benches, thinking off unless THINKING=1, tree (4,3,2,1,1,1,1, budget 128, path_topk 4, EAGLE
# verify, SpecLA tree-masked verify) + chain. Resumable: finished benches are skipped on rerun.
# GPU_CHECK=1 first runs sdpo/scripts/qwen35/gpu_check.py (HybridLM / tree verify vs full forward).
#   sbatch --export=ALL,TEMP=1.0,GPU_CHECK=1 sdpo/slurm/qwen35_eval.slurm
#   sbatch --export=ALL,TEMP=0 sdpo/slurm/qwen35_eval.slurm
# Leshu 5test protocol: --export=ALL,TEMP=1.0,THINKING=1,NUM_SAMPLES=40
# Per-epoch hook of qwen35_train.slurm (main_gdn_eagle.py EVAL_SBATCH): CKPT=<hf_epoch_N> NAME=<run>_e<N>
# take precedence over DRAFT / TAG (the trainer's own DRAFT / TAG are in the exported env).
# L40S only: the H200 / A100 GPU-util auto-cancel would hit this Python-heavy decode loop.
#SBATCH --job-name=q35_eval
#SBATCH --account=torch_pr_111_tandon_advanced
#SBATCH --partition=l40s_public
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=16:00:00
#SBATCH --output=/scratch/yf3005/sdpo_qwen35/logs/%x_%j.log

set -uo pipefail
REPO=${REPO:-/scratch/yf3005/Cerebras_SD_gdn}
cd "$REPO"
SAVEROOT=/scratch/yf3005/sdpo_qwen35
source sdpo/slurm/gdn_common.sh
TARGET=${TARGET:-Qwen/Qwen3.5-9B}
DRAFT=${CKPT:-${DRAFT:-Qwen/Qwen3.5-0.8B}}
TEMP=${TEMP:?set TEMP (1.0 or 0)}
TAG=${NAME:-${TAG:-zeroshot_0.8b_9b_t${TEMP}}}
OUT=${OUT:-$SAVEROOT/eval}
N=${NUM_SAMPLES:-80}
BENCH=${EVAL_BENCH:-sharegpt_gdn_val80,mt_bench,gsm8k,humaneval,math500,mbpp}
mkdir -p "$OUT"
fail=0
THINK_ARG=""
[ "${THINKING:-0}" = "1" ] && THINK_ARG="--thinking"
echo "[q35] git $(git log -1 --oneline) TEMP=$TEMP TAG=$TAG N=$N THINKING=${THINKING:-0} DRAFT=$DRAFT"

if [ "${GPU_CHECK:-0}" = "1" ]; then
  python -u sdpo/scripts/qwen35/gpu_check.py --base-model-path "$TARGET" --draft-model-path "$DRAFT" \
    --output "$OUT/${TAG}_gpu_check.json" || fail=1
fi

python -u sdpo/eval_qwen35_tree.py --base-model-path "$TARGET" --draft-model-path "$DRAFT" \
  --bench-name "$BENCH" --data-dir "$EVAL_DATA" --num-samples "$N" --max-new-tokens 256 \
  --temperature "$TEMP" --draft-mode argmax --verify-mode eagle --top-k 4,3,2,1,1,1,1 \
  --budget 128 --path-topk 4 --batch-size "${BATCH:-16}" --chain-baseline $THINK_ARG \
  --tag "$TAG" --output-dir "$OUT" || fail=1
echo "rc=$fail"
exit $fail
