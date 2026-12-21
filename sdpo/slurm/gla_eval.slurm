#!/bin/bash
# Accept-length eval of a GLA draft on gla-2.7B with SpecLA tree verification (sdpo/eval_gla_tree.py),
# on the Qwen3-0.6B+8B eval protocol: argmax top-k tree 4,3,2,1,1,1,1, budget 128, path_topk 4, EAGLE verify
# (lossless), T=1.0, 256 new tokens, seed 0, the first 40 prompts of mt_bench, gsm8k, humaneval, math500, mbpp
# in two sets: test = repo data/<bench>, train = data/mix_train_questions/<bench> (40 train-mix prompts each).
# Results: $OUT/${NAME}_{test,train}_tree_eagle_t1.0.json. CHAIN=1 adds the gamma-7 chain baseline.
#   untrained draft: sbatch -J gla_ev --export=ALL,NAME=gla340m_base,CKPT=fla-hub/gla-340M-15B,CHAIN=1,OUT=/scratch/yf3005/sdpo_gla/base/eval sdpo/slurm/gla_eval.slurm
#   queued per epoch by main_gdn_eagle.py (gla_train.slurm) with CKPT=<run>/hf_epoch_N, NAME=<tag>_eN
#SBATCH --account=torch_pr_111_tandon_advanced
#SBATCH --partition=a100_tandon,l40s_public
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yf3005/sdpo_gla/logs/eval_%x_%j.log

set -uo pipefail
REPO=${REPO:-/scratch/yf3005/Cerebras_SD_gla}
cd "$REPO"
source sdpo/slurm/gla_common.sh
CKPT=${CKPT:?set CKPT to a draft dir (hf_epoch_N) or fla-hub/gla-340M-15B}
NAME=${NAME:?set NAME}
OUT=${OUT:-$(dirname "$CKPT")/eval}
BENCH=${EVAL_BENCH:-mt_bench,gsm8k,humaneval,math500,mbpp}
rc=0
for SET in ${EVAL_SETS:-test train}; do
  python -u sdpo/eval_gla_tree.py --base-model-path "$BASE" --draft-model-path "$CKPT" \
    --bench-name "$BENCH" --data-dir "$EVAL_DATA/$SET" --num-samples "${NUM_SAMPLES:-40}" \
    --max-new-tokens "${MAX_NEW:-256}" --temperature "${TEMP:-1.0}" --seed "${SEED:-0}" \
    --draft-mode "${DRAFT_MODE:-argmax}" --verify-mode "${VERIFY:-eagle}" --top-k "${TOP_K:-4,3,2,1,1,1,1}" \
    --budget "${BUDGET:-128}" --path-topk "${PATH_TOPK:-4}" --batch-size "${BATCH:-8}" \
    $([ "${CHAIN:-0}" = 1 ] && echo --chain-baseline) \
    --tag "${NAME}_${SET}_tree_${VERIFY:-eagle}_t${TEMP:-1.0}" --output-dir "$OUT" || rc=$?
done
echo "rc=$rc"
exit $rc
