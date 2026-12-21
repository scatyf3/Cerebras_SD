#!/bin/bash
# gla-2.7B answers to the Qwen3-0.6B+8B training prompts (sdpo/data/regen_gdn.py dispatches to GLALM):
# PROMPTS = the 42226 prompts of mix_sg_gsm_he_mt_math_mbpp (ShareGPT 40000, GSM8K 600, HumanEval 82,
# MT-Bench 80, MATH-500 500, MBPP 964), answers dropped. Sampling as the Qwen ShareGPT regen: T 0.7, top-p 0.9,
# up to 1024 new tokens. One shard per array task; each appends to $GLA_DATA/raw/shard<i>.jsonl and resumes
# after a requeue. VAL=1 regenerates mixed_val_80's prompts into $GLA_DATA/raw_val/val80.jsonl (one task).
#   smoke: sbatch -J gla_regen_smoke --array=0 --time=00:30:00 --export=ALL,NUM_SHARDS=1,MAX_SAMPLES=256 sdpo/slurm/gla_regen.slurm
#   full:  sbatch -J gla_regen --array=0-3 sdpo/slurm/gla_regen.slurm
#   val:   sbatch -J gla_regen_val --array=0 --time=01:00:00 --export=ALL,VAL=1 sdpo/slurm/gla_regen.slurm
# Prompts: gunzip data/mix_prompts/*.jsonl.gz into $GLA_DATA/prompts/. Then (sdpo/slurm/gla_split.slurm):
#   python sdpo/scripts/gla/make_mix_split.py --raw $GLA_DATA/raw --raw-val $GLA_DATA/raw_val --prompts $PROMPTS --out $GLA_DATA/split --eval-data $EVAL_DATA
#SBATCH --account=torch_pr_111_tandon_advanced
#SBATCH --partition=a100_tandon,l40s_public
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yf3005/sdpo_gla/logs/regen_%x_%A_%a.log

set -uo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "$REPO"
source sdpo/slurm/gla_common.sh
PROMPTS=${PROMPTS:-$GLA_DATA/prompts/mix_sg_gsm_he_mt_math_mbpp_prompts.jsonl}
SHARD=${SLURM_ARRAY_TASK_ID:-0}
MAX_SAMPLES=${MAX_SAMPLES:-0}
if [ "${VAL:-0}" = 1 ]; then
  DATA=$GLA_DATA/prompts/mixed_val_80_prompts.jsonl NUM_SHARDS=1 SHARD=0
  OUT_DIR=$GLA_DATA/raw_val OUT_NAME=val80.jsonl
else
  DATA=$PROMPTS NUM_SHARDS=${NUM_SHARDS:-4}
  OUT_DIR=${OUT_DIR:-$GLA_DATA/raw$([ "$MAX_SAMPLES" != 0 ] && echo _smoke)} OUT_NAME=shard${SHARD}.jsonl
fi
[ -s "$DATA" ] || { echo "missing $DATA"; exit 1; }
mkdir -p "$OUT_DIR"
python -u sdpo/data/regen_gdn.py --model "$BASE" --data "$DATA" \
  --output "$OUT_DIR/$OUT_NAME" --shard "$SHARD" --num-shards "$NUM_SHARDS" \
  --max-samples "$MAX_SAMPLES" --batch-size "${BATCH:-128}" --max-new-tokens "${MAX_NEW:-1024}" \
  --temperature "${TEMP:-0.7}" --top-p "${TOP_P:-0.9}"
rc=$?
echo "rc=$rc"
exit $rc
