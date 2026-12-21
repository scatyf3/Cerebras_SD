#!/bin/bash
# CPU job: build $GLA_DATA/split/{train,val80}.jsonl from the gla_regen.slurm outputs (make_mix_split.py) and
# the eval_data/{test,train} symlinks. Queue it after the regen jobs:
#   sbatch -J gla_split --dependency=afterok:<regen_array>:<regen_val> sdpo/slurm/gla_split.slurm
#SBATCH --account=torch_pr_111_tandon_advanced
#SBATCH --partition=cpu_short
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/yf3005/sdpo_gla/logs/split_%x_%j.log

set -uo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "$REPO"
source sdpo/slurm/gla_common.sh
PROMPTS=${PROMPTS:-$GLA_DATA/prompts/mix_sg_gsm_he_mt_math_mbpp_prompts.jsonl}
python -u sdpo/scripts/gla/make_mix_split.py --raw "$GLA_DATA/raw" --raw-val "$GLA_DATA/raw_val" \
  --prompts "$PROMPTS" --out "$GLA_DATA/split" --eval-data "$EVAL_DATA"
rc=$?
wc -l "$GLA_DATA"/split/*.jsonl
echo "rc=$rc"
exit $rc
