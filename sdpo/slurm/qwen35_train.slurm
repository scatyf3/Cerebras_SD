#!/bin/bash
# Chain-baseline training for the Qwen3.5 pair with sdpo/main_gdn_eagle.py (Qwen3.5 target ->
# qwen35_pair_model.Qwen35PairModel): standalone draft LM Qwen/Qwen3.5-0.8B, frozen target Qwen/Qwen3.5-9B,
# data = the Qwen3.5-9B regen of lls's Qwen3 mix (qwen35_regen.slurm; protocol card docs/qwen35_pair_protocol.md).
# Same trainer, modes and coefficients as the GLA pair rows (gla_train.slurm):
#   KL     : MODE=tf_kl
#   D-PACE : MODE=dpace   (DPACE_ALPHA=0.1, lls's 10k-bench --t1_dpace_alpha 0.1)
#   D-PAL  : MODE=dpal    (DPAL_RHO=0.3, DPAL_LOCAL=kl)
#   GTO    : MODE=gto     (GTO_COEF=0.1; reference = DRAFT)
# Training hyperparameters of the Qwen3-0.6B+8B large run (run_large_four.sh): from the pretrained draft, LR 1e-6,
# 3 epochs, max_len 2048 (longer rows dropped, as main_small_lm.py), seed 0, effective batch 8
# (micro 1 x accum 8 here = 4 GPU x micro 1 x accum 2 there), warmup min(20, max(2, steps/10)), total = steps + 5.
# Per epoch, qwen35_eval.slurm is queued on hf_epoch_N with the non-SFT row's protocol
# (T=1.0, thinking on, 40 prompts x 6 benches: TEMP / THINKING / NUM_SAMPLES below).
#
# One run per job:   sbatch -J q35_kl --export=ALL,TAG=q35_kl_s0,MODE=tf_kl sdpo/slurm/qwen35_train.slurm
# Several runs on one GPU (independent processes, each run's math unchanged):
#   sbatch -J q35_pack --export=ALL,PACK="q35_kl_s0:tf_kl q35_dpace_s0:dpace" sdpo/slurm/qwen35_train.slurm
#   smoke: --export=ALL,TAG=smoke_gto,MODE=gto,MAX_TRAIN_SAMPLES=32,EPOCHS=1,NO_EVAL=1,SAVE_EVERY=16,SAVEROOT=/scratch/yf3005/sdpo_qwen35_dbg
#SBATCH --account=torch_pr_111_tandon_advanced
#SBATCH --partition=h200_tandon,a100_tandon
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yf3005/sdpo_qwen35/logs/train_%x_%j.log

set -uo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "$REPO"
export REPO
SAVEROOT=${SAVEROOT:-/scratch/yf3005/sdpo_qwen35/train}
source sdpo/slurm/gdn_common.sh
Q35_DATA=${Q35_DATA:-/scratch/yf3005/gto_data/qwen35_9b}
BASE=${Q35_TARGET:-Qwen/Qwen3.5-9B}
DRAFT=${DRAFT:-Qwen/Qwen3.5-0.8B}
PACK=${PACK:-${TAG:?set TAG or PACK}:${MODE:?set MODE (tf_kl|dpace|dpal|gto)}}
LR=${LR:-1e-6}
EPOCHS=${EPOCHS:-3}
TRAIN=${TRAIN:-$Q35_DATA/aligned_mix/mix_sg_gsm_he_mt_math_mbpp.jsonl}
VAL=${VAL:-$Q35_DATA/prompts/mixed_val_80.jsonl}
DS=${DS:-sdpo/scripts/gla/ds_gla_1gpu.json}
WARMUP_RULE=${WARMUP_RULE:-large_four}
[ -s "$TRAIN" ] || { echo "missing $TRAIN"; exit 1; }
[ -s "$VAL" ] || { echo "missing $VAL"; exit 1; }
if [ "${NO_EVAL:-0}" != 1 ]; then
  export EVAL_SBATCH=${EVAL_SBATCH:-$REPO/sdpo/slurm/qwen35_eval.slurm}
  export TEMP=${EVAL_TEMP:-1.0} THINKING=${EVAL_THINKING:-1} NUM_SAMPLES=${EVAL_NUM_SAMPLES:-40}
fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
JID=${SLURM_JOB_ID:-0}
mkdir -p "$SAVEROOT/logs"
echo "[q35] git $(git log -1 --oneline) PACK=$PACK LR=$LR EPOCHS=$EPOCHS TRAIN=$TRAIN"
nvidia-smi dmon -s um -d 60 > "$SAVEROOT/logs/dmon_${SLURM_JOB_NAME:-q35}_${JID}.txt" 2>&1 &
DMON=$!

run_one() {  # run_one TAG MODE PORT
  local tag=$1 mode=$2 port=$3 save=$SAVEROOT/$1
  mkdir -p "$save"
  python -m deepspeed.launcher.runner --num_gpus 1 --master_port "$port" sdpo/main_gdn_eagle.py \
    --deepspeed_config "$DS" --basepath "$BASE" --draftpath "$DRAFT" \
    --trainpath "$TRAIN" --testpath "$VAL" --savedir "$save" --mode "$mode" \
    --lr "$LR" --warmup_rule "$WARMUP_RULE" --num_epochs "$EPOCHS" --seed "${SEED:-0}" --max_len "${MAX_LEN:-2048}" \
    ${MAX_TRAIN_SAMPLES:+--max_train_samples $MAX_TRAIN_SAMPLES} \
    --dpace_alpha "${DPACE_ALPHA:-0.1}" --dpal_rho "${DPAL_RHO:-0.3}" --dpal_local "${DPAL_LOCAL:-kl}" \
    --gto_coef "${GTO_COEF:-0.1}" --save_every_steps "${SAVE_EVERY:-1000}" ${EXTRA_ARGS:-}
}

NRUN=$(echo $PACK | wc -w)
declare -a PIDS=() NAMES=()
i=0
for item in $PACK; do
  tag=${item%%:*}; mode=${item##*:}
  port=$((29500 + (JID % 200) * 4 + i))
  if [ "$NRUN" -eq 1 ]; then
    run_one "$tag" "$mode" "$port" &
  else
    run_one "$tag" "$mode" "$port" > "$SAVEROOT/logs/train_${tag}_${JID}.log" 2>&1 &
  fi
  PIDS+=($!); NAMES+=("$tag")
  echo "[q35] started $tag ($mode) pid=$! port=$port"
  i=$((i + 1))
done
rc=0
for k in "${!PIDS[@]}"; do
  wait "${PIDS[$k]}"; r=$?
  echo "[q35] ${NAMES[$k]} rc=$r"
  [ $r -ne 0 ] && rc=$r
done
kill $DMON 2>/dev/null
echo "rc=$rc"
exit $rc
