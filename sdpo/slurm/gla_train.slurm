#!/bin/bash
# Chain-baseline training for the GLA pair with sdpo/main_gdn_eagle.py (GLA target -> gla_pair_model.GlaPairModel):
# standalone draft LM fla-hub/gla-340M-15B, frozen target fla-hub/gla-2.7B-100B, data = target regen (gla_regen.slurm).
# Same trainer, modes and per-epoch eval hook as the GDN-1.3B baseline rows (gdn_eagle_train.slurm):
#   KL     : MODE=tf_kl
#   D-PACE : MODE=dpace   (DPACE_ALPHA=0.1, lls's 10k-bench --t1_dpace_alpha 0.1)
#   D-PAL  : MODE=dpal    (DPAL_RHO=0.3, DPAL_LOCAL=kl)
#   GTO    : MODE=gto     (GTO_COEF=0.1, deck slide 189 "GTO ... Lamda = 0.1"; reference = DRAFT)
# Training hyperparameters of the Qwen3-0.6B+8B large run (run_large_four.sh): from the pretrained draft, LR 1e-6,
# 3 epochs, max_len 2048, seed 0, effective batch 8 (micro 1 x accum 8 here = 4 GPU x micro 1 x accum 2 there),
# warmup min(20, max(2, steps/10)), total = steps + 5. gla_eval.slurm is queued per epoch.
#
# One run per job:   sbatch -J gla_kl --export=ALL,TAG=gla340m_kl_s0,MODE=tf_kl sdpo/slurm/gla_train.slurm
# Several runs on the same GPU (the GLA pair alone keeps an A100 at ~35% SM, under Torch's 50% cancel line;
# runs are independent processes, so each run's math is unchanged):
#   sbatch -J gla_kl_dpace --export=ALL,PACK="gla340m_kl_s0:tf_kl gla340m_dpace_s0:dpace" sdpo/slurm/gla_train.slurm
#   smoke: sbatch -J gla_smoke -p l40s_public -t 00:40:00 --export=ALL,TAG=smoke_gto,MODE=gto,MAX_TRAIN_SAMPLES=64,EPOCHS=1,NO_EVAL=1 sdpo/slurm/gla_train.slurm
#SBATCH --account=torch_pr_111_tandon_advanced
#SBATCH --partition=a100_tandon,l40s_public
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yf3005/sdpo_gla/logs/train_%x_%j.log

set -uo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "$REPO"
source sdpo/slurm/gla_common.sh
PACK=${PACK:-${TAG:?set TAG or PACK}:${MODE:?set MODE (tf_kl|dpace|dpal|gto)}}
DRAFT=${DRAFT:-$DRAFT0}
LR=${LR:-1e-6}
EPOCHS=${EPOCHS:-3}
TRAIN=${TRAIN:-$GLA_DATA/split/train.jsonl}
VAL=${VAL:-$GLA_DATA/split/val80.jsonl}
DS=${DS:-sdpo/scripts/gla/ds_gla_1gpu.json}
WARMUP_RULE=${WARMUP_RULE:-large_four}
[ -s "$TRAIN" ] || { echo "missing $TRAIN"; exit 1; }
if [ "${NO_EVAL:-0}" != 1 ]; then export EVAL_SBATCH=${EVAL_SBATCH:-$REPO/sdpo/slurm/gla_eval.slurm}; fi
JID=${SLURM_JOB_ID:-0}
nvidia-smi dmon -s u -d 60 > "$SAVEROOT/logs/dmon_${SLURM_JOB_NAME:-gla}_${JID}.txt" 2>&1 &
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
  echo "[gla] started $tag ($mode) pid=$! port=$port"
  i=$((i + 1))
done
rc=0
for k in "${!PIDS[@]}"; do
  wait "${PIDS[$k]}"; r=$?
  echo "[gla] ${NAMES[$k]} rc=$r"
  [ $r -ne 0 ] && rc=$r
done
kill $DMON 2>/dev/null
echo "rc=$rc"
exit $rc
