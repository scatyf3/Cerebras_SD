#!/bin/bash
# Packing check inside a held GPU (torch-gpu-hold): run PACK via gla_train.slurm for DUR seconds,
# sample SM util / memory every 10 s, then stop the runs.
#   PACK="dbg_kl:tf_kl dbg_dpace:dpace" WARMUP_RULE=qwen DPACE_ALPHA=0.5 DUR=900 NAME=a bash sdpo/scripts/gla/pack_check.sh
set -u
cd /scratch/yf3005/Cerebras_SD_gla
OUT=/scratch/yf3005/sdpo_gla_dbg
mkdir -p $OUT/logs
for item in $PACK; do rm -rf "$OUT/${item%%:*}"; done
export SAVEROOT=$OUT NO_EVAL=1 SAVE_EVERY=0 PACK
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used --format=csv,noheader -l 10 > $OUT/logs/smi_${NAME}.csv &
SMI=$!
setsid bash sdpo/slurm/gla_train.slurm > $OUT/logs/driver_${NAME}.log 2>&1 &
DRV=$!
sleep ${DUR:-900}
kill -- -$DRV 2>/dev/null; sleep 5
for item in $PACK; do pkill -f "savedir $OUT/${item%%:*} " 2>/dev/null; done; sleep 5
kill $SMI 2>/dev/null
echo "[pack_check] $NAME done"
