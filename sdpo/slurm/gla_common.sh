# Sourced by the gla_*.slurm scripts: env, paths and defaults for the GLA pair
# (draft fla-hub/gla-340M-15B, target fla-hub/gla-2.7B-100B; sdpo/gla_lm.py).
ENV=${ENV:-/scratch/yf3005/envs/cerebras-sd}
FLA_PKGS=${FLA_PKGS:-/scratch/yf3005/envs/fla_pkgs}   # fla 0.6.1 (chunk_gla kernels only)
BASE=${BASE:-fla-hub/gla-2.7B-100B}
DRAFT0=${DRAFT0:-fla-hub/gla-340M-15B}
GLA_DATA=${GLA_DATA:-/scratch/yf3005/gto_data/gla27b}
SAVEROOT=${SAVEROOT:-/scratch/yf3005/sdpo_gla}
EVAL_DATA=${EVAL_DATA:-/scratch/yf3005/tmp/gla/eval_data}
SHAREGPT=${SHAREGPT:-/scratch/yf3005/.huggingface/hub/datasets--Aeala--ShareGPT_Vicuna_unfiltered/snapshots/8b0048ad6ae8c22f46a78c15559dec98feef5539/ShareGPT_V4.3_unfiltered_cleaned_split.json}

source "$ENV/bin/activate"
export PYTHONPATH="$FLA_PKGS${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME=/scratch/yf3005/.huggingface
export HF_HUB_OFFLINE=1
export TRITON_CACHE_DIR=/scratch/yf3005/.cache/triton
export TOKENIZERS_PARALLELISM=false
mkdir -p "$SAVEROOT/logs" "$TRITON_CACHE_DIR"
echo "[gla] host=$(hostname) job=${SLURM_JOB_ID:-none} gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
