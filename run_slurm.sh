#!/bin/bash
#SBATCH --job-name=mta_bus
#SBATCH --output=../logs/mta_%j.out
#SBATCH --error=../logs/mta_%j.err
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --chdir=/u/gxe5dg/ml_training/new

# ── optional overrides (pass via --export at submission time) ─────────────────
#   MODEL      : rnn | rf | both         (default: both)
#   HIDDEN     : LSTM hidden size        (default: 128)
#   LAYERS     : LSTM layers             (default: 2)
#   DROPOUT    : dropout rate            (default: 0.2)
#   LR         : Adam learning rate      (default: 1e-3)
#   BATCH      : batch size              (default: 64)
#   EPOCHS     : max epochs              (default: 50)
#   PATIENCE   : early-stop patience     (default: 7)
#   RF_SEARCH  : RF random-search iters  (default: 20)
#   OUT_DIR    : output directory        (default: outputs/<job-id>)
#   CACHE_DIR  : trip cache directory    (default: trips_cache)

MODEL="${MODEL:-rnn}"
HIDDEN="${HIDDEN:-128}"
LAYERS="${LAYERS:-2}"
DROPOUT="${DROPOUT:-0.2}"
LR="${LR:-1e-3}"
BATCH="${BATCH:-64}"
EPOCHS="${EPOCHS:-50}"
PATIENCE="${PATIENCE:-7}"
RF_SEARCH="${RF_SEARCH:-20}"
OUT_DIR="${OUT_DIR:-outputs/${SLURM_JOB_ID}}"
CACHE_DIR="${CACHE_DIR:-trips_cache}"

mkdir -p "${OUT_DIR}" "${CACHE_DIR}"

echo "=========================================="
echo "Job ID     : ${SLURM_JOB_ID}"
echo "Node       : $(hostname)"
echo "Started    : $(date)"
echo "GPU        : ${CUDA_VISIBLE_DEVICES:-<auto>}"
echo "MODEL      : ${MODEL}"
echo "HIDDEN     : ${HIDDEN}  LAYERS: ${LAYERS}  DROPOUT: ${DROPOUT}"
echo "LR         : ${LR}  BATCH: ${BATCH}"
echo "EPOCHS     : ${EPOCHS}  PATIENCE: ${PATIENCE}"
echo "OUT_DIR    : ${OUT_DIR}"
echo "CACHE_DIR  : ${CACHE_DIR}"
echo "=========================================="

module load gcc/14.2.0 python/3.12.3 cuda/12.8.1
source ~/.venv/bin/activate

export PYTHONUNBUFFERED=1

DATA_DIR="../data/parsed"

python -u train.py \
    --csv "${DATA_DIR}/mta_1706_parsed.csv" \
          "${DATA_DIR}/mta_1708_parsed.csv" \
          "${DATA_DIR}/mta_1710_parsed.csv" \
          "${DATA_DIR}/mta_1712_parsed.csv" \
    --model        "${MODEL}"     \
    --cache-dir    "${CACHE_DIR}" \
    --output-dir   "${OUT_DIR}"   \
    --hidden       "${HIDDEN}"    \
    --layers       "${LAYERS}"    \
    --dropout      "${DROPOUT}"   \
    --lr           "${LR}"        \
    --batch        "${BATCH}"     \
    --epochs       "${EPOCHS}"    \
    --patience     "${PATIENCE}"  \
    --rf-search    "${RF_SEARCH}"

EXIT_CODE=$?
echo ""
echo "Finished : $(date)"
echo "Exit code: ${EXIT_CODE}"
exit ${EXIT_CODE}
