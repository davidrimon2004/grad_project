#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

CKPT_DIR="${1:-./checkpoints/videollava-7b-lora}"
RUN_TAG="${2:-$(basename "${CKPT_DIR}")}"

if [ ! -d "${CKPT_DIR}" ]; then
    echo "[ERROR] Checkpoint directory not found: ${CKPT_DIR}" >&2
    exit 1
fi

MODEL_PATH=${MODEL_PATH:-"/home/aitech/hdd/videollava_models/vicuna-7b-v1.5"}
if [ ! -d "${MODEL_PATH}" ]; then
    MODEL_PATH="lmsys/vicuna-7b-v1.5"
fi

POPE_EVAL_DIR=${POPE_EVAL_DIR:-"./eval/pope"}
CAPTION_EVAL_DIR=${CAPTION_EVAL_DIR:-"./eval/coco_caption"}
RESULTS_DIR=${RESULTS_DIR:-"./eval_results/stage2/${RUN_TAG}"}
PRECISION=${PRECISION:-"fp16"}
RUN_CAPTION=${RUN_CAPTION:-"0"}

mkdir -p "${RESULTS_DIR}/pope"

echo "============================================================"
echo " Stage 2 Paired Gate v2 Ablation Evaluation"
echo "============================================================"
echo "  CKPT_DIR:    ${CKPT_DIR}"
echo "  RUN_TAG:     ${RUN_TAG}"
echo "  MODEL_PATH:  ${MODEL_PATH}"
echo "  RESULTS_DIR: ${RESULTS_DIR}"
echo "  PRECISION:   ${PRECISION}"
echo "  RUN_CAPTION: ${RUN_CAPTION}"
echo "============================================================"

# 1. Inspect checkpoint weights (mm_projector + early_fusion + gate_v2 norm/bias)
python3 scripts/eval_pope_colab.py \
    --action inspect_ckpt \
    --local_ckpt_dir "${CKPT_DIR}"

# 2. Prepare POPE data if missing
if [ ! -f "${POPE_EVAL_DIR}/llava_pope_test.jsonl" ]; then
    python3 scripts/eval_pope_colab.py \
        --action prepare \
        --eval_dir "${POPE_EVAL_DIR}"
fi

POPE_FULL_ANS="${RESULTS_DIR}/pope/${RUN_TAG}_full_answers.jsonl"
POPE_FULL_METRICS="${RESULTS_DIR}/pope/${RUN_TAG}_full_metrics.json"
POPE_ZERO_ANS="${RESULTS_DIR}/pope/${RUN_TAG}_zero_gate_answers.jsonl"
POPE_ZERO_METRICS="${RESULTS_DIR}/pope/${RUN_TAG}_zero_gate_metrics.json"

# 3. POPE with Early-Fusion Gate v2 active
python3 scripts/eval_pope_colab.py \
    --action eval \
    --model_path "${CKPT_DIR}" \
    --model_base "${MODEL_PATH}" \
    --eval_dir "${POPE_EVAL_DIR}" \
    --answers_file "${POPE_FULL_ANS}" \
    --metrics_file "${POPE_FULL_METRICS}" \
    --output_dir "${RESULTS_DIR}/pope" \
    --precision "${PRECISION}" \
    --label "${RUN_TAG} (Early-Fusion Active)"

# 4. POPE with Early-Fusion Gate zeroed (--zero_gate ablation)
python3 scripts/eval_pope_colab.py \
    --action eval \
    --model_path "${CKPT_DIR}" \
    --model_base "${MODEL_PATH}" \
    --eval_dir "${POPE_EVAL_DIR}" \
    --answers_file "${POPE_ZERO_ANS}" \
    --metrics_file "${POPE_ZERO_METRICS}" \
    --output_dir "${RESULTS_DIR}/pope" \
    --precision "${PRECISION}" \
    --zero_gate \
    --label "${RUN_TAG} (Zero-Gate Ablation)"

# 5. Side-by-side POPE comparison report
python3 scripts/eval_pope_colab.py \
    --action compare \
    --metrics_files "${POPE_FULL_METRICS}" "${POPE_ZERO_METRICS}" \
    --names "${RUN_TAG} (Full)" "${RUN_TAG} (Zero-Gate)" \
    --output_dir "${RESULTS_DIR}/pope"

# 6. Optional COCO Karpathy Captioning paired ablation (set RUN_CAPTION=1)
if [ "${RUN_CAPTION}" = "1" ]; then
    mkdir -p "${RESULTS_DIR}/coco_caption"
    if [ ! -f "${CAPTION_EVAL_DIR}/karpathy_test_references.jsonl" ]; then
        python3 scripts/eval_caption_colab.py \
            --action prepare \
            --eval_dir "${CAPTION_EVAL_DIR}" \
            --reuse_val2014_dir "${POPE_EVAL_DIR}/val2014"
    fi

    CAP_FULL_ANS="${RESULTS_DIR}/coco_caption/${RUN_TAG}_full_answers.jsonl"
    CAP_FULL_METRICS="${RESULTS_DIR}/coco_caption/${RUN_TAG}_full_metrics.json"
    CAP_ZERO_ANS="${RESULTS_DIR}/coco_caption/${RUN_TAG}_zero_gate_answers.jsonl"
    CAP_ZERO_METRICS="${RESULTS_DIR}/coco_caption/${RUN_TAG}_zero_gate_metrics.json"

    python3 scripts/eval_caption_colab.py \
        --action eval \
        --model_path "${CKPT_DIR}" \
        --model_base "${MODEL_PATH}" \
        --eval_dir "${CAPTION_EVAL_DIR}" \
        --answers_file "${CAP_FULL_ANS}" \
        --metrics_file "${CAP_FULL_METRICS}" \
        --output_dir "${RESULTS_DIR}/coco_caption" \
        --precision "${PRECISION}" \
        --label "${RUN_TAG} (Early-Fusion Active)"

    python3 scripts/eval_caption_colab.py \
        --action eval \
        --model_path "${CKPT_DIR}" \
        --model_base "${MODEL_PATH}" \
        --eval_dir "${CAPTION_EVAL_DIR}" \
        --answers_file "${CAP_ZERO_ANS}" \
        --metrics_file "${CAP_ZERO_METRICS}" \
        --output_dir "${RESULTS_DIR}/coco_caption" \
        --precision "${PRECISION}" \
        --zero_gate \
        --label "${RUN_TAG} (Zero-Gate Ablation)"

    python3 scripts/eval_caption_colab.py \
        --action compare \
        --metrics_files "${CAP_FULL_METRICS}" "${CAP_ZERO_METRICS}" \
        --names "${RUN_TAG} (Full)" "${RUN_TAG} (Zero-Gate)" \
        --output_dir "${RESULTS_DIR}/coco_caption"
fi
