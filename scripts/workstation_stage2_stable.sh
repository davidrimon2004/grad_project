#!/usr/bin/env bash
# Stabilized Stage 2 Workstation Preset Script (100k + NLP, LoRA LR 5e-5, Projector LR 1e-5)
#
# All recommended Stage 2 stabilization defaults are baked in so no manual
# environment variable overrides are needed:
#   - Dataset:      100k image VQA subset + nlp_tune.json (~2,916 steps total)
#   - Learning Rate: 5e-5 (LoRA) / 1e-5 (mm_projector + early_fusion)
#   - Output Dir:   ./checkpoints/videollava-7b-lora-stable (preserves ckpt-250)
#   - Safety Nets:  ARCHIVE_MILESTONE_EVERY=250, DIVERGE_GUARD=1, GDrive watcher
#
# Usage:
#   bash scripts/workstation_stage2_stable.sh train [--bg]   # Launch stabilized run
#   bash scripts/workstation_stage2_stable.sh --bg           # Shorthand for 'train --bg'
#   bash scripts/workstation_stage2_stable.sh status         # Check GPUs, logs & milestones
#   bash scripts/workstation_stage2_stable.sh eval [ckpt] [tag]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PROJECT_ROOT="/home/aitech/hdd/grad_project_david/grad_project_david"
if [ -f "${SCRIPT_DIR}/../videollava/train/train.py" ]; then
    PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
else
    PROJECT_ROOT="${PROJECT_ROOT:-${DEFAULT_PROJECT_ROOT}}"
fi

if [ ! -d "${PROJECT_ROOT}" ]; then
    echo "[ERROR] PROJECT_ROOT does not exist: ${PROJECT_ROOT}" >&2
    exit 1
fi
cd "${PROJECT_ROOT}"

CACHE_OUT="${CACHE_OUT:-/home/aitech/hdd/videollava_embeddings}"
FINETUNE_DATA_BASE="${FINETUNE_DATA_BASE:-${PROJECT_ROOT}/llava_all_image_video}"
LOG_DIR="${LOG_DIR:-/home/aitech/hdd/finetune_logs}"
OUTPUT_DIR="${OUTPUT_DIR:-./checkpoints/videollava-7b-lora-stable}"
PRETRAIN_ADAPTER="${PRETRAIN_ADAPTER:-./checkpoints/videollava-7b-pretrain/checkpoint-800/mm_projector.bin}"
CONDA_ENV="${CONDA_ENV:-videollava}"

SUBSET_JSON="${SUBSET_JSON:-${CACHE_OUT}/subsets/llava_image_tune_100k_seed42.json}"
INCLUDE_NLP="${INCLUDE_NLP:-1}"
NLP_JSON="${FINETUNE_DATA_BASE}/ft_json/nlp_tune.json"

LEARNING_RATE="${LEARNING_RATE:-5e-5}"
MM_PROJECTOR_LR="${MM_PROJECTOR_LR:-1e-5}"
WARMUP_RATIO="${WARMUP_RATIO:-0.05}"
SAVE_STEPS="${SAVE_STEPS:-100}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-3}"
ARCHIVE_MILESTONE_EVERY="${ARCHIVE_MILESTONE_EVERY:-250}"
FREEZE_MM_PROJECTOR="${FREEZE_MM_PROJECTOR:-False}"
REQUIRE_EARLY_FUSION_WEIGHTS="${REQUIRE_EARLY_FUSION_WEIGHTS:-True}"
DIVERGE_GUARD="${DIVERGE_GUARD:-1}"
DIVERGE_RATIO="${DIVERGE_RATIO:-2.0}"
GDRIVE_AUTO_UPLOAD="${GDRIVE_AUTO_UPLOAD:-1}"
AUTO_RESUME_ON_CRASH="${AUTO_RESUME_ON_CRASH:-1}"
MAX_AUTO_RETRIES="${MAX_AUTO_RETRIES:-20}"
MAX_CONSECUTIVE_NO_PROGRESS="${MAX_CONSECUTIVE_NO_PROGRESS:-2}"
RETRY_SLEEP_SECS="${RETRY_SLEEP_SECS:-20}"

TRAIN_LOG="${LOG_DIR}/finetune_lora_stable.log"
STATUS_FILE="${STATUS_FILE:-${LOG_DIR}/finetune_lora_stable_status.txt}"

export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-"1"}
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-"1"}

mkdir -p "${LOG_DIR}"

if [ "$#" -eq 0 ]; then
    MODE="train"
elif [ "${1}" = "--bg" ]; then
    MODE="train"
else
    MODE="${1}"
    shift || true
fi

BG_MODE=0
ARGS=()
for arg in "$@"; do
    if [ "${arg}" = "--bg" ]; then
        BG_MODE=1
    else
        ARGS+=("${arg}")
    fi
done

if [ "${BG_MODE}" -eq 1 ]; then
    case "${MODE}" in
        train|eval)
            BG_LOG="${LOG_DIR}/workstation_stage2_stable_${MODE}.log"
            SELF_PATH="${PROJECT_ROOT}/scripts/workstation_stage2_stable.sh"
            if [ ! -f "${SELF_PATH}" ]; then
                SELF_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
            fi
            nohup bash "${SELF_PATH}" "${MODE}" ${ARGS[@]+"${ARGS[@]}"} > "${BG_LOG}" 2>&1 &
            BG_PID=$!
            echo "Started stabilized '${MODE}' in background (PID ${BG_PID})"
            echo "  Train log: ${TRAIN_LOG}"
            echo "  BG log:    ${BG_LOG}"
            echo "  Watch:     tail -f ${TRAIN_LOG}"
            echo "  Status:    bash ${SELF_PATH} status"
            exit 0
            ;;
        *)
            echo "[WARN] --bg is only used with train|eval; running '${MODE}' in foreground."
            ;;
    esac
fi

activate_conda() {
    if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
        # shellcheck disable=SC1091
        source "$HOME/miniconda3/etc/profile.d/conda.sh"
        conda activate "${CONDA_ENV}" || true
    elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
        # shellcheck disable=SC1091
        source "$HOME/anaconda3/etc/profile.d/conda.sh"
        conda activate "${CONDA_ENV}" || true
    elif command -v conda >/dev/null 2>&1; then
        eval "$(conda shell.bash hook)"
        conda activate "${CONDA_ENV}" || true
    fi
}

ensure_gdrive_watcher() {
    if [ -f "${PROJECT_ROOT}/scripts/start_gdrive_watcher.sh" ]; then
        bash "${PROJECT_ROOT}/scripts/start_gdrive_watcher.sh" stop || true
        bash "${PROJECT_ROOT}/scripts/start_gdrive_watcher.sh" start || true
        bash "${PROJECT_ROOT}/scripts/start_gdrive_watcher.sh" status || true
    fi
}

latest_ckpt_step() {
    local max_step=0
    local d base num
    if [ -d "${OUTPUT_DIR}" ]; then
        for d in "${OUTPUT_DIR}"/checkpoint-*; do
            [ -d "${d}" ] || continue
            base="$(basename "${d}")"
            num="${base#checkpoint-}"
            if [[ "${num}" =~ ^[0-9]+$ ]] && [ "${num}" -gt "${max_step}" ]; then
                max_step="${num}"
            fi
        done
    fi
    echo "${max_step}"
}

do_train() {
    if pgrep -f "videollava/train/train_mem\.py" >/dev/null 2>&1; then
        echo "[ERROR] Another videollava/train/train_mem.py process is already running:" >&2
        pgrep -af "videollava/train/train_mem\.py" >&2 || true
        echo "        Stop the existing run first to avoid GPU memory collisions." >&2
        exit 1
    fi

    activate_conda
    ensure_gdrive_watcher

    if [ ! -f "${PRETRAIN_ADAPTER}" ]; then
        echo "[ERROR] PRETRAIN_ADAPTER not found: ${PRETRAIN_ADAPTER}" >&2
        exit 1
    fi

    if [ ! -f "${SUBSET_JSON}" ]; then
        local source_json="${FINETUNE_DATA_BASE}/ft_json/llava_image_tune_.json"
        if [ ! -f "${source_json}" ]; then
            echo "[ERROR] Missing ${SUBSET_JSON} and source JSON ${source_json}" >&2
            exit 1
        fi
        echo "[Subset] ${SUBSET_JSON} not found; generating 10k/50k/100k Stage 2 subsets..."
        python3 "${PROJECT_ROOT}/scripts/create_ablation_subsets.py" \
            --input "${source_json}" \
            --output_dir "${CACHE_OUT}/subsets" \
            --prefix llava_image_tune \
            --sizes 10000 50000 100000 \
            --seed 42
        if [ ! -f "${SUBSET_JSON}" ]; then
            echo "[ERROR] Subset generation finished but ${SUBSET_JSON} is still missing." >&2
            exit 1
        fi
    fi

    if [ "${INCLUDE_NLP}" = "1" ]; then
        if [ ! -f "${NLP_JSON}" ]; then
            echo "[ERROR] Missing ${NLP_JSON} (set INCLUDE_NLP=0 to train image-only)" >&2
            exit 1
        fi
        DATA_PATH="${SUBSET_JSON} ${NLP_JSON}"
    else
        DATA_PATH="${SUBSET_JSON}"
    fi

    export PRETRAIN_ADAPTER
    export DATA_PATH
    export EMBED_CACHE_DIR="${EMBED_CACHE_DIR:-${CACHE_OUT}}"
    export OUTPUT_DIR
    export FREEZE_MM_PROJECTOR
    export REQUIRE_EARLY_FUSION_WEIGHTS
    export LEARNING_RATE
    export MM_PROJECTOR_LR
    export WARMUP_RATIO
    export SAVE_STEPS
    export SAVE_TOTAL_LIMIT
    export ARCHIVE_MILESTONE_EVERY
    export DIVERGE_GUARD
    export DIVERGE_RATIO
    export GDRIVE_AUTO_UPLOAD
    export STATUS_FILE

    echo "============================================================"
    echo " Stabilized Stage 2 LoRA + Early-Fusion Gate v2 Preset"
    echo "   DATA_PATH:         ${DATA_PATH}"
    echo "   OUTPUT_DIR:        ${OUTPUT_DIR}"
    echo "   PRETRAIN_ADAPTER:  ${PRETRAIN_ADAPTER}"
    echo "   LEARNING_RATE:     ${LEARNING_RATE} (LoRA)"
    echo "   MM_PROJECTOR_LR:   ${MM_PROJECTOR_LR} (mm_projector + early_fusion)"
    echo "   WARMUP_RATIO:      ${WARMUP_RATIO}"
    echo "   SAVE / MILESTONE:  every ${SAVE_STEPS} / every ${ARCHIVE_MILESTONE_EVERY}"
    echo "   DIVERGE_GUARD:     ${DIVERGE_GUARD} (ratio=${DIVERGE_RATIO})"
    echo "   AUTO_RESUME:       ${AUTO_RESUME_ON_CRASH} (max=${MAX_AUTO_RETRIES}, no_prog_cap=${MAX_CONSECUTIVE_NO_PROGRESS})"
    echo "   TRAIN_LOG:         ${TRAIN_LOG}"
    echo "   STATUS_FILE:       ${STATUS_FILE}"
    echo "============================================================"

    local total_retries=0
    local no_progress_retries=0
    local rc=0
    local step_before=0
    local step_after=0

    while true; do
        step_before="$(latest_ckpt_step)"

        set +e
        bash "${PROJECT_ROOT}/scripts/v1_5/finetune_lora.sh" \
            2>&1 | tee -a "${TRAIN_LOG}"
        rc="${PIPESTATUS[0]}"
        set -e

        if [ "${rc}" -eq 0 ]; then
            if [ -f "${OUTPUT_DIR}/non_lora_trainables.bin" ]; then
                date > "${OUTPUT_DIR}/completed.flag"
            fi
            break
        fi

        if [ -f "${OUTPUT_DIR}/completed.flag" ]; then
            break
        fi

        if [ "${AUTO_RESUME_ON_CRASH}" != "1" ]; then
            echo "[AutoResume] Disabled (AUTO_RESUME_ON_CRASH=${AUTO_RESUME_ON_CRASH}); exiting with rc=${rc}." | tee -a "${TRAIN_LOG}"
            exit "${rc}"
        fi

        if [ -f "${TRAIN_LOG}" ] && tail -n 40 "${TRAIN_LOG}" | grep -q "DIVERGE_GUARD"; then
            echo "[AutoResume] Halting: DIVERGE_GUARD triggered in recent log (rc=${rc})." | tee -a "${TRAIN_LOG}"
            exit "${rc}"
        fi

        step_after="$(latest_ckpt_step)"
        if [ "${step_after}" -gt "${step_before}" ]; then
            no_progress_retries=0
        else
            no_progress_retries=$((no_progress_retries + 1))
            if [ "${no_progress_retries}" -gt "${MAX_CONSECUTIVE_NO_PROGRESS}" ]; then
                echo "[AutoResume] Halting: ${no_progress_retries} consecutive crashes without advancing past checkpoint-${step_after} (rc=${rc})." | tee -a "${TRAIN_LOG}"
                exit "${rc}"
            fi
        fi

        total_retries=$((total_retries + 1))
        if [ "${total_retries}" -gt "${MAX_AUTO_RETRIES}" ]; then
            echo "[AutoResume] Halting: reached MAX_AUTO_RETRIES=${MAX_AUTO_RETRIES} (last checkpoint-${step_after}, rc=${rc})." | tee -a "${TRAIN_LOG}"
            exit "${rc}"
        fi

        echo "[AutoResume] Training exited with rc=${rc} (latest checkpoint-${step_after}). Cleaning up and auto-resuming in ${RETRY_SLEEP_SECS}s (retry ${total_retries}/${MAX_AUTO_RETRIES}, no-progress ${no_progress_retries}/${MAX_CONSECUTIVE_NO_PROGRESS})..." | tee -a "${TRAIN_LOG}"
        pkill -f "videollava/train/train_mem\.py" >/dev/null 2>&1 || true
        sleep "${RETRY_SLEEP_SECS}"
        ensure_gdrive_watcher
    done
}

do_eval() {
    activate_conda
    local ckpt_dir="${1:-${OUTPUT_DIR}}"
    local run_tag="${2:-stage2_stable}"
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
    RUN_CAPTION="${RUN_CAPTION:-1}" \
        bash "${PROJECT_ROOT}/scripts/v1_5/eval/eval_stage2_ablation.sh" \
        "${ckpt_dir}" "${run_tag}" \
        2>&1 | tee "${LOG_DIR}/eval_${run_tag}.log"
    if [ "${ckpt_dir}" = "${OUTPUT_DIR}" ]; then
        date > "${OUTPUT_DIR}/eval_completed.flag"
    fi
}

do_status() {
    echo "=== Active Training / Watcher Processes ==="
    ps aux | grep -E "train_mem\.py|eval_stage2_ablation\.sh|gdrive_checkpoint_watcher\.py" | grep -v grep || echo "  (none running)"
    echo ""
    echo "=== Google Drive Watcher ==="
    if [ -f "${PROJECT_ROOT}/scripts/start_gdrive_watcher.sh" ]; then
        bash "${PROJECT_ROOT}/scripts/start_gdrive_watcher.sh" status || true
    fi
    echo ""
    if command -v nvidia-smi >/dev/null 2>&1; then
        echo "=== GPU Status ==="
        nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader || true
        echo ""
    fi
    echo "=== Recent Stabilized Stage 2 Highlights (${TRAIN_LOG}) ==="
    if [ -f "${TRAIN_LOG}" ]; then
        grep -E "Loaded early_fusion|Image cache active|\[STEP |\[Milestone\]|\[Optimizer\]|DIVERGE_GUARD|\[AutoResume\]" "${TRAIN_LOG}" | tail -n 20 || true
    else
        echo "  (no finetune_lora_stable.log yet)"
    fi
    echo ""
    if [ -f "${STATUS_FILE}" ]; then
        echo "=== Status File (${STATUS_FILE}) ==="
        tail -n 10 "${STATUS_FILE}" || true
        echo ""
    fi
    echo "=== Archived Weight-Only Milestones (${OUTPUT_DIR}/milestones) ==="
    ls -lh "${OUTPUT_DIR}/milestones" 2>/dev/null || echo "  (none yet)"
}

do_help() {
    echo "Usage: $0 {train [--bg]|--bg|status|eval [ckpt_dir] [run_tag]|help}"
    echo ""
    echo "Baked-in stabilized Stage 2 defaults:"
    echo "  DATA_PATH       = 100k image subset + nlp_tune.json"
    echo "  LEARNING_RATE   = 5e-5  (LoRA)"
    echo "  MM_PROJECTOR_LR = 1e-5  (mm_projector + early_fusion)"
    echo "  OUTPUT_DIR      = ./checkpoints/videollava-7b-lora-stable"
}

case "${MODE}" in
    train)
        do_train
        ;;
    eval)
        do_eval ${ARGS[@]+"${ARGS[@]}"}
        ;;
    status)
        do_status
        ;;
    help|-h|--help)
        do_help
        ;;
    *)
        do_help
        exit 1
        ;;
esac

