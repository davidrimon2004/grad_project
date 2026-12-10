#!/usr/bin/env bash
# IT Diagnostic & Auto-Recovery Script for Stabilized Stage 2 Training
#
# Can be placed anywhere (e.g. ~/, /tmp/, or scripts/) and run directly:
#   bash it_check_and_recover_stage2.sh
#   bash it_check_and_recover_stage2.sh --sync-now   # also upload latest ckpt + logs synchronously
#
# Safely handles all 3 workstation states:
#   (A) Training already running -> DO NOT REBOOT; restarts Google Drive watcher & syncs logs.
#   (B) Training completed       -> Restarts Drive watcher to finish final uploads.
#   (C) Training stopped:
#       - NVML driver mismatch   -> Tells IT to run `sudo reboot` and re-run this script afterward.
#       - GPUs healthy           -> Resumes training automatically from latest local checkpoint
#                                   and restarts the Google Drive watcher.

set -uo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/home/aitech/hdd/grad_project_david/grad_project_david}"
LOG_DIR="${LOG_DIR:-/home/aitech/hdd/finetune_logs}"
RUN_NAME="${RUN_NAME:-videollava-7b-lora-stable}"
OUTPUT_DIR="${PROJECT_ROOT}/checkpoints/${RUN_NAME}"
TRAIN_LOG="${LOG_DIR}/finetune_lora_stable.log"
GDRIVE_REMOTE="${GDRIVE_REMOTE:-gdrive:Video-LLaVA/checkpoints}"
CONDA_ENV="${CONDA_ENV:-videollava}"

SYNC_NOW=0
for arg in "$@"; do
    case "${arg}" in
        --sync-now|--sync-before-reboot)
            SYNC_NOW=1
            ;;
        -h|--help)
            echo "Usage: bash $0 [--sync-now]"
            exit 0
            ;;
    esac
done

export PATH="$HOME/.local/bin:$PATH"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

# Setup tee logging once destination directory is writable
REPORT_LOG="/tmp/it_recovery_report.log"
if mkdir -p "${LOG_DIR}" 2>/dev/null && [ -w "${LOG_DIR}" ]; then
    REPORT_LOG="${LOG_DIR}/it_recovery_report.log"
fi
exec > >(tee -a "${REPORT_LOG}") 2>&1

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

get_python_bin() {
    if [ -x "$HOME/miniconda3/envs/${CONDA_ENV}/bin/python" ]; then
        echo "$HOME/miniconda3/envs/${CONDA_ENV}/bin/python"
    elif [ -x "$HOME/anaconda3/envs/${CONDA_ENV}/bin/python" ]; then
        echo "$HOME/anaconda3/envs/${CONDA_ENV}/bin/python"
    else
        command -v python3
    fi
}

echo "========================================================================"
echo " Stage 2 Stabilized Workstation Diagnostic & Auto-Recovery"
echo "   Time: $(date -u '+%Y-%m-%d %H:%M:%S UTC') | Host: $(hostname)"
echo "   Log:  ${REPORT_LOG}"
echo "========================================================================"

# ------------------------------------------------------------------------
# Step 1: Verify HDD Mount & Repo Paths
# ------------------------------------------------------------------------
echo ""
echo "[Step 1] Checking HDD mount & repository paths..."
if [ ! -d "${PROJECT_ROOT}" ] || [ ! -f "${PROJECT_ROOT}/videollava/train/train_mem.py" ]; then
    echo "========================================================================"
    echo " [ACTION REQUIRED] HDD or repository not mounted at:"
    echo "   ${PROJECT_ROOT}"
    echo " Please mount /home/aitech/hdd and re-run this script."
    echo "========================================================================"
    exit 1
fi

cd "${PROJECT_ROOT}"
echo "  PROJECT_ROOT OK: ${PROJECT_ROOT}"
echo "  Uptime:          $(uptime)"
df -h /home/aitech/hdd 2>/dev/null || df -h "${PROJECT_ROOT}" || true

activate_conda
PYTHON_BIN="$(get_python_bin)"
echo "  Python:          ${PYTHON_BIN}"

# ------------------------------------------------------------------------
# Step 2: Audit Local Checkpoints & Last Logged Training Step
# ------------------------------------------------------------------------
echo ""
echo "[Step 2] Auditing local checkpoints under ${OUTPUT_DIR}..."
LATEST_COMPLETE_CKPT=""
LATEST_COMPLETE_STEP=0

if [ ! -d "${OUTPUT_DIR}" ]; then
    echo "  (No output directory yet: ${OUTPUT_DIR})"
else
    CKPT_LIST=()
    while IFS= read -r d; do
        [ -n "${d}" ] && CKPT_LIST+=("${d}")
    done < <(find "${OUTPUT_DIR}" -maxdepth 1 -type d -name "checkpoint-*" | sort -t- -k2,2n)

    if [ "${#CKPT_LIST[@]}" -eq 0 ]; then
        echo "  (No checkpoint-* directories found yet)"
    else
        for ckpt in "${CKPT_LIST[@]}"; do
            name="$(basename "${ckpt}")"
            step="${name#checkpoint-}"
            adapter_info="missing"
            if [ -f "${ckpt}/adapter_model.safetensors" ]; then
                adapter_info="$(du -sh "${ckpt}/adapter_model.safetensors" | cut -f1) (safetensors)"
            elif [ -f "${ckpt}/adapter_model.bin" ]; then
                adapter_info="$(du -sh "${ckpt}/adapter_model.bin" | cut -f1) (bin)"
            fi
            non_lora_info="missing"
            [ -f "${ckpt}/non_lora_trainables.bin" ] && non_lora_info="$(du -sh "${ckpt}/non_lora_trainables.bin" | cut -f1)"
            ts_info="missing"
            [ -f "${ckpt}/trainer_state.json" ] && ts_info="ok"
            ds_info="none"
            if compgen -G "${ckpt}/global_step*" >/dev/null 2>&1; then
                ds_info="present"
            fi
            echo "  - ${name}: adapter=${adapter_info}, non_lora=${non_lora_info}, trainer_state=${ts_info}, deepspeed=${ds_info}"

            if [ "${adapter_info}" != "missing" ] && [ "${non_lora_info}" != "missing" ] && [ "${ts_info}" = "ok" ]; then
                if [[ "${step}" =~ ^[0-9]+$ ]] && [ "${step}" -ge "${LATEST_COMPLETE_STEP}" ]; then
                    LATEST_COMPLETE_STEP="${step}"
                    LATEST_COMPLETE_CKPT="${ckpt}"
                fi
            fi
        done
    fi
fi

if [ -n "${LATEST_COMPLETE_CKPT}" ]; then
    echo "  Latest complete local checkpoint: ${LATEST_COMPLETE_CKPT}"
else
    echo "  Latest complete local checkpoint: (none yet)"
fi

echo ""
echo "  Last 8 lines of ${TRAIN_LOG}:"
if [ -f "${TRAIN_LOG}" ]; then
    tail -n 8 "${TRAIN_LOG}" | sed 's/^/    /'
else
    echo "    (train log not found at ${TRAIN_LOG})"
fi

# ------------------------------------------------------------------------
# Step 3: Check rclone / Google Drive Connectivity & Helpers
# ------------------------------------------------------------------------
echo ""
echo "[Step 3] Checking rclone / Google Drive connectivity..."
RCLONE_OK=0
RCLONE_BIN="$(command -v rclone || true)"
if [ -n "${RCLONE_BIN}" ]; then
    if command -v timeout >/dev/null 2>&1; then
        LSD_CMD=(timeout 20 "${RCLONE_BIN}" lsd "${GDRIVE_REMOTE}")
    else
        LSD_CMD=("${RCLONE_BIN}" lsd "${GDRIVE_REMOTE}")
    fi
    if "${LSD_CMD[@]}" >/dev/null 2>&1; then
        RCLONE_OK=1
        echo "  rclone OK: connected to ${GDRIVE_REMOTE}"
    else
        echo "  [WARN] rclone found (${RCLONE_BIN}), but listing ${GDRIVE_REMOTE} failed/timed out."
    fi
else
    echo "  [WARN] rclone not found in PATH=${PATH}."
fi

restart_gdrive_watcher() {
    if [ -f "${PROJECT_ROOT}/scripts/start_gdrive_watcher.sh" ]; then
        echo "  Restarting Google Drive checkpoint watcher..."
        bash "${PROJECT_ROOT}/scripts/start_gdrive_watcher.sh" stop || true
        bash "${PROJECT_ROOT}/scripts/start_gdrive_watcher.sh" start || true
        bash "${PROJECT_ROOT}/scripts/start_gdrive_watcher.sh" status || true
    else
        echo "  [WARN] Missing ${PROJECT_ROOT}/scripts/start_gdrive_watcher.sh"
    fi
}

upload_logs_snapshot_now() {
    if [ "${RCLONE_OK}" -ne 1 ] || [ -z "${RCLONE_BIN}" ]; then
        return 0
    fi
    local snap_dir="$HOME/.cache/it_log_snapshots"
    mkdir -p "${snap_dir}"
    for lp in "${TRAIN_LOG}" "${REPORT_LOG}"; do
        if [ -f "${lp}" ]; then
            local snap="${snap_dir}/$(basename "${lp}")"
            cp -f "${lp}" "${snap}" 2>/dev/null || continue
            "${RCLONE_BIN}" copy "${snap}" "${GDRIVE_REMOTE}/logs" --retries 2 >/dev/null 2>&1 \
                && echo "  Uploaded log snapshot $(basename "${lp}") -> ${GDRIVE_REMOTE}/logs" \
                || echo "  [WARN] Failed to upload $(basename "${lp}") to Drive"
        fi
    done
}

sync_latest_ckpt_and_logs_now() {
    upload_logs_snapshot_now
    if [ "${RCLONE_OK}" -eq 1 ] && [ -n "${LATEST_COMPLETE_CKPT}" ] && [ -f "${PROJECT_ROOT}/scripts/gdrive_checkpoint_watcher.py" ]; then
        local ckpt_name
        ckpt_name="$(basename "${LATEST_COMPLETE_CKPT}")"
        echo "  Syncing ${LATEST_COMPLETE_CKPT} -> ${GDRIVE_REMOTE}/${RUN_NAME}/${ckpt_name}..."
        "${PYTHON_BIN}" "${PROJECT_ROOT}/scripts/gdrive_checkpoint_watcher.py" \
            --once "${LATEST_COMPLETE_CKPT}" \
            --remote "${GDRIVE_REMOTE}/${RUN_NAME}/${ckpt_name}" || true
    fi
}

# ------------------------------------------------------------------------
# Step 4: Inspect Live Training & GPU State, and Recover Safely
# ------------------------------------------------------------------------
echo ""
echo "[Step 4] Checking live training & GPU status..."

if pgrep -f "videollava/train/train_mem\.py" >/dev/null 2>&1; then
    echo "  Active train_mem.py process(es):"
    pgrep -af "videollava/train/train_mem\.py" | sed 's/^/    /'
    echo ""
    echo "  Last 10 lines of ~/gdrive_upload_watcher.log:"
    if [ -f "$HOME/gdrive_upload_watcher.log" ]; then
        tail -n 10 "$HOME/gdrive_upload_watcher.log" | sed 's/^/    /'
    else
        echo "    (no ~/gdrive_upload_watcher.log yet)"
    fi
    echo ""
    restart_gdrive_watcher
    if [ "${SYNC_NOW}" -eq 1 ]; then
        sync_latest_ckpt_and_logs_now
    else
        upload_logs_snapshot_now
    fi
    echo ""
    echo "========================================================================"
    echo " [OK] TRAINING IS ALREADY RUNNING — DO NOT REBOOT."
    echo "      GDrive watcher restarted and will sync pending checkpoints/logs."
    echo "========================================================================"
    exit 0
fi

echo "  No active train_mem.py process found."

# Branch B: Already finished cleanly
if [ -f "${OUTPUT_DIR}/completed.flag" ] || [ -f "${OUTPUT_DIR}/non_lora_trainables.bin" ]; then
    restart_gdrive_watcher
    if [ "${SYNC_NOW}" -eq 1 ]; then
        sync_latest_ckpt_and_logs_now
    else
        upload_logs_snapshot_now
    fi
    echo ""
    echo "========================================================================"
    echo " [DONE] Stabilized Stage 2 training already completed!"
    echo "        Final weights in ${OUTPUT_DIR}; Drive watcher active."
    echo "========================================================================"
    exit 0
fi

# Branch C: Training not running -> verify NVIDIA GPUs
SMI_OUT=""
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "  [ERROR] nvidia-smi command not found!"
    SMI_RC=1
else
    SMI_OUT="$(nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader 2>&1)"
    SMI_RC=$?
fi

if [ "${SMI_RC}" -ne 0 ]; then
    echo "  [ERROR] nvidia-smi FAILED:"
    echo "${SMI_OUT}" | sed 's/^/    /'
    echo ""
    restart_gdrive_watcher
    if [ "${SYNC_NOW}" -eq 1 ]; then
        sync_latest_ckpt_and_logs_now
    else
        upload_logs_snapshot_now
    fi
    echo ""
    echo "========================================================================"
    echo " [ACTION REQUIRED FOR IT] NVIDIA Driver/Library Mismatch Detected"
    echo "   1. Training is NOT running, and GPUs cannot initialize (see nvidia-smi error above)."
    echo "      Usually this means Ubuntu auto-updated NVIDIA driver packages in the background"
    echo "      while an older kernel module remained loaded."
    echo "   2. Please reboot the workstation:"
    echo "        sudo reboot"
    echo "   3. After reboot, run this exact same script again to verify GPUs and auto-resume:"
    echo "        bash ${PROJECT_ROOT}/scripts/it_check_and_recover_stage2.sh"
    echo "   (Tip: re-run with '--sync-now' before rebooting if you want to block until"
    echo "    the latest checkpoint finishes uploading to Drive first.)"
    echo "========================================================================"
    exit 2
fi

echo "  GPUs healthy:"
echo "${SMI_OUT}" | sed 's/^/    /'

# Sub-branch C2: GPUs healthy & training not running -> resume cleanly!
echo ""
echo "[Step 5] Resuming stabilized Stage 2 training..."
if command -v systemctl >/dev/null 2>&1; then
    systemctl --user stop videollava-stage2-finetune.service 2>/dev/null || true
fi

if [ ! -f "${PROJECT_ROOT}/scripts/workstation_stage2_stable.sh" ] && [ -f "${PROJECT_ROOT}/scripts/workstation_stage2_run.sh" ]; then
    echo "  Missing workstation_stage2_stable.sh; syncing from GitHub..."
    bash "${PROJECT_ROOT}/scripts/workstation_stage2_run.sh" sync || true
fi

if [ ! -f "${PROJECT_ROOT}/scripts/workstation_stage2_stable.sh" ]; then
    echo "  [ERROR] Missing ${PROJECT_ROOT}/scripts/workstation_stage2_stable.sh; cannot launch."
    exit 1
fi

restart_gdrive_watcher

if [ -n "${LATEST_COMPLETE_CKPT}" ]; then
    echo "  train.py will auto-resume from latest complete checkpoint: ${LATEST_COMPLETE_CKPT}"
else
    echo "  No complete checkpoint in ${OUTPUT_DIR}; starting fresh from Stage 1 checkpoint-800."
fi

bash "${PROJECT_ROOT}/scripts/workstation_stage2_stable.sh" train --bg
echo "  Waiting 10s to verify DeepSpeed / train_mem.py startup..."
sleep 10

if pgrep -f "videollava/train/train_mem\.py|deepspeed\.launcher\.launch" >/dev/null 2>&1; then
    echo "  Active processes:"
    pgrep -af "videollava/train/train_mem\.py|deepspeed\.launcher\.launch" | sed 's/^/    /'
    echo ""
    echo "  Recent startup log (${LOG_DIR}/workstation_stage2_stable_train.log):"
    if [ -f "${LOG_DIR}/workstation_stage2_stable_train.log" ]; then
        tail -n 15 "${LOG_DIR}/workstation_stage2_stable_train.log" | sed 's/^/    /'
    fi
    upload_logs_snapshot_now
    echo ""
    echo "========================================================================"
    echo " [OK] Training resumed cleanly in background & Drive watcher is active!"
    echo "========================================================================"
    exit 0
else
    echo "  [WARN] train_mem.py / deepspeed not detected yet after 10s."
    echo "  Last 25 lines of ${LOG_DIR}/workstation_stage2_stable_train.log:"
    tail -n 25 "${LOG_DIR}/workstation_stage2_stable_train.log" 2>/dev/null | sed 's/^/    /' || true
    upload_logs_snapshot_now
    exit 1
fi
