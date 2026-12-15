#!/usr/bin/env bash
# ==============================================================================
# Unattended Auto-Resume Daemon for Video-LLaVA Stage 2 LoRA + Early-Fusion
# Managed by systemd --user (videollava-stage2-finetune.service) with
# Linger=yes and Restart=on-failure so Stage 2 survives power cuts, crashes,
# and workstation reboots without losing progress:
#   - If a manual Stage 2 run is already active, monitors it and takes over
#     automatically if it exits before completion.
#   - Phase 1: Resumes Stage 2 HDD embedding/text cache if not yet complete.
#   - Phase 2: Resumes Stage 2 LoRA training from the latest complete
#              checkpoint-<step> (saved every 50 steps, synced to Google Drive).
#   - Phase 3: Runs paired Full vs. --zero_gate ablation eval (if RUN_EVAL=1).
# ==============================================================================

set -u
export PATH="$HOME/.local/bin:$PATH"
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BOOT_LOG="$HOME/stage2_boot_resume.log"
HDD_LOG_DIR="/home/aitech/hdd/finetune_logs"
CACHE_OUT="${CACHE_OUT:-/home/aitech/hdd/videollava_embeddings}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/checkpoints/videollava-7b-lora-stable}"
PRETRAIN_ADAPTER="${PRETRAIN_ADAPTER:-${PROJECT_ROOT}/checkpoints/videollava-7b-pretrain/checkpoint-800/mm_projector.bin}"
RUN_EVAL="${RUN_EVAL:-1}"

log() {
    local msg="[$(date '+%Y-%m-%d %H:%M:%S')] [Stage2AutoResume] $*"
    echo "$msg" | tee -a "$BOOT_LOG"
    if [ -d "$HDD_LOG_DIR" ]; then
        echo "$msg" >> "${HDD_LOG_DIR}/stage2_boot_resume.log" 2>/dev/null || true
    fi
}

is_stage2_train_done() {
    [ -f "${OUTPUT_DIR}/completed.flag" ] && return 0
    if [ -f "${OUTPUT_DIR}/non_lora_trainables.bin" ] && [ -f "${OUTPUT_DIR}/adapter_config.json" ]; then
        return 0
    fi
    return 1
}

is_stage2_all_done() {
    if ! is_stage2_train_done; then
        return 1
    fi
    if [ "${RUN_EVAL}" != "1" ] || [ -f "${OUTPUT_DIR}/eval_completed.flag" ]; then
        return 0
    fi
    return 1
}

find_existing_stage2_pids() {
    # Match active Stage 2 runner, Stage 2 cache precomputation, or LoRA training (excluding self)
    local self_pid="$$"
    ps -eo pid=,args= | awk -v self="$self_pid" '
        $1 == self { next }
        /workstation_stage2_(run|stable)\.sh/ && !/status|autostart/ { print $1; next }
        /finetune_lora\.sh/ { print $1; next }
        /precompute_hdd_cache\.sh[[:space:]]+finetune/ { print $1; next }
        /precompute_embeddings\.py.*--split[[:space:]]+finetune/ { print $1; next }
        /train_mem\.py.*--lora_enable/ { print $1; next }
        /eval_stage2_ablation\.sh/ { print $1; next }
    '
}

check_finetune_cache_ready() {
    [ -f "${CACHE_OUT}/.finetune_cache_complete" ] && return 0
    if [ ! -f "${CACHE_OUT}/finetune_image_index.json" ] || [ ! -f "${CACHE_OUT}/finetune_text_index.json" ]; then
        return 1
    fi
    local py_bin="python3"
    [ -x "$HOME/miniconda3/envs/videollava/bin/python" ] && py_bin="$HOME/miniconda3/envs/videollava/bin/python"
    "$py_bin" - "${CACHE_OUT}" <<'PYEOF'
import json, pathlib, sys
c = pathlib.Path(sys.argv[1])
img_idx = json.loads((c / "finetune_image_index.json").read_text())
txt_idx = json.loads((c / "finetune_text_index.json").read_text())
has_shards = (c / "finetune_images.h5").exists() or any(c.glob("finetune_images_shard_*.h5"))
has_txt = (c / "finetune_text.h5").exists()
print(f"[VerifyStage2Cache] images={len(img_idx):,} (h5={has_shards}) text_keys={len(txt_idx):,} (h5={has_txt})", flush=True)
if not has_shards or not has_txt or len(img_idx) < 300000 or len(txt_idx) < 600000:
    sys.exit(1)
PYEOF
    if [ $? -eq 0 ]; then
        date > "${CACHE_OUT}/.finetune_cache_complete"
        return 0
    fi
    return 1
}

log "=== Video-LLaVA Stage 2 auto-resume daemon starting ==="

# 1. Wait for NVIDIA GPUs (up to 90s on cold boot)
log "Waiting for NVIDIA GPUs..."
for _ in $(seq 1 45); do
    if nvidia-smi > /dev/null 2>&1; then
        log "NVIDIA GPUs ready."
        break
    fi
    sleep 2
done
if ! nvidia-smi > /dev/null 2>&1; then
    log "ERROR: NVIDIA GPUs not ready after 90s. Exiting for systemd retry."
    exit 1
fi

# 2. Wait for HDD mount & required paths (up to 90s on cold boot)
log "Waiting for HDD paths under ${PROJECT_ROOT}..."
for _ in $(seq 1 45); do
    if [ -d "${PROJECT_ROOT}" ] && [ -d "/home/aitech/hdd/videollava_models" ] && [ -d "/home/aitech/hdd/videollava_data" ]; then
        log "HDD storage paths verified."
        break
    fi
    sleep 2
done
if [ ! -d "${PROJECT_ROOT}" ] || [ ! -d "/home/aitech/hdd/videollava_models" ]; then
    log "ERROR: HDD storage not mounted after 90s. Exiting for systemd retry."
    exit 1
fi

mkdir -p "${HDD_LOG_DIR}"
cd "${PROJECT_ROOT}" || exit 1

# 3. Ensure Google Drive checkpoint watcher is active
if command -v systemctl >/dev/null 2>&1 && systemctl --user list-unit-files videollava-gdrive-watcher.service >/dev/null 2>&1; then
    systemctl --user start videollava-gdrive-watcher.service >/dev/null 2>&1 || true
elif [ -f "${PROJECT_ROOT}/scripts/start_gdrive_watcher.sh" ]; then
    bash "${PROJECT_ROOT}/scripts/start_gdrive_watcher.sh" start >/dev/null 2>&1 || true
fi

# 4. Exit cleanly if Stage 2 is already completely finished
if is_stage2_all_done; then
    log "Stage 2 fine-tuning (and eval) already completed. Nothing to resume."
    exit 0
fi

# 5. If another Stage 2 job is already running (e.g. started manually), supervise it
#    without spawning a duplicate — and automatically take over if it crashes!
EXISTING_PIDS="$(find_existing_stage2_pids | tr '\n' ' ' | xargs || true)"
if [ -n "${EXISTING_PIDS}" ]; then
    log "Detected active Stage 2 process(es): ${EXISTING_PIDS}. Supervising without interruption..."
    while true; do
        sleep 30
        STILL_UP="$(find_existing_stage2_pids | tr '\n' ' ' | xargs || true)"
        if [ -z "${STILL_UP}" ]; then
            log "Supervised Stage 2 process(es) exited. Checking completion state..."
            break
        fi
    done
    if is_stage2_all_done; then
        log "Supervised Stage 2 run completed cleanly! Exiting."
        exit 0
    fi
    log "Supervised Stage 2 run ended before completion — taking over automatic recovery!"
    sleep 5
fi

# 6. Phase 1: Build or resume Stage 2 HDD embedding + text cache
if ! check_finetune_cache_ready; then
    log "Phase 1: Building/resuming Stage 2 HDD embedding cache -> ${CACHE_OUT}"
    bash "${PROJECT_ROOT}/scripts/precompute_hdd_cache.sh" finetune_all \
        2>&1 | tee -a "${HDD_LOG_DIR}/finetune_cache.log"
    RC_CACHE=${PIPESTATUS[0]}
    if [ "${RC_CACHE}" -ne 0 ]; then
        log "ERROR: Stage 2 cache precomputation failed (rc=${RC_CACHE}). Exiting for systemd retry."
        exit "${RC_CACHE}"
    fi
    if ! check_finetune_cache_ready; then
        log "ERROR: Stage 2 cache verification failed after precompute. Exiting for systemd retry."
        exit 1
    fi
    log "Phase 1 COMPLETE: Stage 2 HDD cache verified at ${CACHE_OUT}."
else
    log "Phase 1 already complete (${CACHE_OUT}/.finetune_cache_complete). Skipping cache step."
fi

# 7. Phase 2: Train / resume Stage 2 LoRA + Early-Fusion from latest complete checkpoint
if ! is_stage2_train_done; then
    if [ ! -f "${PRETRAIN_ADAPTER}" ]; then
        log "ERROR: PRETRAIN_ADAPTER missing: ${PRETRAIN_ADAPTER}. Exiting for retry."
        exit 1
    fi
    LATEST_CKPT="$(find "${OUTPUT_DIR}" -maxdepth 1 -type d -name "checkpoint-*" 2>/dev/null | sort -V | tail -n 1 || true)"
    if [ -n "${LATEST_CKPT}" ]; then
        log "Phase 2: Resuming Stage 2 LoRA training from ${LATEST_CKPT} (EMBED_CACHE_DIR=${CACHE_OUT})"
    else
        log "Phase 2: Starting Stage 2 LoRA training from step 0 (EMBED_CACHE_DIR=${CACHE_OUT})"
    fi

    export PRETRAIN_ADAPTER
    export CACHE_OUT
    export EMBED_CACHE_DIR="${CACHE_OUT}"
    export OUTPUT_DIR
    export LOG_DIR="${HDD_LOG_DIR}"

    bash "${PROJECT_ROOT}/scripts/workstation_stage2_stable.sh" train
    RC_TRAIN=$?
    if [ "${RC_TRAIN}" -ne 0 ]; then
        log "ERROR: Stage 2 LoRA training exited with code ${RC_TRAIN}. Exiting for systemd retry."
        exit "${RC_TRAIN}"
    fi
    if [ -f "${OUTPUT_DIR}/non_lora_trainables.bin" ]; then
        date > "${OUTPUT_DIR}/completed.flag"
    fi
    log "Phase 2 COMPLETE: Stage 2 LoRA training finished cleanly."
else
    log "Phase 2 already complete (${OUTPUT_DIR}/completed.flag or final weights exist)."
fi

# 8. Phase 3: Paired ablation eval (Full vs --zero_gate)
if [ "${RUN_EVAL}" = "1" ] && [ ! -f "${OUTPUT_DIR}/eval_completed.flag" ]; then
    log "Phase 3: Running Stage 2 paired ablation eval on ${OUTPUT_DIR}..."
    bash "${PROJECT_ROOT}/scripts/workstation_stage2_stable.sh" eval "${OUTPUT_DIR}" "stage2_stable_final"
    RC_EVAL=$?
    if [ "${RC_EVAL}" -ne 0 ]; then
        log "ERROR: Stage 2 eval exited with code ${RC_EVAL}. Exiting for systemd retry."
        exit "${RC_EVAL}"
    fi
    date > "${OUTPUT_DIR}/eval_completed.flag"
    log "Phase 3 COMPLETE: Stage 2 eval finished cleanly."
fi

log "=== All Stage 2 phases completed cleanly! ==="
exit 0
