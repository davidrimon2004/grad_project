#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/aitech/hdd/grad_project_david/grad_project_david}"
LOG_DIR="${LOG_DIR:-/home/aitech/hdd/finetune_logs}"

echo "=== 1. Checking user & project directory ==="
CUR_USER="$(whoami)"
echo "User: ${CUR_USER} | Host: $(hostname) | Time: $(date)"
if [ "${CUR_USER}" != "aitech" ]; then
    echo "[WARN] Expected user 'aitech' (running as '${CUR_USER}'). Continuing if paths are accessible..."
fi

if [ ! -d "${PROJECT_DIR}" ]; then
    echo "[ERROR] Project directory not found: ${PROJECT_DIR}" >&2
    exit 1
fi
cd "${PROJECT_DIR}"

echo ""
echo "=== 2. Pulling latest code fixes from GitHub (keeps local data & checkpoints untouched) ==="
git fetch origin main
git reset --hard origin/main
chmod +x scripts/*.sh scripts/v1_5/*.sh scripts/v1_5/eval/*.sh
git log -n 2 --oneline

echo ""
echo "=== 3. Checking Stage 2 cache files ==="
ls -lh /home/aitech/hdd/videollava_embeddings/finetune_* 2>/dev/null | head -n 10 || true

echo ""
echo "=== 4. Stopping any leftover crashed training processes ==="
pkill -f "videollava/train/train_mem.py" 2>/dev/null || true
sleep 2

echo ""
echo "=== 5. Restarting Google Drive sync & Stage 2 training ==="
if command -v systemctl >/dev/null 2>&1 && systemctl --user is-enabled videollava-stage2-finetune.service >/dev/null 2>&1; then
    echo "Detected systemd auto-resume service — restarting..."
    systemctl --user daemon-reload || true
    systemctl --user restart videollava-gdrive-watcher.service 2>/dev/null || bash scripts/start_gdrive_watcher.sh start || true
    systemctl --user restart videollava-stage2-finetune.service
    MODE_USED="systemd"
else
    echo "No systemd service enabled — starting Stage 2 runner in background..."
    bash scripts/start_gdrive_watcher.sh stop 2>/dev/null || true
    bash scripts/start_gdrive_watcher.sh start || true
    SKIP_SYNC=1 SKIP_CACHE=1 bash scripts/workstation_stage2_run.sh all --bg
    MODE_USED="nohup"
fi

echo ""
echo "=== 6. Waiting 15s for training to initialize... ==="
sleep 15

echo ""
echo "=== 7. Status Snapshot (please send this output back) ==="
echo "Launch mode: ${MODE_USED}"
if [ "${MODE_USED}" = "systemd" ]; then
    systemctl --user is-active videollava-stage2-finetune.service || true
fi
ps aux | grep -E "train_mem\.py|workstation_stage2_run\.sh|auto_resume_stage2\.sh|gdrive_checkpoint_watcher\.py" | grep -v grep || true
echo ""
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader || true
echo ""
echo "--- Last 25 lines of Stage 2 log ---"
tail -n 25 "${LOG_DIR}/finetune_lora.log" 2>/dev/null || tail -n 25 "${LOG_DIR}/workstation_stage2_all.log" 2>/dev/null || echo "(log not created yet)"
echo ""
echo "=== Done! Training is running in the background; you can close the terminal now. ==="
