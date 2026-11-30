#!/usr/bin/env bash
# Self-contained Stage 2 workstation runner (works with or without git installed).
#
# Usage:
#   bash scripts/workstation_stage2_run.sh all [--bg]
#       Sync code from GitHub -> start GDrive watcher -> cache Stage 2 [256, 1024]
#       embeddings & text -> train Stage 2 LoRA + Early-Fusion Gate v2 -> run paired
#       Full vs. --zero_gate ablation eval.
#       Optional env overrides: SKIP_SYNC=1 SKIP_CACHE=1 SKIP_EVAL=1
#   bash scripts/workstation_stage2_run.sh sync
#       Pull latest code from GitHub (uses git pull if available, else Python zipball).
#   bash scripts/workstation_stage2_run.sh cache
#       Start GDrive watcher and run precompute_hdd_cache.sh finetune_all.
#   bash scripts/workstation_stage2_run.sh train [--bg]
#       Verify paths, start GDrive watcher, and run scripts/v1_5/finetune_lora.sh.
#   bash scripts/workstation_stage2_run.sh eval [ckpt_dir] [run_tag]
#       Run paired Full vs. --zero_gate ablation eval (POPE + optional COCO caption).
#   bash scripts/workstation_stage2_run.sh status
#       Show active processes, GDrive watcher, GPUs, training log highlights & milestones.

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

GITHUB_REPO="${GITHUB_REPO:-davidrimon2004/grad_project}"
GITHUB_BRANCH="${GITHUB_BRANCH:-main}"
CACHE_OUT="${CACHE_OUT:-/home/aitech/hdd/videollava_embeddings}"
FINETUNE_DATA_BASE="${FINETUNE_DATA_BASE:-${PROJECT_ROOT}/llava_all_image_video}"
LOG_DIR="${LOG_DIR:-/home/aitech/hdd/finetune_logs}"
OUTPUT_DIR="${OUTPUT_DIR:-./checkpoints/videollava-7b-lora}"
PRETRAIN_ADAPTER="${PRETRAIN_ADAPTER:-./checkpoints/videollava-7b-pretrain/checkpoint-800/mm_projector.bin}"
CONDA_ENV="${CONDA_ENV:-videollava}"

export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-"1"}
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-"1"}

mkdir -p "${LOG_DIR}"

# Handle background mode (--bg) cleanly before running commands
MODE="${1:-help}"
shift || true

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
        all|train|cache|eval)
            BG_LOG="${LOG_DIR}/workstation_stage2_${MODE}.log"
            SELF_PATH="${PROJECT_ROOT}/scripts/workstation_stage2_run.sh"
            if [ ! -f "${SELF_PATH}" ]; then
                SELF_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
            fi
            nohup bash "${SELF_PATH}" "${MODE}" ${ARGS[@]+"${ARGS[@]}"} > "${BG_LOG}" 2>&1 &
            BG_PID=$!
            echo "Started '${MODE}' in background (PID ${BG_PID})"
            echo "  Log:    ${BG_LOG}"
            echo "  Watch:  tail -f ${BG_LOG}"
            echo "  Status: bash ${SELF_PATH} status"
            exit 0
            ;;
        *)
            echo "[WARN] --bg is only used with all|train|cache|eval; running '${MODE}' in foreground."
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

do_sync() {
    echo "============================================================"
    echo " Syncing code from ${GITHUB_REPO} (${GITHUB_BRANCH})"
    echo "============================================================"
    if command -v git >/dev/null 2>&1 && [ -d "${PROJECT_ROOT}/.git" ]; then
        echo "[Sync] git detected; running git pull origin ${GITHUB_BRANCH}..."
        git pull origin "${GITHUB_BRANCH}"
        return 0
    fi

    echo "[Sync] git not installed (or no .git dir); downloading archive via Python..."
    GITHUB_REPO="${GITHUB_REPO}" GITHUB_BRANCH="${GITHUB_BRANCH}" PROJECT_ROOT="${PROJECT_ROOT}" \
    python3 - <<'PYEOF'
import os
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

repo = os.environ["GITHUB_REPO"]
branch = os.environ["GITHUB_BRANCH"]
project_root = Path(os.environ["PROJECT_ROOT"]).resolve()
token = os.environ.get("GITHUB_TOKEN", "").strip()

if token:
    url = f"https://api.github.com/repos/{repo}/zipball/{branch}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "videollava-sync",
    }
else:
    url = f"https://github.com/{repo}/archive/refs/heads/{branch}.zip"
    headers = {"User-Agent": "videollava-sync"}

print(f"[Sync] Fetching {url} ...")
req = urllib.request.Request(url, headers=headers)
with tempfile.TemporaryDirectory() as tmp:
    tmp_dir = Path(tmp)
    zip_path = tmp_dir / "repo.zip"
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, open(zip_path, "wb") as out:
            shutil.copyfileobj(resp, out)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403, 404):
            print(
                f"[ERROR] GitHub returned HTTP {exc.code} for {url}.\n"
                "        If this repository is private, create a GitHub Personal Access Token (repo read) and run:\n"
                "          export GITHUB_TOKEN=ghp_your_token_here\n"
                "          bash scripts/workstation_stage2_run.sh sync",
                file=sys.stderr,
            )
            sys.exit(1)
        raise

    extract_dir = tmp_dir / "extracted"
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    roots = [p for p in extract_dir.iterdir() if p.is_dir()]
    if not roots:
        raise RuntimeError("Extracted zip archive had no root folder.")
    src_root = roots[0]

    copied = 0
    for dir_name in ("videollava", "scripts"):
        src_sub = src_root / dir_name
        if not src_sub.is_dir():
            continue
        for src_file in src_sub.rglob("*"):
            if src_file.is_file():
                rel = src_file.relative_to(src_root)
                dst_file = project_root / rel
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dst_file)
                copied += 1

    root_exts = {".py", ".sh", ".md", ".txt", ".toml"}
    root_names = {".gitattributes", ".gitignore"}
    for src_file in src_root.iterdir():
        if src_file.is_file() and (src_file.suffix in root_exts or src_file.name in root_names):
            shutil.copy2(src_file, project_root / src_file.name)
            copied += 1

    scripts_dir = project_root / "scripts"
    if scripts_dir.is_dir():
        for sh_file in scripts_dir.rglob("*.sh"):
            sh_file.chmod(sh_file.stat().st_mode | 0o755)

    print(f"[Sync] Updated {copied} repository files in {project_root} (preserved local data/checkpoints/logs).")
PYEOF
}

ensure_gdrive_watcher() {
    if [ -f "${PROJECT_ROOT}/scripts/start_gdrive_watcher.sh" ]; then
        bash "${PROJECT_ROOT}/scripts/start_gdrive_watcher.sh" start || true
        bash "${PROJECT_ROOT}/scripts/start_gdrive_watcher.sh" status || true
    fi
}

do_cache() {
    activate_conda
    ensure_gdrive_watcher
    export CACHE_OUT
    export FINETUNE_DATA_BASE
    echo "============================================================"
    echo " Caching Stage 2 pre-projector [256, 1024] images + text"
    echo "   CACHE_OUT:          ${CACHE_OUT}"
    echo "   FINETUNE_DATA_BASE: ${FINETUNE_DATA_BASE}"
    echo "============================================================"
    bash "${PROJECT_ROOT}/scripts/precompute_hdd_cache.sh" finetune_all \
        2>&1 | tee -a "${LOG_DIR}/finetune_cache.log"
    if [ -f "${CACHE_OUT}/finetune_image_index.json" ] && [ -f "${CACHE_OUT}/finetune_text_index.json" ]; then
        date > "${CACHE_OUT}/.finetune_cache_complete"
    fi
    ls -lh "${CACHE_OUT}"/finetune_* "${CACHE_OUT}/subsets"/llava_image_tune_* 2>/dev/null || true
}

do_train() {
    activate_conda
    ensure_gdrive_watcher

    if [ ! -f "${PRETRAIN_ADAPTER}" ]; then
        echo "[ERROR] PRETRAIN_ADAPTER not found: ${PRETRAIN_ADAPTER}" >&2
        exit 1
    fi
    if [ ! -f "${FINETUNE_DATA_BASE}/ft_json/llava_image_tune_.json" ]; then
        echo "[ERROR] Missing ${FINETUNE_DATA_BASE}/ft_json/llava_image_tune_.json" >&2
        exit 1
    fi
    if [ ! -f "${FINETUNE_DATA_BASE}/ft_json/nlp_tune.json" ]; then
        echo "[ERROR] Missing ${FINETUNE_DATA_BASE}/ft_json/nlp_tune.json" >&2
        exit 1
    fi

    export PRETRAIN_ADAPTER
    export EMBED_CACHE_DIR="${EMBED_CACHE_DIR:-${CACHE_OUT}}"
    export OUTPUT_DIR
    export FREEZE_MM_PROJECTOR="${FREEZE_MM_PROJECTOR:-False}"
    export REQUIRE_EARLY_FUSION_WEIGHTS="${REQUIRE_EARLY_FUSION_WEIGHTS:-True}"
    export LEARNING_RATE="${LEARNING_RATE:-2e-4}"
    export MM_PROJECTOR_LR="${MM_PROJECTOR_LR:-2e-5}"
    export SAVE_STEPS="${SAVE_STEPS:-50}"
    export SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-3}"
    export ARCHIVE_MILESTONE_EVERY="${ARCHIVE_MILESTONE_EVERY:-250}"
    export GDRIVE_AUTO_UPLOAD="${GDRIVE_AUTO_UPLOAD:-1}"
    export STATUS_FILE="${STATUS_FILE:-${LOG_DIR}/finetune_lora_status.txt}"

    bash "${PROJECT_ROOT}/scripts/v1_5/finetune_lora.sh" \
        2>&1 | tee -a "${LOG_DIR}/finetune_lora.log"
    if [ -f "${OUTPUT_DIR}/non_lora_trainables.bin" ]; then
        date > "${OUTPUT_DIR}/completed.flag"
    fi
}

do_eval() {
    activate_conda
    local ckpt_dir="${1:-${OUTPUT_DIR}}"
    local run_tag="${2:-stage2_final}"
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
    echo "=== Active Training / Cache Processes ==="
    ps aux | grep -E "train_mem\.py|precompute_embeddings\.py|eval_stage2_ablation\.sh|gdrive_checkpoint_watcher\.py" | grep -v grep || echo "  (none running)"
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
    echo "=== Recent Stage 2 Training Highlights (${LOG_DIR}/finetune_lora.log) ==="
    if [ -f "${LOG_DIR}/finetune_lora.log" ]; then
        grep -E "Loaded early_fusion|Image cache active|\[STEP |\[Milestone\]|\[Optimizer\]|DIVERGE_GUARD" "${LOG_DIR}/finetune_lora.log" | tail -n 20 || true
    else
        echo "  (no finetune_lora.log yet)"
    fi
    echo ""
    if [ -f "${LOG_DIR}/finetune_lora_status.txt" ]; then
        echo "=== Status File (${LOG_DIR}/finetune_lora_status.txt) ==="
        tail -n 10 "${LOG_DIR}/finetune_lora_status.txt" || true
        echo ""
    fi
    echo "=== Stage 2 Auto-Resume Service (systemd --user) ==="
    if command -v systemctl >/dev/null 2>&1; then
        systemctl --user is-enabled videollava-stage2-finetune.service 2>/dev/null || echo "  (not enabled)"
        systemctl --user is-active videollava-stage2-finetune.service 2>/dev/null || echo "  (not active)"
    fi
    echo ""
    echo "=== Archived Weight-Only Milestones (${OUTPUT_DIR}/milestones) ==="
    ls -lh "${OUTPUT_DIR}/milestones" 2>/dev/null || echo "  (none yet)"
}

case "${MODE}" in
    sync)
        do_sync
        ;;
    cache)
        do_cache
        ;;
    train)
        do_train
        ;;
    eval)
        do_eval ${ARGS[@]+"${ARGS[@]}"}
        ;;
    autostart)
        bash "${PROJECT_ROOT}/scripts/install_stage2_autostart.sh"
        ;;
    all)
        [ "${SKIP_SYNC:-0}" = "1" ] || do_sync
        [ "${SKIP_CACHE:-0}" = "1" ] || do_cache
        do_train
        [ "${SKIP_EVAL:-0}" = "1" ] || do_eval "${OUTPUT_DIR}" "stage2_final"
        ;;
    status)
        do_status
        ;;
    *)
        echo "Usage: $0 {all [--bg]|sync|cache|train [--bg]|eval [ckpt_dir] [run_tag]|autostart|status}"
        exit 1
        ;;
esac
