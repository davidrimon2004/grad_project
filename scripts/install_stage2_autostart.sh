#!/usr/bin/env bash
# Install and enable the persistent systemd --user auto-resume service for
# Video-LLaVA Stage 2 LoRA + Early-Fusion fine-tuning.
#
# Usage:
#   bash scripts/install_stage2_autostart.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
AUTO_SCRIPT="${SCRIPT_DIR}/auto_resume_stage2.sh"
SYSTEMD_USER_DIR="$HOME/.config/systemd/user"
SERVICE_NAME="videollava-stage2-finetune.service"
SERVICE_PATH="${SYSTEMD_USER_DIR}/${SERVICE_NAME}"

chmod +x "${AUTO_SCRIPT}" "${SCRIPT_DIR}/workstation_stage2_stable.sh" "${SCRIPT_DIR}/workstation_stage2_run.sh" "${SCRIPT_DIR}/v1_5/finetune_lora.sh"

mkdir -p "${SYSTEMD_USER_DIR}"
cat > "${SERVICE_PATH}" <<EOF
[Unit]
Description=Video-LLaVA Stage 2 LoRA Fine-Tuning Auto-Resume on Boot/Crash
After=default.target network-online.target

[Service]
Type=simple
WorkingDirectory=${PROJECT_ROOT}
Environment=PATH=%h/.local/bin:/usr/local/bin:/usr/bin:/bin
ExecStart=/bin/bash ${AUTO_SCRIPT}
Restart=on-failure
RestartSec=60
TimeoutSec=infinity
StandardOutput=append:%h/stage2_boot_resume.log
StandardError=append:%h/stage2_boot_resume.log

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now "${SERVICE_NAME}"

echo "============================================================"
echo " Installed & started: ${SERVICE_NAME}"
echo "============================================================"
systemctl --user status "${SERVICE_NAME}" --no-pager | head -n 20 || true
echo ""
echo "User linger status (must be yes for boot auto-start without login):"
loginctl show-user "$USER" -p Linger 2>/dev/null || true
echo ""
echo "Useful commands:"
echo "  systemctl --user status ${SERVICE_NAME}"
echo "  systemctl --user stop ${SERVICE_NAME}"
echo "  systemctl --user restart ${SERVICE_NAME}"
echo "  tail -f ~/stage2_boot_resume.log"
