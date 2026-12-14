#!/usr/bin/env bash
# One-command low-cost L40S 48GB Pilot (~$1.3, 30 validation episodes x 6 core arms).
# Keeps instances/test.json 100% sealed for a follow-up main run ONLY if pilot shows clear signal.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE=pilot exec bash "$SCRIPT_DIR/runpod_setup.sh"
