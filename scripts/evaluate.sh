#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python main.py --config configs/default.yaml --eval-only --ckpt checkpoints/best.pt "$@"
