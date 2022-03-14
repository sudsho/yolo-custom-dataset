#!/usr/bin/env bash
# small wrapper to launch tensorboard pointed at the yolov5 runs/ dir
set -euo pipefail
PORT="${1:-6006}"
exec tensorboard --logdir runs --port "$PORT" --host 0.0.0.0
