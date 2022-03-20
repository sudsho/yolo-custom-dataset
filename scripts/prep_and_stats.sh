#!/usr/bin/env bash
# end-to-end: download raw, split, print stats.
set -euo pipefail

if [ ! -d data/raw ]; then
    python src/download_roboflow.py
fi

python src/data_prep.py --src data/raw --dst data --val-frac 0.15 --test-frac 0.10

echo
echo "=== train ==="
python src/dataset_stats.py --labels data/labels/train --names configs/data.yaml
echo
echo "=== val ==="
python src/dataset_stats.py --labels data/labels/val --names configs/data.yaml
echo
echo "=== test ==="
python src/dataset_stats.py --labels data/labels/test --names configs/data.yaml
