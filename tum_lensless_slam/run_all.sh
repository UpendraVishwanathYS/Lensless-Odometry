#!/usr/bin/env bash
# Full pipeline. Edit these.
set -euo pipefail
cd "$(dirname "$0")"
SEQS="fr1_xyz fr1_desk"
DEVICE="cuda:0"
FRONTENDS="orb sift superpoint"

python make_tum_dataset.py --sequences $SEQS --device $DEVICE                         # 1. datasets
python visual_slam.py      --sequences $SEQS --device $DEVICE --frontends $FRONTENDS  # 2. VO on originals
python lensless_slam.py    --sequences $SEQS --device $DEVICE --frontends $FRONTENDS  # 3. VO on reconstructions
