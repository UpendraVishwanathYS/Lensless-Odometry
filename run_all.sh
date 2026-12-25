#!/usr/bin/env bash
# The whole project, start to finish:
#   FlatNet dataset + training -> lensless TUM datasets -> SuperPoint fine-tuning -> odometry -> tables, GIFs, slides
# Every step resumes or skips finished work, so the script can be re-run after an interruption.
#   bash run_all.sh                 # all steps
#   GPU=1 bash run_all.sh           # another GPU
set -euo pipefail

GPU="${GPU:-0}"
SEQUENCES="${SEQUENCES:-fr1_xyz fr1_desk}"
DATASET="mirflickr_10k"        # FlatNet training set (10,000 train / 100 val MIRFLICKR images)
SP_NAME="sp_ft"                # SuperPoint fine-tuning run

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DEVICE="cuda:$GPU" SEQUENCES

echo "=== 1. FlatNet: simulated PhlatCam dataset + training (official repo, default config) ==="
cd "$ROOT/flatnet_experiments"
python make_dataset.py --name "$DATASET"
python train.py --dataset "$DATASET" --gpu "$GPU"
python test.py --dataset "$DATASET" --val 0 --device "$DEVICE"

echo "=== 2. Lensless TUM datasets: original / lensless / reconstructed (whole frames, no crop) ==="
cd "$ROOT/tum_lensless_slam"
python make_tum_dataset.py --sequences $SEQUENCES --flatnet_dataset "$DATASET" --device "$DEVICE"

echo "=== 3. SuperPoint fine-tuning (teacher: original, student: FlatNet reconstruction) ==="
cd "$ROOT/superpoint_finetune"
python make_pairs.py --name mirflickr_unseen --flatnet_dataset "$DATASET" --n_train 5000 --n_val 200 --device "$DEVICE"
python train.py --data data/mirflickr_unseen --name "$SP_NAME" --device "$DEVICE" --resume

echo "=== 4. Odometry (ORB, SIFT, SuperPoint, SuperPoint-FT; conventional, FlatNet, Wiener, ADMM) + results ==="
cd "$ROOT/tum_lensless_slam"
SP_RUN="$ROOT/superpoint_finetune/runs/$SP_NAME" bash run_results.sh

echo "Done. Tables: presentation/tables/ | GIFs: presentation/figures/ | slides: presentation/main.pdf"
