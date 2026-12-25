#!/usr/bin/env bash
# Fine-tune SuperPoint on lensless reconstructions, then compare it with the pretrained one in the odometry.
#
# Run from anywhere:   bash /path/to/run_superpoint_ft.sh
# The SuperPoint scripts (make_pairs.py, train.py, sp_utils.py) must be in the same folder as this file;
# that folder can be anywhere and have any name. Everything else is found through PROJECT.
set -euo pipefail

# ---- edit these ---------------------------------------------------------------------------------
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # repo root: holds flatnet_experiments/ + tum_lensless_slam/
DEVICE="cuda:0"
NAME="sp_ft"
SEQUENCES="fr1_xyz fr1_desk"
# -------------------------------------------------------------------------------------------------

SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # folder of this script = SuperPoint code
FLATNET="$PROJECT/flatnet_experiments"
TUM="$PROJECT/tum_lensless_slam"
DATA="$SP/data/mirflickr_unseen"
WEIGHTS="$SP/runs/$NAME/superpoint_best.pth"

for f in "$SP/make_pairs.py" "$SP/train.py" "$SP/sp_utils.py" "$FLATNET/common.py" "$TUM/lensless_slam.py"; do
    [ -f "$f" ] || { echo "Missing $f  (check PROJECT, and keep this script next to make_pairs.py)" >&2; exit 1; }
done
grep -q "superpoint_ft" "$TUM/vo.py" || {
    echo "$TUM/vo.py has no superpoint_ft front-end: unzip the latest tum_lensless_slam.zip first." >&2; exit 1; }

if [ -z "${VIRTUAL_ENV:-}" ] && [ -f "$PROJECT/.venv/bin/activate" ]; then
    source "$PROJECT/.venv/bin/activate"
fi

echo "=== 1/3  Pairs (original, FlatNet reconstruction) ==="
python "$SP/make_pairs.py" --name mirflickr_unseen --out "$SP/data" \
    --flatnet_dir "$FLATNET" --tum_root "$TUM/tum_data" --device "$DEVICE"

echo "=== 2/3  Fine-tune SuperPoint ==="
python "$SP/train.py" --data "$DATA" --name "$NAME" --out "$SP/runs" --device "$DEVICE"

echo "=== 3/3  Odometry: pretrained vs fine-tuned SuperPoint ==="
python "$TUM/lensless_slam.py" --sequences $SEQUENCES --device "$DEVICE" \
    --data_root "$TUM/tum_data" --results "$TUM/results" \
    --frontends superpoint superpoint_ft --sp_weights "$WEIGHTS"

echo "Done. Comparison table: $TUM/results/comparison.csv"
