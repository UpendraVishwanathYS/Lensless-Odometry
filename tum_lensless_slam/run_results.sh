#!/usr/bin/env bash
# Results for the final video: odometry runs -> tables + GIFs + figures -> compiled slides.
# Put in tum_lensless_slam/, put main.tex + gif_to_slides.py in ../presentation/, then:  bash run_results.sh
set -euo pipefail

# ---- edit these ---------------------------------------------------------------------------------
DEVICE="${DEVICE:-cuda:0}"
SEQUENCES="${SEQUENCES:-fr1_xyz fr1_desk}"
SP_RUN="${SP_RUN:-}"   # fine-tuning run folder; empty = ../superpoint_finetune/runs/sp_ft, or found automatically
RUN_ODOMETRY=1        # 0 = reuse the odometry results already in results/
CLASSICAL=1           # 1 = also reconstruct with Wiener + ADMM-TV and run the odometry on them
# -------------------------------------------------------------------------------------------------

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRES="$HERE/../presentation"
cd "$HERE"
SP_RUN="${SP_RUN:-$HERE/../superpoint_finetune/runs/sp_ft}"
if [ ! -f "$SP_RUN/superpoint_best.pth" ]; then            # look for any fine-tuning run in the project
    FOUND="$(find "$HERE/.." -maxdepth 5 -name superpoint_best.pth -path "*runs*" -printf "%T@ %p\n" 2>/dev/null \
             | sort -nr | head -1 | cut -d" " -f2-)"
    [ -n "$FOUND" ] || { echo "No superpoint_best.pth found under $HERE/..: set SP_RUN" >&2; exit 1; }
    SP_RUN="$(dirname "$FOUND")"
fi
SP_RUN="$(cd "$SP_RUN" && pwd)"
echo "SuperPoint-FT weights: $SP_RUN/superpoint_best.pth"

VARIANTS="reconstructed"
if [ "$CLASSICAL" = 1 ]; then
    echo "=== Classical reconstructions (Wiener, ADMM-TV) ==="
    python reconstruct_classical.py --sequences $SEQUENCES --methods wiener admm --device "$DEVICE"
    VARIANTS="reconstructed wiener admm"
fi

if [ "$RUN_ODOMETRY" = 1 ]; then
    echo "=== Odometry: conventional frames ==="
    python visual_slam.py --sequences $SEQUENCES --device "$DEVICE" \
        --frontends orb sift superpoint superpoint_ft --sp_weights "$SP_RUN/superpoint_best.pth"
    echo "=== Odometry: lensless reconstructions ==="
    python lensless_slam.py --sequences $SEQUENCES --device "$DEVICE" --variants $VARIANTS \
        --frontends orb sift superpoint superpoint_ft --sp_weights "$SP_RUN/superpoint_best.pth"
fi

echo "=== Tables, GIFs, figures ==="
python make_results.py --sequences $SEQUENCES --out "$PRES" --sp_history "$SP_RUN/history.csv"

if [ -f "$PRES/gif_to_slides.py" ]; then
    echo "=== GIFs -> slide animations ==="
    python "$PRES/gif_to_slides.py" "$PRES/figures" --step 2
fi
if command -v pdflatex > /dev/null && [ -f "$PRES/main.tex" ]; then
    echo "=== Slides ==="
    (cd "$PRES" && pdflatex -interaction=nonstopmode main.tex > /dev/null && \
                   pdflatex -interaction=nonstopmode main.tex > /dev/null && echo "Slides: $PRES/main.pdf") \
        || echo "pdflatex failed: see $PRES/main.log (or compile main.tex on Overleaf with figures/ and tables/)"
fi
echo "Tables: $PRES/tables/results.md | GIFs: $PRES/figures/*_comparison.gif"
