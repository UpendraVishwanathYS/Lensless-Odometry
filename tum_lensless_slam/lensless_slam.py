"""
Stage 3: visual odometry on the FlatNet RECONSTRUCTIONS, plus reconstruction quality (PSNR / SSIM
against the original frames) and a comparison table with the stage-2 baseline.

Usage:
  python lensless_slam.py --sequences fr1_xyz fr1_desk
  python lensless_slam.py --sequences fr1_xyz --variants reconstructed stage1 --frontends orb sift superpoint
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_utils as U  # noqa: E402
from visual_slam import common_args, pick_device, print_table, run_variants  # noqa: E402


def image_quality(seq_root: Path, variant: str, every: int = 5) -> dict:
    from skimage.metrics import peak_signal_noise_ratio as psnr
    from skimage.metrics import structural_similarity as ssim

    if not (seq_root / "original" / "rgb.txt").exists():
        return {}
    p, s = [], []
    for ts, rel in U.read_tum_list(seq_root / variant / "rgb.txt")[::every]:
        o = cv2.imread(str(seq_root / "original" / rel))
        r = cv2.imread(str(seq_root / variant / rel))
        p.append(psnr(o, r, data_range=255))
        try:
            s.append(ssim(o, r, channel_axis=2, data_range=255))
        except TypeError:  # scikit-image < 0.19
            s.append(ssim(o, r, multichannel=True, data_range=255))
    return {"psnr_db": float(np.mean(p)), "ssim": float(np.mean(s))}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common_args(p)
    p.add_argument("--variants", nargs="+", default=["reconstructed"], help="folders under tum_data/<seq>/")
    a, _ = p.parse_known_args(argv)

    cache = {}

    def quality(seq, variant):
        if (seq, variant) not in cache:
            cache[(seq, variant)] = image_quality(a.data_root / seq, variant)
            q = cache[(seq, variant)]
            if q:
                print(f"  image quality {seq}/{variant}: PSNR {q['psnr_db']:.2f} dB, SSIM {q['ssim']:.3f}")
        return cache[(seq, variant)]

    rows = run_variants(a.data_root, a.sequences, a.variants, a.frontends, pick_device(a.device), a.scale,
                        a.results, extra=quality, sp_weights=a.sp_weights, sp_resize=a.sp_resize)
    U.write_csv(rows, a.results / "lensless_slam.csv")
    (a.results / "lensless_slam.json").write_text(json.dumps(rows, indent=2))

    base = a.results / "visual_slam.json"
    allrows = (json.loads(base.read_text()) if base.exists() else []) + rows
    allrows.sort(key=lambda r: (r["sequence"], r["frontend"], r["input"] != "original", r["input"]))
    U.write_csv(allrows, a.results / "comparison.csv")
    print_table(allrows)
    return allrows


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    main()
