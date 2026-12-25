"""
Stage 2: visual odometry baseline on the ORIGINAL frames (384x384, same crop as the lensless data).

Pure Python: OpenCV + NumPy (+ PyTorch for SuperPoint/LightGlue). Nothing to compile.

Usage:
  python visual_slam.py --sequences fr1_xyz fr1_desk
  python visual_slam.py --sequences fr1_xyz --frontends orb sift superpoint --device cuda:0
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_utils as U  # noqa: E402
import vo  # noqa: E402


def run_variants(data_root, sequences, variants, frontends, device, scale, results, extra=None,
                 sp_weights=None, sp_resize=1024):
    """Run VO for every sequence x variant x front-end. Returns list of result rows."""
    cfg = vo.VOConfig(scale=scale)
    fes = {name: vo.make_frontend(name, device, sp_weights, sp_resize) for name in frontends}
    rows = []
    for seq in sequences:
        geom = json.loads((Path(data_root) / seq / "geometry.json").read_text())
        K, dist = U.camera_for(seq, geom)
        for variant in variants:
            seq_dir = Path(data_root) / seq / variant
            if not (seq_dir / "rgb.txt").exists():
                sys.exit(f"{seq_dir} missing. Run make_tum_dataset.py first.")
            for name, fe in fes.items():
                print(f"\n=== VO: {seq} / {variant} / {name} ===")
                m = vo.run_and_save(seq_dir, K, dist, name, fe, Path(results) / seq / variant / name, cfg,
                                    f"{seq} {variant}")
                print(f"  tracked {m['tracked_pct']:.1f}%  rot err {m['rot_err_deg']:.2f} deg  "
                      f"dir err {m['dir_err_deg']:.1f} deg  ATE {m['ate_rmse_m']:.4f} m  "
                      f"({m['n_keyframes']} keyframes, {m['n_reinit']} re-inits)")
                row = {"sequence": seq, "input": variant, "frontend": name}
                if extra:
                    row.update(extra(seq, variant))
                rows.append({**row, **m})
    return rows


def fmt(x, nd=3):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def print_table(rows):
    print("\n| Sequence | Input | Front-end | PSNR (dB) | SSIM | Tracked (%) | Rot err (deg) | Dir err (deg) | ATE (m) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['sequence']} | {r['input']} | {r['frontend']} | {fmt(r.get('psnr_db'), 2)} | "
              f"{fmt(r.get('ssim'))} | {fmt(r.get('tracked_pct'), 1)} | {fmt(r.get('rot_err_deg'), 2)} | "
              f"{fmt(r.get('dir_err_deg'), 1)} | {fmt(r.get('ate_rmse_m'))} |")


def common_args(p):
    p.add_argument("--sequences", nargs="+", default=["fr1_xyz", "fr1_desk"])
    p.add_argument("--frontends", nargs="+", default=["orb", "superpoint"],
                   help="orb, sift, superpoint, superpoint_ft (fine-tuned; needs --sp_weights)")
    p.add_argument("--sp_weights", type=Path, default=None,
                   help="fine-tuned SuperPoint weights for superpoint_ft (superpoint_finetune/runs/<name>/superpoint_best.pth)")
    p.add_argument("--sp_resize", type=int, default=1024, help="long side SuperPoint runs at (keep = training)")
    p.add_argument("--scale", choices=["gt", "none"], default="gt",
                   help="gt: step length from ground truth (needed for ATE); none: scale-free metrics only")
    p.add_argument("--device", default=None, help="for SuperPoint/LightGlue, e.g. cuda:0")
    p.add_argument("--data_root", type=Path, default=U.HERE / "tum_data")
    p.add_argument("--results", type=Path, default=U.HERE / "results")


def pick_device(d):
    if d:
        return d
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common_args(p)
    a, _ = p.parse_known_args(argv)
    rows = run_variants(a.data_root, a.sequences, ["original"], a.frontends, pick_device(a.device), a.scale,
                        a.results, sp_weights=a.sp_weights, sp_resize=a.sp_resize)
    U.write_csv(rows, a.results / "visual_slam.csv")
    (a.results / "visual_slam.json").write_text(json.dumps(rows, indent=2))
    print_table(rows)
    return rows


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    main()
