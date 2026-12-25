"""
Stage 1: synthetic lensless TUM RGB-D.

For each sequence, writes (all 384x384, TUM layout, with groundtruth.txt):
  tum_data/<seq>/original/        rgb/ + rgb.txt     whole frames resized to 384x384    (--no_original to skip)
  tum_data/<seq>/lensless/        meas/ + meas.txt   simulated PhlatCam raw measurements
  tum_data/<seq>/reconstructed/   rgb/ + rgb.txt     FlatNet reconstructions
  tum_data/<seq>/stage1/          rgb/ + rgb.txt     FlatNet first stage only            (--save_stage1)
  tum_data/<seq>/geometry.json    x/y scale used, for the camera intrinsics

The simulator, PSF and sensor noise are the ones your FlatNet was trained with (flatnet_experiments,
sensor settings read from the training dataset's info.json). Fresh noise per frame, fixed PSF.
Interrupted runs resume: existing files are skipped.

Usage:
  python make_tum_dataset.py --sequences fr1_xyz fr1_desk --device cuda:0
"""

import argparse
import json
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_utils as U  # noqa: E402

_SIM = None


def _init(flatnet_dir, psf, sensor):
    global _SIM
    common, _ = U.flatnet_modules(flatnet_dir)
    _SIM = common.PhlatCamSimulator(psf, sensor)


def _simulate(job):
    src, meas_path, orig_path, seed = job
    if meas_path.exists() and (orig_path is None or orig_path.exists()):
        return
    scene = U.tum_to_square(cv2.imread(str(src), cv2.IMREAD_COLOR))
    if orig_path is not None and not orig_path.exists():
        cv2.imwrite(str(orig_path), scene)
    if not meas_path.exists():
        cv2.imwrite(str(meas_path), _SIM.simulate(scene, np.random.default_rng(seed)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sequences", nargs="+", default=["fr1_xyz", "fr1_desk"],
                   help="e.g. fr1_xyz fr1_desk fr2_xyz fr3_long_office_household")
    p.add_argument("--data_root", type=Path, default=U.HERE / "tum_data")
    p.add_argument("--downloads", type=Path, default=U.HERE / "downloads")
    p.add_argument("--flatnet_dir", type=Path, default=U.DEFAULT_FLATNET_DIR)
    p.add_argument("--flatnet_dataset", default="mirflickr_10k",
                   help="Dataset your FlatNet was trained on (selects checkpoint + sensor settings)")
    p.add_argument("--ckpt_dir", type=Path, default=None, help="Use these weights instead")
    p.add_argument("--device", default=None)
    p.add_argument("--workers", type=int, default=8, help="Parallel simulation processes")
    p.add_argument("--no_original", action="store_true", help="Don't save the original frames")
    p.add_argument("--save_stage1", action="store_true", help="Also save FlatNet's first-stage output")
    p.add_argument("--skip_recon", action="store_true", help="Only simulate measurements")
    p.add_argument("--seed", type=int, default=0)
    a, _ = p.parse_known_args(argv)

    common, train = U.flatnet_modules(a.flatnet_dir)
    repo = common.ensure_repo(Path(a.flatnet_dir).resolve() / "flatnet")
    psf = common.load_psf(repo)
    info_path = Path(a.flatnet_dir).resolve() / "datasets" / a.flatnet_dataset / "info.json"
    sensor_cfg = json.loads(info_path.read_text())["sensor"] if info_path.exists() else {}
    sensor = common.Sensor(**sensor_cfg)
    print(f"Sensor model: {sensor}  ({'from ' + str(info_path) if sensor_cfg else 'defaults'})")

    model = None
    if not a.skip_recon:
        import torch

        device = a.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        ck = Path(a.ckpt_dir).resolve() if a.ckpt_dir else train.ckpt_dir(Path(a.flatnet_dir) / "runs",
                                                                           a.flatnet_dataset)
        print(f"FlatNet weights: {ck}")
        model = (*common.load_model(repo, ck, device), device)

    for seq in a.sequences:
        print(f"\n=== {seq} ===")
        src_dir = U.download_tum(seq, a.downloads)
        rows = U.read_tum_list(src_dir / "rgb.txt")
        root = (a.data_root / seq).resolve()
        geom = U.crop_params(*cv2.imread(str(src_dir / rows[0][1])).shape[:2])
        geom["note"] = "whole 640x480 frame resized to size x size (no crop); scale_x, scale_y per axis"
        root.mkdir(parents=True, exist_ok=True)
        (root / "geometry.json").write_text(json.dumps(geom, indent=2))

        dirs = {"lensless": root / "lensless" / "meas"}
        if not a.no_original:
            dirs["original"] = root / "original" / "rgb"
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)

        # ---- simulate (parallel, CPU) ---- #
        jobs = [(src_dir / rel, dirs["lensless"] / Path(rel).name,
                 None if a.no_original else dirs["original"] / Path(rel).name, a.seed + i)
                for i, (ts, rel) in enumerate(rows)]
        print(f"[simulate] {len(jobs)} frames")
        with Pool(a.workers, initializer=_init, initargs=(str(a.flatnet_dir), psf, sensor)) as pool:
            for k, _ in enumerate(pool.imap(_simulate, jobs, chunksize=4)):
                print(f"\r  {k + 1}/{len(jobs)}", end="", flush=True)
        print()
        U.write_tum_list(root / "lensless" / "meas.txt", [(ts, f"meas/{Path(r).name}") for ts, r in rows],
                         "simulated PhlatCam measurements (raw Bayer, 12-bit)")
        shutil.copy(src_dir / "groundtruth.txt", root / "lensless" / "groundtruth.txt")
        if not a.no_original:
            U.write_tum_list(root / "original" / "rgb.txt", [(ts, f"rgb/{Path(r).name}") for ts, r in rows],
                             f"original frames, {geom['size']}x{geom['size']}")
            shutil.copy(src_dir / "groundtruth.txt", root / "original" / "groundtruth.txt")

        # ---- reconstruct (GPU) ---- #
        if model is not None:
            args, G, FFT, device = model
            outs = {"reconstructed": root / "reconstructed" / "rgb"}
            if a.save_stage1:
                outs["stage1"] = root / "stage1" / "rgb"
            for d in outs.values():
                d.mkdir(parents=True, exist_ok=True)
            print(f"[reconstruct] {len(rows)} frames on {device}")
            for k, (ts, rel) in enumerate(rows):
                name = Path(rel).name
                if all((d / name).exists() for d in outs.values()):
                    continue
                raw = cv2.imread(str(dirs["lensless"] / name), -1)
                rec, s1 = common.reconstruct(args, G, FFT, common.raw_to_input(raw), device)
                cv2.imwrite(str(outs["reconstructed"] / name), (rec[:, :, ::-1] * 255).round().astype(np.uint8))
                if a.save_stage1:
                    cv2.imwrite(str(outs["stage1"] / name), (s1[:, :, ::-1] * 255).round().astype(np.uint8))
                if (k + 1) % 25 == 0 or k + 1 == len(rows):
                    print(f"\r  {k + 1}/{len(rows)}", end="", flush=True)
            print()
            for variant in outs:
                U.write_tum_list(root / variant / "rgb.txt", [(ts, f"rgb/{Path(r).name}") for ts, r in rows],
                                 f"{variant} frames from simulated PhlatCam measurements")
                shutil.copy(src_dir / "groundtruth.txt", root / variant / "groundtruth.txt")

        print(f"Done: {root}")


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    main()
