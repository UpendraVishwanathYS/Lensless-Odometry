"""
Shared code for the TUM lensless SLAM pipeline.

Frame geometry: FlatNet (repo setup) reconstructs 384x384 images, TUM frames are 640x480.
Every WHOLE frame is resized to 384x384 (no crop: full field of view). The scale differs per axis
(sx = 384/640 = 0.6, sy = 384/480 = 0.8), which is still an exact pinhole camera:
    fx' = sx fx,  fy' = sy fy,  cx' = sx (cx + 0.5) - 0.5,  cy' = sy (cy + 0.5) - 0.5
Distortion coefficients are in normalised coordinates and do not change.
The original, lensless and reconstructed versions all use this geometry, so odometry results compare
like with like.
"""

from __future__ import annotations

import json
import sys
import tarfile
import urllib.request
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_FLATNET_DIR = HERE.parent / "flatnet_experiments"
SIZE = 384
TUM_HW = (480, 640)
TUM_HOSTS = ["https://cvg.cit.tum.de/rgbd/dataset", "https://vision.in.tum.de/rgbd/dataset"]

# TUM RGB-D colour-camera calibration (from the TUM benchmark; identical to ORB-SLAM3's TUM{1,2,3}.yaml).
# Distortion in OpenCV order (k1, k2, p1, p2, k3). fr3 images are already undistorted.
TUM_CALIB = {
    1: dict(fx=517.306408, fy=516.469215, cx=318.643040, cy=255.313989,
            dist=[0.262383, -0.953104, -0.005358, 0.002628, 1.163314]),
    2: dict(fx=520.908620, fy=521.007327, cx=325.141442, cy=249.701764,
            dist=[0.231222, -0.784899, -0.003257, -0.000105, 0.917205]),
    3: dict(fx=535.4, fy=539.2, cx=320.1, cy=247.6, dist=[0.0, 0.0, 0.0, 0.0, 0.0]),
}


# --------------------------------------------------------------------------- #
# TUM data
# --------------------------------------------------------------------------- #
def tum_full_name(seq: str) -> str:
    """'fr1_xyz' -> 'rgbd_dataset_freiburg1_xyz'"""
    fr, rest = seq.split("_", 1)
    return f"rgbd_dataset_freiburg{fr[2:]}_{rest}"


def freiburg_id(seq: str) -> int:
    return int(seq.split("_")[0][2:])


def download_tum(seq: str, dest: Path) -> Path:
    dest = Path(dest)
    name = tum_full_name(seq)
    seq_dir = dest / name
    if (seq_dir / "rgb.txt").exists():
        return seq_dir
    dest.mkdir(parents=True, exist_ok=True)
    tgz = dest / f"{name}.tgz"
    if not tgz.exists():
        err = None
        for host in TUM_HOSTS:
            url = f"{host}/freiburg{freiburg_id(seq)}/{name}.tgz"
            try:
                print(f"[download] {url}")
                tmp = tgz.with_suffix(".part")
                urllib.request.urlretrieve(url, tmp, lambda b, bs, t: print(
                    f"\r  {b * bs / 1e6:.0f}/{t / 1e6:.0f} MB", end="", flush=True))
                tmp.rename(tgz)
                print()
                break
            except Exception as e:
                err = e
                print(f"\n  failed: {e}")
        else:
            raise RuntimeError(f"Could not download {name}: {err}")
    print(f"[extract] {tgz.name}")
    with tarfile.open(tgz) as tf:
        tf.extractall(dest)
    return seq_dir


def read_tum_list(path: Path):
    return [l.split()[:2] for l in open(path) if l.strip() and not l.startswith("#")]


def write_tum_list(path: Path, rows, header: str):
    with open(path, "w") as f:
        f.write(f"# {header}\n# timestamp filename\n")
        for ts, rel in rows:
            f.write(f"{ts} {rel}\n")


# --------------------------------------------------------------------------- #
# Geometry: whole 640x480 frame -> 384x384 (squashed, nothing cropped)
# --------------------------------------------------------------------------- #
def crop_params(h: int = TUM_HW[0], w: int = TUM_HW[1], size: int = SIZE) -> dict:
    return {"x0": 0, "y0": 0, "scale_x": size / w, "scale_y": size / h, "size": size}


def tum_to_square(img: np.ndarray, size: int = SIZE) -> np.ndarray:
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def transform_intrinsics(fx, fy, cx, cy, p: dict) -> dict:
    sx, sy = p.get("scale_x", p.get("scale")), p.get("scale_y", p.get("scale"))  # old files: one "scale"
    return {"fx": sx * fx, "fy": sy * fy, "cx": sx * (cx + 0.5 - p["x0"]) - 0.5, "cy": sy * (cy + 0.5 - p["y0"]) - 0.5}


# --------------------------------------------------------------------------- #
# FlatNet (from flatnet_experiments)
# --------------------------------------------------------------------------- #
def flatnet_modules(flatnet_dir: Path):
    """Import common.py and train.py from flatnet_experiments."""
    flatnet_dir = Path(flatnet_dir).resolve()
    if not (flatnet_dir / "common.py").exists():
        sys.exit(f"flatnet_experiments not found at {flatnet_dir} (set --flatnet_dir)")
    if str(flatnet_dir) not in sys.path:
        sys.path.insert(0, str(flatnet_dir))
    import common  # noqa: E402
    import train  # noqa: E402
    return common, train


def camera_for(seq: str, geom: dict):
    """K (3x3) and distortion of the resized frames for a TUM sequence."""
    c = TUM_CALIB[freiburg_id(seq)]
    k = transform_intrinsics(c["fx"], c["fy"], c["cx"], c["cy"], geom)
    K = np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]], dtype=np.float64)
    return K, np.array(c["dist"], dtype=np.float64)


def write_csv(rows: list, path: Path):
    import csv

    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"[saved] {path}")
