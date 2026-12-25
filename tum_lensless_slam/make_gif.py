"""
Animated GIF of a sequence: image panels side by side, plus a live trajectory panel.

Image panels (--panels, any of): original, lensless (raw measurement), reconstructed, stage1,
or any other folder under tum_data/<seq>/.
Trajectory panel (--traj): odometry results from visual_slam.py / lensless_slam.py, drawn growing
over the ground-truth path (Sim(3)-aligned, as in the metrics).

Usage:
  python make_gif.py --sequence fr1_xyz
  python make_gif.py --sequence fr1_xyz --panels original reconstructed --traj original/orb reconstructed/orb
  python make_gif.py --sequence fr1_xyz --start 200 --n_frames 150 --step 2 --fps 15 --size 256
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_utils as U  # noqa: E402
import vo  # noqa: E402

COLOURS = [(40, 40, 230), (230, 120, 30), (40, 170, 40), (200, 40, 200), (30, 190, 220)]  # BGR
TITLES = {"original": "Original", "lensless": "Lensless measurement", "reconstructed": "FlatNet reconstruction",
          "stage1": "FlatNet stage 1"}


# --------------------------------------------------------------------------- #
# Image panels
# --------------------------------------------------------------------------- #
def raw_to_preview(raw: np.ndarray) -> np.ndarray:
    """Raw Bayer (12-bit) -> displayable BGR, contrast-stretched (measurements look like a glow)."""
    rgb = np.stack([raw[0::2, 0::2], 0.5 * (raw[0::2, 1::2].astype(np.float32) + raw[1::2, 0::2]), raw[1::2, 1::2]],
                   -1).astype(np.float32)
    rgb /= max(np.percentile(rgb, 99.8), 1)
    return (np.clip(rgb, 0, 1)[:, :, ::-1] * 255).astype(np.uint8)


def panel_image(seq_root: Path, panel: str, name: str, size: int):
    d = seq_root / panel
    path = d / "meas" / name if (d / "meas").is_dir() else d / "rgb" / name
    if not path.exists():
        return None
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img.dtype == np.uint16:  # raw measurement
        img = raw_to_preview(img)
        h, w = img.shape[:2]
        s = min(h, w)  # show the centre square of the sensor window
        img = img[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    elif img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------- #
# Trajectory panel
# --------------------------------------------------------------------------- #
def load_traj(path: Path):
    rows = np.array([[float(x) for x in l.split()] for l in open(path) if l.strip() and not l.startswith("#")])
    return rows[:, 0], rows[:, 1:4]


class TrajPanel:
    def __init__(self, seq_dir: Path, traj_files: dict, size: int):
        ts_gt, Ts_gt = vo.load_groundtruth(seq_dir / "groundtruth.txt")
        self.gt = np.array([T[:3, 3] for T in Ts_gt])
        self.ts_gt, self.Ts_gt = ts_gt, Ts_gt
        self.axes = np.argsort(self.gt.std(0))[::-1][:2]  # the two axes the camera moves along most
        self.size = size
        self.trajs = {}
        for label, path in traj_files.items():
            ts, xyz = load_traj(path)
            pairs = [(p, vo.gt_pose_at(ts_gt, Ts_gt, t)) for t, p in zip(ts, xyz)]
            pairs = [(p, g[:3, 3]) for p, g in pairs if g is not None]
            if len(pairs) >= 3:
                e, g = map(np.array, zip(*pairs))
                s, R, t = vo.umeyama(e, g)
                xyz = (s * (R @ xyz.T)).T + t
            self.trajs[label] = (ts, xyz)
        pts = np.vstack([self.gt] + [x for _, x in self.trajs.values()])[:, self.axes]
        lo, hi = np.percentile(pts, 1, axis=0), np.percentile(pts, 99, axis=0)
        c, r = (lo + hi) / 2, max((hi - lo).max() / 2, 1e-3) * 1.15
        m = 0.08 * size
        self.to_px = lambda p: np.stack([(p[:, 0] - c[0]) / r * (size / 2 - m) + size / 2,
                                         size / 2 - (p[:, 1] - c[1]) / r * (size / 2 - m)], 1).astype(np.int32)
        self.base = np.full((size, size, 3), 255, np.uint8)
        cv2.polylines(self.base, [self.to_px(self.gt[:, self.axes])], False, (170, 170, 170), 1, cv2.LINE_AA)

    def draw(self, t_now: float):
        img = self.base.copy()
        g = vo.gt_pose_at(self.ts_gt, self.Ts_gt, t_now, max_dt=0.05)
        if g is not None:
            cv2.circle(img, tuple(self.to_px(g[None, :3, 3][:, self.axes])[0]), 4, (0, 0, 0), -1, cv2.LINE_AA)
        for k, (label, (ts, xyz)) in enumerate(self.trajs.items()):
            col = COLOURS[k % len(COLOURS)]
            sel = xyz[ts <= t_now + 1e-6]
            if len(sel) >= 2:
                cv2.polylines(img, [self.to_px(sel[:, self.axes])], False, col, 2, cv2.LINE_AA)
            if len(sel):
                cv2.circle(img, tuple(self.to_px(sel[-1:, self.axes])[0]), 4, col, -1, cv2.LINE_AA)
            cv2.putText(img, label, (8, self.size - 10 - 16 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
        cv2.putText(img, "ground truth", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (130, 130, 130), 1, cv2.LINE_AA)
        ax = "xyz"
        cv2.putText(img, f"{ax[self.axes[0]]}-{ax[self.axes[1]]} plane", (self.size - 92, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (130, 130, 130), 1, cv2.LINE_AA)
        return img


# --------------------------------------------------------------------------- #
def titled(img, title, h=26):
    bar = np.full((h, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sequence", default="fr1_xyz")
    p.add_argument("--panels", nargs="+", default=["original", "lensless", "reconstructed"])
    p.add_argument("--labels", nargs="*", default=None,
                   help="legend names for --traj, same order (default: the variant/front-end names)")
    p.add_argument("--traj", nargs="*", default=None,
                   help="variant/front-end pairs, e.g. original/orb reconstructed/orb "
                        "(default: every result found for the sequence; '--traj' alone = none)")
    p.add_argument("--data_root", type=Path, default=U.HERE / "tum_data")
    p.add_argument("--results", type=Path, default=U.HERE / "results")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--start", type=int, default=0, help="first frame")
    p.add_argument("--n_frames", type=int, default=200, help="frames in the GIF (after --step)")
    p.add_argument("--step", type=int, default=2, help="use every n-th frame")
    p.add_argument("--fps", type=float, default=15)
    p.add_argument("--size", type=int, default=256, help="panel size in pixels")
    a, _ = p.parse_known_args(argv)

    from PIL import Image

    seq_root = a.data_root / a.sequence
    panels = [x for x in a.panels if (seq_root / x).is_dir()]
    if missing := [x for x in a.panels if x not in panels]:
        print(f"[skip] panels not found in {seq_root}: {missing}")
    ref = next((seq_root / x / f for x in panels for f in ("rgb.txt", "meas.txt") if (seq_root / x / f).exists()),
               None)
    if ref is None:
        sys.exit(f"No image folders found in {seq_root}. Run make_tum_dataset.py first.")
    rows = U.read_tum_list(ref)[a.start::a.step][:a.n_frames]

    res_seq = a.results / a.sequence
    if a.traj is None:  # every result available
        traj_files = {f"{d.parent.name}/{d.name}": d / "trajectory.txt"
                      for d in sorted(res_seq.glob("*/*")) if (d / "trajectory.txt").exists()}
    else:
        labels = a.labels if a.labels and len(a.labels) == len(a.traj) else a.traj
        traj_files = {lab: res_seq / t / "trajectory.txt" for t, lab in zip(a.traj, labels)
                      if (res_seq / t / "trajectory.txt").exists()}
    gt_dir = next((seq_root / x for x in panels if (seq_root / x / "groundtruth.txt").exists()), None)
    traj = TrajPanel(gt_dir, traj_files, a.size) if traj_files and gt_dir else None
    print(f"{len(rows)} frames | panels: {panels} | trajectories: {list(traj_files) or 'none'}")

    frames = []
    for k, (ts, rel) in enumerate(rows):
        name = Path(rel).name
        tiles = []
        for x in panels:
            img = panel_image(seq_root, x, name, a.size)
            tiles.append(titled(img if img is not None else np.full((a.size, a.size, 3), 230, np.uint8),
                                TITLES.get(x, x)))
        if traj:
            tiles.append(titled(traj.draw(float(ts)), "Visual odometry"))
        frame = np.hstack([np.pad(t, ((0, 0), (0, 4), (0, 0)), constant_values=255) for t in tiles])
        header = np.full((24, frame.shape[1], 3), 245, np.uint8)
        cv2.putText(header, f"{a.sequence}   frame {a.start + k * a.step}   t = {float(ts) - float(rows[0][0]):5.2f} s",
                    (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1, cv2.LINE_AA)
        frame = np.vstack([header, frame])
        frames.append(Image.fromarray(frame[:, :, ::-1]))
        print(f"\r  frame {k + 1}/{len(rows)}", end="", flush=True)
    print()

    out = a.out or a.results / a.sequence / f"{a.sequence}_{'_'.join(panels)}.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    pal = [f.quantize(colors=256, method=Image.Quantize.MEDIANCUT) for f in frames]
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=int(1000 / a.fps), loop=0, optimize=True)
    print(f"[saved] {out}  ({out.stat().st_size / 1e6:.1f} MB, {len(frames)} frames)")
    return out


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    main()
