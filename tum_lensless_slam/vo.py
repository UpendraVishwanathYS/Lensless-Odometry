"""
Monocular visual odometry in pure Python (OpenCV + NumPy; optional PyTorch for learned features).

Per frame:
  1. extract features (ORB / SIFT / SuperPoint) and match them to the current keyframe
  2. undistort the matched points with the camera model
  3. essential matrix with RANSAC -> relative rotation R and translation direction t (recoverPose)
  4. chain the motions: T_world_cam(new) = T_world_cam(keyframe) * inverse([R | s t])
The current frame becomes the next keyframe once there is enough parallax: image motion caused by
translation, after removing the rotation (min_parallax px). Small parallax gives unreliable
translation directions, so frames in between are tracked but not used as keyframes.

Monocular VO cannot observe scale. Two options:
  scale="gt"    step length |t| from ground truth (standard in monocular VO benchmarks); rotation and
                translation DIRECTION are still estimated purely from the images
  scale="none"  unit steps; only the scale-free metrics are meaningful

Metrics:
  tracked_pct            frames whose motion could be estimated
  rot_err_deg            rotation error per keyframe step (median)
  dir_err_deg            translation-direction error per keyframe step (median, steps > 1 cm)
  ate_rmse_m             trajectory error after Sim(3) alignment (Umeyama), with scale="gt"
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# Feature front-ends
# --------------------------------------------------------------------------- #
class OpenCVFeatures:
    def __init__(self, kind: str = "orb", n: int = 2000, ratio: float = 0.8):
        self.kind, self.ratio = kind, ratio
        if kind == "orb":
            self.det = cv2.ORB_create(nfeatures=n, fastThreshold=10)
            self.norm = cv2.NORM_HAMMING
        elif kind == "sift":
            self.det = cv2.SIFT_create(nfeatures=n)
            self.norm = cv2.NORM_L2
        else:
            raise ValueError(kind)
        self.matcher = cv2.BFMatcher(self.norm)

    def extract(self, img_bgr):
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        kps, desc = self.det.detectAndCompute(gray, None)
        pts = np.array([k.pt for k in kps], np.float64).reshape(-1, 2)
        return {"pts": pts, "desc": desc}

    def match(self, a, b):
        """Lowe ratio test + mutual check. Returns (pts_a, pts_b)."""
        if a["desc"] is None or b["desc"] is None or len(a["pts"]) < 8 or len(b["pts"]) < 8:
            return np.zeros((0, 2)), np.zeros((0, 2))
        fwd = self.matcher.knnMatch(a["desc"], b["desc"], k=2)
        good = {m.queryIdx: m.trainIdx for m, *n in fwd if n and m.distance < self.ratio * n[0].distance}
        bwd = self.matcher.match(b["desc"], a["desc"])
        back = {m.queryIdx: m.trainIdx for m in bwd}
        pairs = [(i, j) for i, j in good.items() if back.get(j) == i]
        if not pairs:
            return np.zeros((0, 2)), np.zeros((0, 2))
        ia, ib = map(np.array, zip(*pairs))
        return a["pts"][ia], b["pts"][ib]


class SuperPointLightGlue:
    """Learned features (SuperPoint) + learned matcher (LightGlue). Pure PyTorch, no compilation."""

    def __init__(self, device: str = "cpu", n: int = 1024, weights=None, resize: int = 1024):
        """weights: fine-tuned SuperPoint state_dict (superpoint_finetune/train.py); None = pretrained.
        resize: long side SuperPoint runs at (LightGlue's default 1024; the fine-tuning uses the same)."""
        import torch
        from lightglue import LightGlue, SuperPoint

        self.torch, self.device, self.resize = torch, device, resize
        self.ext = SuperPoint(max_num_keypoints=n)
        if weights:
            sd = torch.load(weights, map_location="cpu")
            self.ext.load_state_dict(sd["state_dict"] if isinstance(sd, dict) and "state_dict" in sd else sd)
            print(f"  SuperPoint weights: {weights}")
        self.ext = self.ext.eval().to(device)
        self.matcher = LightGlue(features="superpoint").eval().to(device)

    def extract(self, img_bgr):
        t = self.torch.from_numpy(img_bgr[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255).to(self.device)
        with self.torch.no_grad():
            f = self.ext.extract(t, resize=self.resize)
        return {"feats": f, "pts": f["keypoints"][0].cpu().numpy().astype(np.float64)}

    def match(self, a, b):
        from lightglue.utils import rbd

        with self.torch.no_grad():
            m = rbd(self.matcher({"image0": a["feats"], "image1": b["feats"]}))["matches"].cpu().numpy()
        return a["pts"][m[:, 0]], b["pts"][m[:, 1]]


def make_frontend(name: str, device: str = "cpu", sp_weights=None, sp_resize: int = 1024):
    if name in ("orb", "sift"):
        return OpenCVFeatures(name)
    if name in ("superpoint", "superpoint_lightglue"):
        return SuperPointLightGlue(device, resize=sp_resize)
    if name == "superpoint_ft":  # SuperPoint fine-tuned on lensless reconstructions + pretrained LightGlue
        if not sp_weights:
            raise ValueError("superpoint_ft needs --sp_weights <superpoint_finetune/runs/<name>/superpoint_best.pth>")
        return SuperPointLightGlue(device, weights=sp_weights, resize=sp_resize)
    raise ValueError(f"Unknown front-end '{name}' (orb, sift, superpoint, superpoint_ft)")


# --------------------------------------------------------------------------- #
# Ground truth helpers
# --------------------------------------------------------------------------- #
def quat_to_R(qx, qy, qz, qw):
    from scipy.spatial.transform import Rotation

    return Rotation.from_quat([qx, qy, qz, qw]).as_matrix()


def R_to_quat(R):
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(R).as_quat()  # x, y, z, w


def load_groundtruth(path: Path):
    """TUM groundtruth.txt -> (timestamps, list of 4x4 T_world_cam)."""
    rows = np.array([[float(x) for x in l.split()] for l in open(path) if l.strip() and not l.startswith("#")])
    Ts = []
    for r in rows:
        T = np.eye(4)
        T[:3, :3] = quat_to_R(*r[4:8])
        T[:3, 3] = r[1:4]
        Ts.append(T)
    return rows[:, 0], Ts


def gt_pose_at(ts_gt, Ts_gt, t, max_dt=0.02):
    i = int(np.searchsorted(ts_gt, t))
    cands = [j for j in (i - 1, i) if 0 <= j < len(ts_gt)]
    j = min(cands, key=lambda j: abs(ts_gt[j] - t))
    return Ts_gt[j] if abs(ts_gt[j] - t) <= max_dt else None


def angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def umeyama(src, dst, with_scale=True):
    """Similarity transform (s, R, t) minimising ||dst - (s R src + t)||."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / xs.var(0).sum() if with_scale else 1.0
    return s, R, mu_d - s * R @ mu_s


# --------------------------------------------------------------------------- #
# Visual odometry
# --------------------------------------------------------------------------- #
@dataclass
class VOConfig:
    min_matches: int = 30
    min_inliers: int = 20
    min_flow: float = 4.0  # px: below this median motion, don't even try (tracked, no keyframe)
    min_parallax: float = 10.0  # px: translation-induced motion (after removing rotation) for a keyframe
    max_wait: int = 20  # frames to wait for enough parallax before accepting a keyframe anyway
    ransac_px: float = 1.0  # RANSAC threshold in pixels
    max_skip: int = 15  # frames to keep trying against the keyframe before re-initialising
    scale: str = "gt"


@dataclass
class VOResult:
    keyframes: list = field(default_factory=list)  # (timestamp, 4x4 T_world_cam)
    steps: list = field(default_factory=list)  # per keyframe step: dict with errors
    n_frames: int = 0
    n_tracked: int = 0
    n_reinit: int = 0


def run_vo(seq_dir: Path, K, dist, frontend, cfg: VOConfig = VOConfig(), log_every: int = 100) -> VOResult:
    """Monocular VO on a TUM-layout folder (rgb.txt + rgb/ + groundtruth.txt)."""
    cv2.setRNGSeed(0)
    seq_dir = Path(seq_dir)
    rows = [l.split()[:2] for l in open(seq_dir / "rgb.txt") if l.strip() and not l.startswith("#")]
    ts_gt, Ts_gt = load_groundtruth(seq_dir / "groundtruth.txt")
    f = K[0, 0]

    def norm_pts(p):
        return cv2.undistortPoints(p.reshape(-1, 1, 2), K, dist).reshape(-1, 2)

    res = VOResult(n_frames=len(rows))
    kf = None  # dict(ts, feats, T_w)
    skipped = 0
    for k, (ts_s, rel) in enumerate(rows):
        ts = float(ts_s)
        feats = frontend.extract(cv2.imread(str(seq_dir / rel), cv2.IMREAD_COLOR))
        if kf is None:  # first frame: start at the ground-truth pose so plots overlay directly
            T0 = gt_pose_at(ts_gt, Ts_gt, ts)
            kf = {"ts": ts, "feats": feats, "T_w": T0 if T0 is not None else np.eye(4), "idx": k}
            res.keyframes.append((ts, kf["T_w"].copy()))
            res.n_tracked += 1
            continue

        p1, p2 = frontend.match(kf["feats"], feats)
        ok, new_kf = False, False
        if len(p1) >= cfg.min_matches:
            flow = float(np.median(np.linalg.norm(p2 - p1, axis=1)))
            if flow < cfg.min_flow:
                ok = True  # tracked, but too little motion for a reliable new keyframe
            else:
                n1, n2 = norm_pts(p1), norm_pts(p2)
                E, mask = cv2.findEssentialMat(n1, n2, np.eye(3), method=cv2.RANSAC, prob=0.999,
                                               threshold=cfg.ransac_px / f)
                if E is not None and E.shape == (3, 3) and int(mask.sum()) >= cfg.min_inliers:
                    n_in, R, t, pmask = cv2.recoverPose(E, n1, n2, np.eye(3), mask=mask)
                    inl = pmask.ravel() > 0
                    # parallax: motion left after removing the rotation (rotation says nothing about t)
                    if inl.any():
                        h = (R @ np.c_[n1[inl], np.ones(inl.sum())].T).T
                        parallax = float(np.median(np.linalg.norm(h[:, :2] / h[:, 2:] - n2[inl], axis=1)) * f)
                    else:
                        parallax = 0.0
                    waited = k - kf["idx"]
                    losing = len(p1) < 2 * cfg.min_matches  # matches running out: take a keyframe now
                    if n_in >= cfg.min_inliers and parallax < cfg.min_parallax and waited < cfg.max_wait \
                            and not losing:
                        ok = True  # tracked; wait for more parallax before making a keyframe
                    elif n_in >= cfg.min_inliers:
                        Ta, Tb = gt_pose_at(ts_gt, Ts_gt, kf["ts"]), gt_pose_at(ts_gt, Ts_gt, ts)
                        T_rel_gt = np.linalg.inv(Ta) @ Tb if Ta is not None and Tb is not None else None
                        s = 1.0
                        if cfg.scale == "gt":
                            if T_rel_gt is None:
                                s = None
                            else:
                                s = float(np.linalg.norm(T_rel_gt[:3, 3]))
                        if s is not None:
                            T_21 = np.eye(4)  # x_cam2 = R x_cam1 + t
                            T_21[:3, :3], T_21[:3, 3] = R, s * t.ravel()
                            T_12 = np.linalg.inv(T_21)  # pose of cam2 in cam1
                            T_w = kf["T_w"] @ T_12
                            step = {"ts": ts, "inliers": int(n_in), "flow_px": flow, "parallax_px": parallax}
                            if T_rel_gt is not None:
                                step["rot_err_deg"] = angle_deg(T_rel_gt[:3, :3].T @ T_12[:3, :3])
                                gt_len = float(np.linalg.norm(T_rel_gt[:3, 3]))
                                step["gt_step_m"] = gt_len
                                if gt_len > 0.01:
                                    c = np.dot(T_rel_gt[:3, 3], T_12[:3, 3]) / (gt_len * np.linalg.norm(T_12[:3, 3]))
                                    step["dir_err_deg"] = float(np.degrees(np.arccos(np.clip(c, -1, 1))))
                            res.steps.append(step)
                            res.keyframes.append((ts, T_w.copy()))
                            kf = {"ts": ts, "feats": feats, "T_w": T_w, "idx": k}
                            ok = new_kf = True

        if ok:
            res.n_tracked += 1
            skipped = 0
        else:
            skipped += 1
            if skipped > cfg.max_skip:  # lost: restart from here, keeping the last pose
                kf = {"ts": ts, "feats": feats, "T_w": kf["T_w"], "idx": k}
                res.n_reinit += 1
                skipped = 0
        if log_every and (k + 1) % log_every == 0:
            print(f"\r    frame {k + 1}/{len(rows)}  keyframes {len(res.keyframes)}  "
                  f"tracked {100 * res.n_tracked / (k + 1):.0f}%", end="", flush=True)
    if log_every:
        print()
    return res


def evaluate(res: VOResult, seq_dir: Path, scale: str = "gt") -> dict:
    ts_gt, Ts_gt = load_groundtruth(Path(seq_dir) / "groundtruth.txt")
    rot = [s["rot_err_deg"] for s in res.steps if "rot_err_deg" in s]
    dirs = [s["dir_err_deg"] for s in res.steps if "dir_err_deg" in s]
    out = {
        "tracked_pct": 100.0 * res.n_tracked / max(res.n_frames, 1),
        "n_keyframes": len(res.keyframes),
        "n_reinit": res.n_reinit,
        "rot_err_deg": float(np.median(rot)) if rot else float("nan"),
        "dir_err_deg": float(np.median(dirs)) if dirs else float("nan"),
        "ate_rmse_m": float("nan"),
    }
    est, gt = [], []
    for ts, T in res.keyframes:
        G = gt_pose_at(ts_gt, Ts_gt, ts)
        if G is not None:
            est.append(T[:3, 3])
            gt.append(G[:3, 3])
    if len(est) >= 3 and scale == "gt":
        est, gt = np.array(est), np.array(gt)
        s, R, t = umeyama(est, gt, with_scale=True)
        aligned = (s * (R @ est.T)).T + t
        out["ate_rmse_m"] = float(np.sqrt(np.mean(np.sum((aligned - gt) ** 2, axis=1))))
    return out


def save_trajectory(res: VOResult, path: Path):
    with open(path, "w") as f:
        f.write("# timestamp tx ty tz qx qy qz qw  (keyframes, T_world_cam)\n")
        for ts, T in res.keyframes:
            q = R_to_quat(T[:3, :3])
            f.write(f"{ts:.6f} " + " ".join(f"{v:.6f}" for v in (*T[:3, 3], *q)) + "\n")


def plot_trajectory(res: VOResult, seq_dir: Path, out_png: Path, title: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ts_gt, Ts_gt = load_groundtruth(Path(seq_dir) / "groundtruth.txt")
    gt_xyz = np.array([T[:3, 3] for T in Ts_gt])
    est = np.array([T[:3, 3] for _, T in res.keyframes])
    pairs = [(T[:3, 3], gt_pose_at(ts_gt, Ts_gt, ts)) for ts, T in res.keyframes]
    pairs = [(e, g[:3, 3]) for e, g in pairs if g is not None]
    if len(pairs) >= 3:
        e, g = map(np.array, zip(*pairs))
        s, R, t = umeyama(e, g)
        est = (s * (R @ est.T)).T + t
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.6))
    for a, (i, j, lab) in zip(ax, [(0, 1, "x-y"), (0, 2, "x-z")]):
        a.plot(gt_xyz[:, i], gt_xyz[:, j], "k-", lw=1, label="ground truth")
        if len(est):
            a.plot(est[:, i], est[:, j], "r.-", ms=2, lw=0.8, label="VO (Sim(3)-aligned)")
        a.set_xlabel("xyz"[i] + " [m]")
        a.set_ylabel("xyz"[j] + " [m]")
        a.set_title(lab)
        a.axis("equal")
        a.locator_params(nbins=5)
        a.legend(fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def run_and_save(seq_dir: Path, K, dist, frontend_name: str, frontend, out_dir: Path, cfg: VOConfig, label: str):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_vo(seq_dir, K, dist, frontend, cfg)
    m = evaluate(res, seq_dir, cfg.scale)
    save_trajectory(res, out_dir / "trajectory.txt")
    plot_trajectory(res, seq_dir, out_dir / "trajectory.png",
                    f"{label} | {frontend_name} | ATE {m['ate_rmse_m']:.3f} m | tracked {m['tracked_pct']:.0f}%")
    (out_dir / "metrics.json").write_text(json.dumps({**m, "steps": res.steps}, indent=2))
    return m
