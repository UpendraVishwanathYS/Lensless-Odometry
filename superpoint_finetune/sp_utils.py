"""
Shared code for fine-tuning SuperPoint on lensless (FlatNet) reconstructions.

Teacher-student distillation: the pretrained SuperPoint looks at the ORIGINAL frame (teacher, frozen),
a copy of it looks at the pixel-aligned FlatNet RECONSTRUCTION of the same frame (student, trained),
and the student learns to output the same keypoint heatmap and descriptors as the teacher.
Because the student's descriptors stay in the pretrained SuperPoint's descriptor space, the pretrained
LightGlue matcher keeps working with them, so LightGlue needs no retraining.

The network is LightGlue's SuperPoint (lightglue.SuperPoint). Fine-tuned weights are a plain
state_dict for that class, so they load with SuperPoint().load_state_dict(...).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DEFAULT_FLATNET_DIR = HERE.parent / "flatnet_experiments"
SP_RESIZE = 1024  # LightGlue's SuperPoint.extract() resizes the long side to 1024 by default;
                  # the visual odometry uses that, so training uses the same scale.


# --------------------------------------------------------------------------- #
# SuperPoint
# --------------------------------------------------------------------------- #
def load_superpoint(weights: str | Path | None = None, device: str = "cpu", **conf):
    """LightGlue's SuperPoint with pretrained weights, optionally replaced by fine-tuned ones."""
    from lightglue import SuperPoint

    sp = SuperPoint(**conf)  # downloads + loads the pretrained weights
    if weights:
        sd = torch.load(weights, map_location="cpu")
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        sp.load_state_dict(sd)
    return sp.to(device)


def dense_forward(sp, img_rgb: torch.Tensor):
    """
    SuperPoint's network without NMS / keypoint selection, for training.
    img_rgb: (B, 3, H, W) in [0, 1], H and W multiples of 8.
    Returns logits (B, 65, H/8, W/8) and L2-normalised descriptors (B, 256, H/8, W/8).
    Same layers and grayscale conversion as lightglue.SuperPoint.forward.
    """
    from kornia.color import rgb_to_grayscale

    x = rgb_to_grayscale(img_rgb)
    x = F.relu(sp.conv1a(x))
    x = F.relu(sp.conv1b(x))
    x = sp.pool(x)
    x = F.relu(sp.conv2a(x))
    x = F.relu(sp.conv2b(x))
    x = sp.pool(x)
    x = F.relu(sp.conv3a(x))
    x = F.relu(sp.conv3b(x))
    x = sp.pool(x)
    x = F.relu(sp.conv4a(x))
    x = F.relu(sp.conv4b(x))
    logits = sp.convPb(F.relu(sp.convPa(x)))
    desc = F.normalize(sp.convDb(F.relu(sp.convDa(x))), p=2, dim=1)
    return logits, desc


# freeze groups: everything up to and including these layers stays fixed
FREEZE_GROUPS = {
    "none": [],
    "conv1": ["conv1a", "conv1b"],
    "conv2": ["conv1a", "conv1b", "conv2a", "conv2b"],
    "conv3": ["conv1a", "conv1b", "conv2a", "conv2b", "conv3a", "conv3b"],
    "encoder": ["conv1a", "conv1b", "conv2a", "conv2b", "conv3a", "conv3b", "conv4a", "conv4b"],
}


def freeze(sp, group: str):
    names = FREEZE_GROUPS[group]
    for n, p in sp.named_parameters():
        p.requires_grad = n.split(".")[0] not in names


# --------------------------------------------------------------------------- #
# Images
# --------------------------------------------------------------------------- #
def read_rgb(path) -> torch.Tensor:
    """Image file -> (3, H, W) float RGB in [0, 1]."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255)


def read_pairs(path: Path):
    """Pairs file: one 'original<TAB>reconstruction' per line (absolute paths)."""
    rows = []
    for line in open(path):
        line = line.rstrip("\n")
        if line and not line.startswith("#"):
            o, r = line.split("\t")
            rows.append((o, r))
    return rows


class PairDataset(torch.utils.data.Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        o, r = self.pairs[i]
        return read_rgb(o), read_rgb(r)


# --------------------------------------------------------------------------- #
# Metrics (keypoints in input-pixel coordinates, as returned by SuperPoint.extract)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def cross_domain_metrics(f_teacher: dict, f_student: dict, thr: float = 3.0) -> dict:
    """
    Teacher features on the ORIGINAL vs student features on the RECONSTRUCTION of the same frame
    (pixel-aligned, so a correct correspondence is at the same location).
      repeat      fraction of teacher keypoints with a student keypoint within thr px
      xdom_prec   fraction of mutual-nearest-neighbour descriptor matches that are within thr px
      xdom_correct number of such correct matches
    """
    kt, dt = f_teacher["keypoints"][0], f_teacher["descriptors"][0]
    ks, ds = f_student["keypoints"][0], f_student["descriptors"][0]
    out = {"n_kp": float(len(ks)), "repeat": 0.0, "xdom_prec": 0.0, "xdom_correct": 0.0}
    if len(kt) == 0 or len(ks) == 0:
        return out
    out["repeat"] = float((torch.cdist(kt, ks).min(1).values <= thr).float().mean())
    sim = dt @ ds.T
    nn_ts, nn_st = sim.argmax(1), sim.argmax(0)
    it = torch.arange(len(kt), device=kt.device)
    mutual = nn_st[nn_ts] == it
    if mutual.any():
        ok = (kt[it[mutual]] - ks[nn_ts[mutual]]).norm(dim=1) <= thr
        out["xdom_prec"] = float(ok.float().mean())
        out["xdom_correct"] = float(ok.sum())
    return out


@torch.no_grad()
def homography_metrics(matcher, fa: dict, fb: dict, H: torch.Tensor, thr: float = 3.0) -> dict:
    """
    LightGlue matches between a reconstruction (fa) and a homography-warped copy of it (fb).
      hom_prec     fraction of matches within thr px of the true location (H applied to the point)
      hom_correct  number of correct matches
    Checks that the student's descriptors still work with the pretrained LightGlue.
    """
    from lightglue.utils import rbd

    out = {"hom_prec": 0.0, "hom_correct": 0.0}
    if fa["keypoints"].shape[1] < 2 or fb["keypoints"].shape[1] < 2:
        return out
    m = rbd(matcher({"image0": fa, "image1": fb}))["matches"]
    if len(m) == 0:
        return out
    pa = fa["keypoints"][0][m[:, 0]]
    pb = fb["keypoints"][0][m[:, 1]]
    ph = torch.cat([pa, torch.ones_like(pa[:, :1])], 1) @ H.T
    err = (ph[:, :2] / ph[:, 2:] - pb).norm(dim=1)
    ok = err <= thr
    out["hom_prec"] = float(ok.float().mean())
    out["hom_correct"] = float(ok.sum())
    return out


def random_homography(size: int, strength: float, gen: torch.Generator, max_rot_deg: float = 10.0,
                      scale_range=(0.85, 1.15)) -> torch.Tensor:
    """Random perspective warp of a size x size image: corner jitter + rotation + scale about the centre."""
    from kornia.geometry.transform import get_perspective_transform

    s = size - 1
    src = torch.tensor([[0, 0], [s, 0], [s, s], [0, s]], dtype=torch.float32)
    dst = src + (torch.rand(4, 2, generator=gen) * 2 - 1) * strength * size
    ang = float((torch.rand(1, generator=gen) * 2 - 1) * np.deg2rad(max_rot_deg))
    sc = float(scale_range[0] + torch.rand(1, generator=gen) * (scale_range[1] - scale_range[0]))
    c = torch.tensor([s / 2, s / 2])
    R = torch.tensor([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], dtype=torch.float32) * sc
    dst = (dst - c) @ R.T + c
    return get_perspective_transform(src[None], dst[None])[0]


# --------------------------------------------------------------------------- #
# FlatNet (from flatnet_experiments), for building training pairs
# --------------------------------------------------------------------------- #
def flatnet_modules(flatnet_dir: Path):
    flatnet_dir = Path(flatnet_dir).resolve()
    if not (flatnet_dir / "common.py").exists():
        sys.exit(f"flatnet_experiments not found at {flatnet_dir} (set --flatnet_dir)")
    if str(flatnet_dir) not in sys.path:
        sys.path.insert(0, str(flatnet_dir))
    import common  # noqa: E402
    import train  # noqa: E402
    return common, train


def atomic_save(obj, path: Path):
    """torch.save to a temp file, then rename: an interrupted save never leaves a broken file."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)
