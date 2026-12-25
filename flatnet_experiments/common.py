"""
Shared code for training / testing FlatNet-Gen on simulated PhlatCam measurements.

Everything follows the repo's default config `ours_meas_1280_1408` (branch flatnet-gen):
  * PSF: data/phase_psf/psf.npy, 1518 x 2012 (half-res Bayer grid), max 1
  * sensor window: 1280 x 1408 centred at (808, 965)   -> psf_crop_size_*, psf_centre_*
  * scene / reconstruction: 384 x 384                   -> image_height, image_width
  * raw format: 12-bit Bayer PNG, R Gr / Gb B, divided by 4096 in the loader

The simulator puts the scene centre on the sensor-window centre, so a point at the scene
centre produces exactly psf.npy. This is the convention the FFT layer's Wiener filter assumes.
The same simulator is used later for the synthetic TUM dataset.
"""

from __future__ import annotations

import collections
import collections.abc
import os
import subprocess
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_REPO = HERE / "flatnet"
FLATNET_GIT = "https://github.com/siddiquesalman/flatnet.git"
FLATNET_BRANCH = "flatnet-gen"
BASE_CONFIG = "ours_meas_1280_1408"  # the repo's main FlatNet-Gen config

PSF_CENTRE = (808, 965)
WINDOW = (1280, 1408)
SCENE = 384
RAW_SCALE = 4096.0


# --------------------------------------------------------------------------- #
# Compatibility: the repo targets Python 3.7 / PyTorch 1.6
# --------------------------------------------------------------------------- #
def apply_compat():
    """Call before importing anything from the FlatNet repo."""
    import torch

    if not hasattr(torch, "rfft"):  # removed in PyTorch 1.8; same semantics re-created
        def _rfft(x, signal_ndim, normalized=False, onesided=True):
            dims = tuple(range(-signal_ndim, 0))
            return torch.view_as_real(torch.fft.fftn(x, dim=dims, norm="ortho" if normalized else "backward"))

        def _irfft(X, signal_ndim, normalized=False, onesided=True, signal_sizes=None):
            dims = tuple(range(-signal_ndim, 0))
            X = torch.view_as_complex(X.contiguous())
            return torch.fft.ifftn(X, dim=dims, norm="ortho" if normalized else "backward").real

        torch.rfft, torch.irfft = _rfft, _irfft

    for n in ("Mapping", "MutableMapping", "Sequence", "Iterable"):  # moved in Python 3.10
        if not hasattr(collections, n):
            setattr(collections, n, getattr(collections.abc, n))

    try:  # needs a C compiler + Python headers; a pure-Python stand-in works the same here
        import recordclass  # noqa: F401
    except ImportError:
        def _recordclass(typename, field_names):
            field_names = list(field_names)

            def __init__(self, *a, **k):
                for f, v in zip(field_names, a):
                    setattr(self, f, v)
                for f, v in k.items():
                    setattr(self, f, v)

            return type(typename, (object,), {"__init__": __init__, "_fields": tuple(field_names)})

        m = types.ModuleType("recordclass")
        m.recordclass = _recordclass
        sys.modules["recordclass"] = m


# --------------------------------------------------------------------------- #
# Repo
# --------------------------------------------------------------------------- #
def ensure_repo(repo: Path = DEFAULT_REPO) -> Path:
    repo = Path(repo)
    if not (repo / "train.py").exists():
        subprocess.run(["git", "clone", "--single-branch", "--branch", FLATNET_BRANCH, FLATNET_GIT, str(repo)],
                       check=True)
    return repo.resolve()


def psf_path(repo: Path = DEFAULT_REPO) -> Path:
    return Path(repo) / "data" / "phase_psf" / "psf.npy"


def load_psf(repo: Path = DEFAULT_REPO) -> np.ndarray:
    return np.clip(np.load(psf_path(repo)).astype(np.float32), 0, None)


# --------------------------------------------------------------------------- #
# Simulator
# --------------------------------------------------------------------------- #
@dataclass
class Sensor:
    peak_dn: float = 900.0  # brightest pixel (12-bit DN); the repo's real capture peaks at ~909
    peak_jitter: float = 0.0  # +- fraction of random exposure variation per image
    full_well: float = 8000.0  # electrons at 4095 DN: sets the shot-noise level
    read_noise: float = 3.0  # electrons


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def scene_from_image(img_bgr: np.ndarray, size: int = SCENE, fit: str = "resize") -> np.ndarray:
    """
    Image -> size x size uint8 BGR scene.
      resize: squash to a square, which is what the repo's loader does to its ImageNet targets
      crop:   centre square crop, then resize (keeps proportions)
    """
    import cv2

    if fit == "crop":
        h, w = img_bgr.shape[:2]
        s = min(h, w)
        img_bgr = img_bgr[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    return cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_AREA)


class PhlatCamSimulator:
    """
    y = window( PSF * x ) + noise, single depth plane, in linear light.
    Output: raw Bayer uint16 of the 1280 x 1408 sensor window -> 2560 x 2816 pixels.
    """

    def __init__(self, psf: np.ndarray, sensor: Sensor = Sensor(), scene: int = SCENE):
        from scipy import fft as sfft

        self.sfft = sfft
        self.psf, self.sensor, self.scene = psf.astype(np.float32), sensor, scene
        ph, pw = psf.shape
        self.shape = tuple(sfft.next_fast_len(n, real=True) for n in (ph + scene - 1, pw + scene - 1))
        self.psf_f = sfft.rfft2(self.psf, s=self.shape, workers=-1)

    def clean(self, scene_lin: np.ndarray) -> np.ndarray:
        """(S, S, 3) linear RGB -> (1280, 1408, 3) noiseless sensor-window measurement."""
        s = self.scene
        x = np.moveaxis(scene_lin.astype(np.float32), -1, 0)
        y = self.sfft.irfft2(self.sfft.rfft2(x, s=self.shape, workers=-1) * self.psf_f[None], s=self.shape,
                             workers=-1)
        ph, pw = self.psf.shape
        y = np.moveaxis(y[:, s // 2:s // 2 + ph, s // 2:s // 2 + pw], 0, -1)  # 'same', centre -> PSF as-is
        r0, c0 = PSF_CENTRE[0] - WINDOW[0] // 2, PSF_CENTRE[1] - WINDOW[1] // 2
        return np.clip(y[r0:r0 + WINDOW[0], c0:c0 + WINDOW[1]], 0, None)

    def noisy_dn(self, y: np.ndarray, rng) -> np.ndarray:
        s = self.sensor
        peak = s.peak_dn * (1 + s.peak_jitter * rng.uniform(-1, 1))
        e_per_dn = s.full_well / 4095.0
        y = y / (y.max() + 1e-12) * peak
        e = rng.poisson(np.clip(y * e_per_dn, 0, None)).astype(np.float32)
        e += rng.normal(0, s.read_noise, e.shape).astype(np.float32)
        return np.clip(np.round(e / e_per_dn), 0, 4095)

    def simulate(self, scene_bgr_u8: np.ndarray, rng) -> np.ndarray:
        """uint8 BGR scene (S x S) -> raw Bayer uint16 (2560 x 2816)."""
        rgb = scene_bgr_u8[:, :, ::-1].astype(np.float32) / 255.0
        return mosaic(self.noisy_dn(self.clean(srgb_to_linear(rgb)), rng))


def mosaic(img_rgb: np.ndarray) -> np.ndarray:
    h, w, _ = img_rgb.shape
    raw = np.zeros((2 * h, 2 * w), np.uint16)
    raw[0::2, 0::2], raw[0::2, 1::2] = img_rgb[..., 0], img_rgb[..., 1]
    raw[1::2, 0::2], raw[1::2, 1::2] = img_rgb[..., 1], img_rgb[..., 2]
    return raw


def raw_to_input(raw: np.ndarray):
    """
    Raw Bayer -> network input (4, 1280, 1408) in [-1, 1], identical to the repo loader for this config.
    Accepts a full-frame capture (3036 x 4024, cropped at (808, 965)) or a sensor-window file (2560 x 2816).
    """
    import torch

    r = raw.astype(np.float64) / RAW_SCALE
    img = np.stack([r[0::2, 0::2], r[0::2, 1::2], r[1::2, 0::2], r[1::2, 1::2]], -1)
    if img.shape[:2] != WINDOW:
        r0, c0 = PSF_CENTRE[0] - WINDOW[0] // 2, PSF_CENTRE[1] - WINDOW[1] // 2
        img = img[r0:r0 + WINDOW[0], c0:c0 + WINDOW[1]]
    return torch.tensor((img - 0.5) * 2).permute(2, 0, 1).float()


def raw_preview(raw: np.ndarray) -> np.ndarray:
    rgb = np.stack([raw[0::2, 0::2], 0.5 * (raw[0::2, 1::2] + raw[1::2, 0::2]), raw[1::2, 1::2]], -1).astype(
        np.float32)
    return rgb / max(rgb.max(), 1)


# --------------------------------------------------------------------------- #
# Repo config + model
# --------------------------------------------------------------------------- #
def repo_args(repo: Path, named_config: str = BASE_CONFIG, updates: dict | None = None):
    """The repo's sacred config as an object (works in scripts and notebooks)."""
    repo = Path(repo).resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    apply_compat()
    cwd = os.getcwd()
    os.chdir(repo)
    try:
        from config import initialise
        from sacred import Experiment
        from utils.tupperware import tupperware

        ex = initialise(Experiment("flatnet_experiments", save_git_info=False, interactive=True))
        cfg = {}

        @ex.main
        def _capture(_config):
            cfg.update(_config)

        ex.run(named_configs=[named_config], config_updates=updates or {}, options={"--loglevel": "ERROR"})
        return tupperware(cfg)
    finally:
        os.chdir(cwd)


def torch_load(path):
    """torch.load that works on old (<1.13, no weights_only) and new PyTorch."""
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def checkpoint_intact(path: Path) -> bool:
    """False for a half-written / truncated PyTorch zip checkpoint (e.g. read while training saves)."""
    import zipfile

    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return False
    with open(path, "rb") as f:
        is_zip_format = f.read(2) == b"PK"
    return zipfile.is_zipfile(path) if is_zip_format else True  # legacy (pre-1.6) format: can't check cheaply


def find_checkpoints(ckpt_dir: Path):
    """First intact pair of (model_latest + FFT_latest) or (model + FFT)."""
    ckpt_dir = Path(ckpt_dir)
    for g, f in [("model_latest.pth", "FFT_latest.pth"), ("model.pth", "FFT.pth")]:
        if (ckpt_dir / g).exists() and (ckpt_dir / f).exists():
            bad = [n for n in (g, f) if not checkpoint_intact(ckpt_dir / n)]
            if not bad:
                return ckpt_dir / g, ckpt_dir / f
            print(f"[weights] {', '.join(bad)} incomplete (still being saved, or a save was interrupted); "
                  f"trying the next checkpoint pair")
    raise FileNotFoundError(f"No intact model_latest.pth + FFT_latest.pth (or model.pth + FFT.pth) in {ckpt_dir}")


def load_model(repo: Path, ckpt_dir: Path, device: str):
    """Build FlatNet-Gen from the repo, load and verify weights. Returns (args, G, FFT)."""
    import torch
    import torch.nn as nn

    args = repo_args(repo, BASE_CONFIG, {"device": device})
    cwd = os.getcwd()
    os.chdir(repo)
    try:
        from models import get_model
        from utils.model_serialization import load_state_dict

        G, FFT, _ = get_model.model(args)
    finally:
        os.chdir(cwd)

    g_path, f_path = find_checkpoints(ckpt_dir)
    for label, module, path in [("U-Net", G, g_path), ("FFT layer", FFT, f_path)]:
        ck = torch_load(path)
        sd = {k[7:] if k.startswith("module.") else k: v for k, v in ck["state_dict"].items()}
        want = module.state_dict()
        matched = sum(any(k.endswith(s) and tuple(v.shape) == tuple(want[k].shape) for s, v in sd.items())
                      for k in want)
        print(f"[weights] {label:9s} {path.name:18s} epoch {ck.get('epoch', '?')}, {matched}/{len(want)} tensors")
        if matched < len(want):
            raise RuntimeError(f"{path} does not match the model ({matched}/{len(want)} tensors)")
        load_state_dict(module, sd)

    gn = [m.weight.detach() for m in G.modules() if isinstance(m, nn.GroupNorm)]
    moved = sum(float((w - 1).abs().max()) > 1e-3 for w in gn)
    if moved < 0.8 * len(gn):
        print(f"[weights] WARNING: {len(gn) - moved}/{len(gn)} norm layers are still at their initial values; "
              f"this U-Net looks untrained.")
    return args, G.to(device).eval(), FFT.to(device).eval()


def reconstruct(args, G, FFT, net_input, device):
    """Network input (4, 1280, 1408) -> (output RGB [0,1] 384x384x3, stage-1 RGB [0,1])."""
    import torch
    import torch.nn.functional as F
    from utils.ops import rggb_2_rgb, unpixel_shuffle

    with torch.no_grad():
        fft_out = FFT(net_input.unsqueeze(0).to(device))
        out = F.pixel_shuffle(G(unpixel_shuffle(fft_out, args.pixelshuffle_ratio)), args.pixelshuffle_ratio)
    rec = out[0].mul(0.5).add(0.5).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    s1 = rggb_2_rgb(fft_out[0]).permute(1, 2, 0).cpu().numpy()
    s1 = (s1 - s1.min()) / (s1.max() - s1.min() + 1e-8)
    return rec, s1
