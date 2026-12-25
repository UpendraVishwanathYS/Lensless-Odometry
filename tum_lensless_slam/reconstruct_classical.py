"""
Classical lensless reconstruction of the simulated TUM measurements: Wiener and ADMM-TV.

Forward model (identical to the simulator in flatnet_experiments/common.py):
    y = C ( h * x ) + n
x: 384x384 scene (linear RGB), h: full PhlatCam PSF (1518x2012), *: linear convolution,
C: crop to the 1280x1408 sensor window. Per colour channel.

Methods (--methods):
  wiener  closed form on the sensor window:  X = conj(K) Y / (|K|^2 + reg max|K|^2),
          K = FFT of the window-cropped PSF. Ignores the crop (treats convolution as circular),
          which is what FlatNet's first stage is initialised with.
  admm    ADMM with total variation (Antipa et al., DiffuserCam, Optica 2018):
            min_x  1/2 || y - C H x ||^2 + tau || grad x ||_1   s.t.  x >= 0,  x = 0 outside the scene
          Models the crop exactly and uses the known scene region. All updates are closed form
          (FFTs and element-wise operations); runs on the GPU.

Output: tum_data/<seq>/<method>/rgb/*.png + rgb.txt + groundtruth.txt (TUM layout, 384x384, sRGB),
so the odometry runs on them directly:
    python lensless_slam.py --variants reconstructed wiener admm --frontends orb sift superpoint

Usage:
  python reconstruct_classical.py --sequences fr1_xyz fr1_desk --methods wiener admm --device cuda:0
  python reconstruct_classical.py --sequences fr1_xyz --test_frame 100 --device cuda:0   # one frame, figure
  python reconstruct_classical.py --sequences fr1_xyz --tune --device cuda:0             # pick parameters
"""

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DEFAULT_PSF = HERE.parent / "flatnet_experiments" / "flatnet" / "data" / "phase_psf" / "psf.npy"
SCENE = 384
PSF_CENTRE = (808, 965)  # sensor-window centre in psf.npy (FlatNet config)
WINDOW = (1280, 1408)


# --------------------------------------------------------------------------- #
# Measurement / image conversion
# --------------------------------------------------------------------------- #
def raw_to_rgb(raw: np.ndarray) -> np.ndarray:
    """12-bit Bayer (R Gr / Gb B) -> (3, 1280, 1408) linear RGB in [0, 1]. Accepts window or full frame."""
    r = raw.astype(np.float32) / 4096.0
    rgb = np.stack([r[0::2, 0::2], 0.5 * (r[0::2, 1::2] + r[1::2, 0::2]), r[1::2, 1::2]])
    if rgb.shape[1:] != WINDOW:
        r0, c0 = PSF_CENTRE[0] - WINDOW[0] // 2, PSF_CENTRE[1] - WINDOW[1] // 2
        rgb = rgb[:, r0:r0 + WINDOW[0], c0:c0 + WINDOW[1]]
    return rgb


def to_srgb_u8(x: torch.Tensor, pct: float = 99.5) -> np.ndarray:
    """(3, H, W) linear -> uint8 BGR: clip negatives, scale by a high percentile, sRGB gamma."""
    x = x.clamp_min(0)
    s = torch.quantile(x.flatten()[::7], pct / 100).clamp_min(1e-8)
    x = (x / s).clamp(0, 1)
    x = torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp_min(1e-8) ** (1 / 2.4) - 0.055)
    return (x.permute(1, 2, 0).cpu().numpy()[:, :, ::-1] * 255).round().astype(np.uint8)


def srgb_u8_to_linear(img_bgr: np.ndarray) -> np.ndarray:
    x = img_bgr[:, :, ::-1].astype(np.float32) / 255
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


# --------------------------------------------------------------------------- #
# Operators
# --------------------------------------------------------------------------- #
def _ceil(n, m=16):
    return int(math.ceil(n / m) * m)


class LenslessModel:
    """Exact forward model on a zero-padded grid big enough for linear convolution."""

    def __init__(self, psf: np.ndarray, device: str):
        self.dev = device
        ph, pw = psf.shape
        self.G = (_ceil(ph + SCENE - 1), _ceil(pw + SCENE - 1))
        psf = torch.tensor(np.clip(psf, 0, None), dtype=torch.float32)
        self.psf_scale = float(psf.sum())
        P = torch.zeros(self.G)
        P[:ph, :pw] = psf / self.psf_scale
        self.Hf = torch.fft.rfft2(P.to(device))  # unit DC gain (forward model / tests)
        # ADMM uses the LenslessPiCam scaling: PSF normalised by its L2 norm, data by its maximum
        self.Hf_admm = torch.fft.rfft2((P / P.norm()).to(device))
        # window position in the 'full' convolution output (scene at [0, SCENE) x [0, SCENE))
        self.r0 = SCENE // 2 + PSF_CENTRE[0] - WINDOW[0] // 2
        self.c0 = SCENE // 2 + PSF_CENTRE[1] - WINDOW[1] // 2
        self.support = torch.zeros(self.G, device=device)
        self.support[:SCENE, :SCENE] = 1
        self.crop_mask = torch.zeros(self.G, device=device)
        self.crop_mask[self.r0:self.r0 + WINDOW[0], self.c0:self.c0 + WINDOW[1]] = 1
        # window-cropped PSF for Wiener (point at window centre -> PSF as stored)
        rw, cw = PSF_CENTRE[0] - WINDOW[0] // 2, PSF_CENTRE[1] - WINDOW[1] // 2
        pc = psf[rw:rw + WINDOW[0], cw:cw + WINDOW[1]]
        self.Kf = torch.fft.rfft2(torch.fft.ifftshift(pc / pc.sum()).to(device))

    def H(self, x):
        return torch.fft.irfft2(torch.fft.rfft2(x) * self.Hf, s=self.G)

    def HT(self, v):
        return torch.fft.irfft2(torch.fft.rfft2(v) * self.Hf.conj(), s=self.G)

    def Ha(self, x):
        return torch.fft.irfft2(torch.fft.rfft2(x) * self.Hf_admm, s=self.G)

    def HaT(self, v):
        return torch.fft.irfft2(torch.fft.rfft2(v) * self.Hf_admm.conj(), s=self.G)

    def C(self, v):
        return v[..., self.r0:self.r0 + WINDOW[0], self.c0:self.c0 + WINDOW[1]]

    def CT(self, y):
        v = torch.zeros(*y.shape[:-2], *self.G, device=y.device)
        v[..., self.r0:self.r0 + WINDOW[0], self.c0:self.c0 + WINDOW[1]] = y
        return v

    def forward(self, scene):
        """(3, 384, 384) -> (3, 1280, 1408), up to the PSF's total gain."""
        x = torch.zeros(scene.shape[0], *self.G, device=scene.device)
        x[:, :SCENE, :SCENE] = scene
        return self.C(self.H(x))

    def crop_scene(self, x):
        return x[..., :SCENE, :SCENE]


# --------------------------------------------------------------------------- #
# Reconstruction
# --------------------------------------------------------------------------- #
@torch.no_grad()
def wiener(model: LenslessModel, y: torch.Tensor, reg: float) -> torch.Tensor:
    K = model.Kf
    X = torch.fft.rfft2(y) * K.conj() / (K.abs() ** 2 + reg * K.abs().max() ** 2)
    x = torch.fft.irfft2(X, s=WINDOW)
    h0, w0 = WINDOW[0] // 2 - SCENE // 2, WINDOW[1] // 2 - SCENE // 2
    return x[:, h0:h0 + SCENE, w0:w0 + SCENE]


def _grad(x):
    return torch.stack([torch.roll(x, -1, -2) - x, torch.roll(x, -1, -1) - x])


def _grad_T(u):
    return (torch.roll(u[0], 1, -2) - u[0]) + (torch.roll(u[1], 1, -1) - u[1])


@torch.no_grad()
def admm_tv(model: LenslessModel, y: torch.Tensor, iters: int = 100, tau: float = 1e-6, mu1: float = 1e-6,
            mu2: float = 1e-5, mu3: float = 4e-5, support: bool = True) -> torch.Tensor:
    """
    ADMM-TV for y = C H x (Antipa et al. 2018 splitting: v = Hx, u = grad x, w = x).
    Scaling and default parameters follow LenslessPiCam's ADMM (PSF / ||PSF||_2, data / max).
    Returns the scene region (3, 384, 384), linear, up to a global scale.
    """
    dev = y.device
    y = y / y.max().clamp_min(1e-12)
    Ch, (Gh, Gw) = y.shape[0], model.G
    CTy = model.CT(y)
    v_den = 1.0 / (model.crop_mask + mu1)
    fy = torch.fft.fftfreq(Gh, device=dev)[:, None]
    fx = torch.fft.rfftfreq(Gw, device=dev)[None, :]
    lap = (4 - 2 * torch.cos(2 * math.pi * fy) - 2 * torch.cos(2 * math.pi * fx))  # |grad|^2 in Fourier
    R_inv = 1.0 / (mu1 * model.Hf_admm.abs() ** 2 + mu2 * lap + mu3)
    mask = model.support if support else 1.0

    x = torch.zeros(Ch, Gh, Gw, device=dev)
    Hx, Dx = model.Ha(x), _grad(x)
    xi, eta, rho = torch.zeros_like(x), torch.zeros_like(Dx), torch.zeros_like(x)
    for _ in range(iters):
        z = Dx + eta / mu2
        u = torch.sign(z) * (z.abs() - tau / mu2).clamp_min(0)  # soft threshold (TV prox)
        v = v_den * (xi + mu1 * Hx + CTy)  # data term, exact crop
        w = (rho / mu3 + x).clamp_min(0) * mask  # non-negativity + scene support
        rhs = (mu3 * w - rho) + _grad_T(mu2 * u - eta) + model.HaT(mu1 * v - xi)
        x = torch.fft.irfft2(torch.fft.rfft2(rhs) * R_inv, s=model.G)
        Hx, Dx = model.Ha(x), _grad(x)
        xi = xi + mu1 * (Hx - v)
        eta = eta + mu2 * (Dx - u)
        rho = rho + mu3 * (x - w)
    return model.crop_scene(x * mask)


def reconstruct(model, y, method, a):
    if method == "wiener":
        return wiener(model, y, a.wiener_reg)
    if method == "admm":
        return admm_tv(model, y, a.admm_iters, a.tau, a.mu1, a.mu2, a.mu3, not a.no_support)
    raise ValueError(method)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def read_list(path):
    return [l.split()[:2] for l in open(path) if l.strip() and not l.startswith("#")]


def psnr(a_u8, b_u8):
    from skimage.metrics import peak_signal_noise_ratio

    return float(peak_signal_noise_ratio(a_u8, b_u8, data_range=255))


def load_y(meas_path, dev):
    raw = cv2.imread(str(meas_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(meas_path)
    return torch.from_numpy(raw_to_rgb(raw)).to(dev)


def tune(model, seq_root, rows, a):
    """Grid search on a few frames against the original frames (calibration; report it as such)."""
    frames = [rows[i] for i in np.linspace(0, len(rows) - 1, a.tune_frames).astype(int)]
    data = [(load_y(seq_root / "lensless" / r, a.device),
             cv2.imread(str(seq_root / "original" / "rgb" / Path(r).name))) for _, r in frames]
    print("Wiener reg:")
    best_w = max(((reg, np.mean([psnr(o, to_srgb_u8(wiener(model, y, reg))) for y, o in data]))
                  for reg in [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4]), key=lambda t: t[1])
    print(f"  best reg {best_w[0]:g}: PSNR {best_w[1]:.2f} dB")
    print("ADMM tau (TV weight):")
    best_a = max(((tau, np.mean([psnr(o, to_srgb_u8(admm_tv(model, y, a.admm_iters, tau, a.mu1, a.mu2, a.mu3)))
                                 for y, o in data])) for tau in [1e-7, 3e-7, 1e-6, 3e-6, 1e-5]), key=lambda t: t[1])
    print(f"  best tau {best_a[0]:g}: PSNR {best_a[1]:.2f} dB")
    print(f"Use: --wiener_reg {best_w[0]:g} --tau {best_a[0]:g}")


def test_frame(model, seq_root, rows, a, out_png):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ts, rel = rows[a.test_frame]
    name = Path(rel).name
    y = load_y(seq_root / "lensless" / rel, a.device)
    panels = []
    orig = cv2.imread(str(seq_root / "original" / "rgb" / name))
    if orig is not None:
        panels.append(("Original", orig, None))
    yv = y / y.max()
    panels.append(("Measurement", (yv.permute(1, 2, 0).cpu().numpy()[:, :, ::-1] * 255).astype(np.uint8), None))
    for m in a.methods:
        t0 = time.time()
        img = to_srgb_u8(reconstruct(model, y, m, a))
        if a.device.startswith("cuda"):
            torch.cuda.synchronize()
        panels.append((f"{m} ({time.time() - t0:.1f}s)", img, psnr(orig, img) if orig is not None else None))
    fl = seq_root / "reconstructed" / "rgb" / name
    if fl.exists():
        img = cv2.imread(str(fl))
        panels.append(("FlatNet", img, psnr(orig, img) if orig is not None else None))
    fig, ax = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.9))
    for axi, (t, im, p) in zip(ax, panels):
        axi.imshow(im[:, :, ::-1])
        axi.set_title(t + (f"\nPSNR {p:.1f} dB" if p is not None else ""), fontsize=9)
        axi.axis("off")
    fig.suptitle(f"{seq_root.name}, frame {a.test_frame}")
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    print(f"[saved] {out_png}")


# --------------------------------------------------------------------------- #
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sequences", nargs="+", default=["fr1_xyz", "fr1_desk"])
    p.add_argument("--methods", nargs="+", default=["wiener", "admm"], choices=["wiener", "admm"])
    p.add_argument("--data_root", type=Path, default=HERE / "tum_data")
    p.add_argument("--psf", type=Path, default=DEFAULT_PSF, help="psf.npy from the FlatNet repo")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--wiener_reg", type=float, default=1e-5, help="Wiener regulariser (relative to max |K|^2)")
    p.add_argument("--admm_iters", type=int, default=50, help="converged by ~50 on simulated data")
    p.add_argument("--tau", type=float, default=1e-6, help="TV weight (tuned on simulated PhlatCam data)")
    p.add_argument("--mu1", type=float, default=1e-6, help="ADMM penalty for v = Hx (LenslessPiCam default)")
    p.add_argument("--mu2", type=float, default=1e-5, help="ADMM penalty for u = grad x")
    p.add_argument("--mu3", type=float, default=4e-5, help="ADMM penalty for w = x")
    p.add_argument("--no_support", action="store_true", help="don't constrain x to the 384x384 scene region")
    p.add_argument("--test_frame", type=int, default=None, help="only reconstruct this frame and save a figure")
    p.add_argument("--tune", action="store_true", help="grid-search wiener_reg and tau on a few frames")
    p.add_argument("--tune_frames", type=int, default=3)
    a, _ = p.parse_known_args(argv)

    if not a.psf.exists():
        sys.exit(f"PSF not found: {a.psf} (set --psf)")
    model = LenslessModel(np.load(a.psf).astype(np.float32), a.device)
    print(f"PSF {a.psf} | grid {model.G} | device {a.device}")

    for seq in a.sequences:
        root = a.data_root / seq
        if not (root / "lensless" / "meas.txt").exists():
            sys.exit(f"{root}/lensless missing. Run make_tum_dataset.py first.")
        rows = read_list(root / "lensless" / "meas.txt")
        if a.tune:
            tune(model, root, rows, a)
            continue
        if a.test_frame is not None:
            test_frame(model, root, rows, a, root / f"classical_frame{a.test_frame}.png")
            continue
        for m in a.methods:
            out = root / m / "rgb"
            out.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            for k, (ts, rel) in enumerate(rows):
                dst = out / Path(rel).name
                if not dst.exists():
                    cv2.imwrite(str(dst), to_srgb_u8(reconstruct(model, load_y(root / "lensless" / rel, a.device), m, a)))
                print(f"\r  {seq} / {m}: {k + 1}/{len(rows)}  ({time.time() - t0:.0f}s)", end="", flush=True)
            print()
            with open(root / m / "rgb.txt", "w") as f:
                f.write(f"# {m} reconstructions of simulated PhlatCam measurements\n# timestamp filename\n")
                f.writelines(f"{ts} rgb/{Path(rel).name}\n" for ts, rel in rows)
            shutil.copy(root / "lensless" / "groundtruth.txt", root / m / "groundtruth.txt")
            params = {"wiener": {"reg": a.wiener_reg},
                      "admm": {"iters": a.admm_iters, "tau": a.tau, "mu1": a.mu1, "mu2": a.mu2, "mu3": a.mu3,
                               "support": not a.no_support}}[m]
            (root / m / "params.json").write_text(json.dumps(params, indent=2))
            print(f"  -> {root / m}")


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    main()
