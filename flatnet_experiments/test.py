"""
Test a FlatNet-Gen checkpoint.

Which weights:
  --dataset NAME     the model you trained with train.py on datasets/NAME (default)
  --ckpt_dir DIR     any folder with model_latest.pth + FFT_latest.pth (e.g. the authors' weights)

What to run (combine freely; default --real):
  --image PHOTO      simulate a PhlatCam measurement of your photo and reconstruct it
  --random K         K random validation pairs from the dataset
  --val N            score N validation images (0 = all) -> mean PSNR / SSIM
  --real             the real PhlatCam capture shipped with the repo

Usage:
  python test.py --dataset mirflickr_10k --image my_photo.jpg
  python test.py --dataset mirflickr_10k --random 4 --val 0 --real
  python test.py --ckpt_dir flatnet/ckpts_phase_mask_Feb_2020_size_384/ours-fft-1280-1408-learn-1280-1408-meas-1280-1408 --real
Notebook:
  import test; test.main(["--dataset", "mirflickr_10k", "--image", "my_photo.jpg"])
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from train import ckpt_dir as trained_ckpt_dir  # noqa: E402


def scores(gt_rgb, rec_rgb):
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    try:
        ssim = structural_similarity(gt_rgb, rec_rgb, channel_axis=2, data_range=1.0)
    except TypeError:  # scikit-image < 0.19
        ssim = structural_similarity(gt_rgb, rec_rgb, multichannel=True, data_range=1.0)
    return float(peak_signal_noise_ratio(gt_rgb, rec_rgb, data_range=1.0)), float(ssim)


def figure(rows, out_png, title):
    """rows: list of [(title, rgb_image), ...]"""
    n, m = len(rows), max(len(r) for r in rows)
    fig, ax = plt.subplots(n, m, figsize=(4.0 * m, 4.0 * n), squeeze=False)
    for i, row in enumerate(rows):
        for j in range(m):
            ax[i, j].axis("off")
            if j < len(row):
                ax[i, j].imshow(row[j][1])
                ax[i, j].set_title(row[j][0], fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    print(f"[saved] {out_png}")
    plt.show()


def bgr2rgb01(img):
    return img[:, :, ::-1].astype(np.float32) / 255.0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="mirflickr_10k")
    p.add_argument("--datasets", type=Path, default=C.HERE / "datasets")
    p.add_argument("--runs", type=Path, default=C.HERE / "runs")
    p.add_argument("--ckpt_dir", type=Path, default=None, help="Use these weights instead of the trained ones")
    p.add_argument("--repo", type=Path, default=C.DEFAULT_REPO)
    p.add_argument("--image", type=Path, nargs="*", default=[], help="One or more of your photos")
    p.add_argument("--fit", choices=["resize", "crop"], default="crop", help="How to make the photo 384x384")
    p.add_argument("--random", type=int, default=0, help="Show K random validation pairs")
    p.add_argument("--val", type=int, default=None, help="Score N validation images (0 = all)")
    p.add_argument("--real", action="store_true", help="Reconstruct the repo's real PhlatCam capture")
    p.add_argument("--device", default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--seed", type=int, default=None)
    a, _ = p.parse_known_args(argv)

    import torch

    device = a.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    repo = C.ensure_repo(a.repo)
    ds = (a.datasets / a.dataset).resolve()
    ck = a.ckpt_dir.resolve() if a.ckpt_dir else trained_ckpt_dir(a.runs, a.dataset)
    tag = ck.name if a.ckpt_dir else a.dataset
    out = (a.out or C.HERE / "results" / tag).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not (a.image or a.random or a.val is not None or a.real):
        a.real = True

    print(f"weights: {ck}")
    args, G, FFT = C.load_model(repo, ck, device)
    run = lambda raw: C.reconstruct(args, G, FFT, C.raw_to_input(raw), device)
    rng = np.random.default_rng(a.seed)
    results = {}

    # ---- your photos ---- #
    if a.image:
        info = json.loads((ds / "info.json").read_text()) if (ds / "info.json").exists() else {}
        sensor = C.Sensor(**info.get("sensor", {}))
        sim = C.PhlatCamSimulator(C.load_psf(repo), sensor)
        rows = []
        for img_path in a.image:
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None:
                sys.exit(f"Could not read {img_path}")
            scene = C.scene_from_image(img, fit=a.fit)
            raw = sim.simulate(scene, rng)
            cv2.imwrite(str(out / f"{Path(img_path).stem}_measurement.png"), raw)
            rec, s1 = run(raw)
            gt = bgr2rgb01(scene)
            ps, ss = scores(gt, rec)
            cv2.imwrite(str(out / f"{Path(img_path).stem}_flatnet.png"), (rec[:, :, ::-1] * 255).round().astype(np.uint8))
            print(f"{Path(img_path).name}: PSNR {ps:.2f} dB, SSIM {ss:.3f}")
            results[str(img_path)] = {"psnr": ps, "ssim": ss}
            rows.append([(f"{Path(img_path).name} (scene)", gt), ("Simulated measurement", C.raw_preview(raw)),
                         ("Stage 1 (learned Wiener)", s1), (f"FlatNet  {ps:.1f} dB / {ss:.2f}", rec)])
        figure(rows, out / "my_images.png", f"weights: {tag}")

    # ---- validation pairs ---- #
    if a.random or a.val is not None:
        src = (ds / "text_files" / "val_source.txt").read_text().split()
        tgt = (ds / "text_files" / "val_target.txt").read_text().split()

        def pair(i):
            raw = cv2.imread(str(ds / src[i]), -1)
            gt = bgr2rgb01(cv2.imread(str(ds / tgt[i])))
            rec, s1 = run(raw)
            return raw, gt, rec, s1

        if a.random:
            rows = []
            for i in rng.choice(len(src), size=min(a.random, len(src)), replace=False):
                raw, gt, rec, s1 = pair(int(i))
                ps, ss = scores(gt, rec)
                rows.append([(f"Ground truth #{i}", gt), ("Measurement", C.raw_preview(raw)),
                             ("Stage 1", s1), (f"FlatNet  {ps:.1f} dB / {ss:.2f}", rec)])
            figure(rows, out / "random_val.png", f"weights: {tag} | random validation pairs")

        if a.val is not None:
            n = len(src) if a.val == 0 else min(a.val, len(src))
            ps_all, ss_all = [], []
            for i in range(n):
                _, gt, rec, _ = pair(i)
                ps, ss = scores(gt, rec)
                ps_all.append(ps)
                ss_all.append(ss)
                print(f"\r  val {i + 1}/{n}: PSNR {np.mean(ps_all):.2f} dB, SSIM {np.mean(ss_all):.3f}", end="")
            print()
            results["val"] = {"n": n, "psnr_mean": float(np.mean(ps_all)), "psnr_std": float(np.std(ps_all)),
                              "ssim_mean": float(np.mean(ss_all)), "ssim_std": float(np.std(ss_all))}
            print(f"Validation ({n} images): PSNR {np.mean(ps_all):.2f} ± {np.std(ps_all):.2f} dB, "
                  f"SSIM {np.mean(ss_all):.3f} ± {np.std(ss_all):.3f}")

    # ---- real capture ---- #
    if a.real:
        raw = cv2.imread(str(repo / "data" / "phase_images" / "n02165456_10030.png"), -1)
        rec, s1 = run(raw)
        cv2.imwrite(str(out / "real_capture_flatnet.png"), (rec[:, :, ::-1] * 255).round().astype(np.uint8))
        figure([[("Real PhlatCam capture", C.raw_preview(raw)), ("Stage 1", s1), ("FlatNet", rec)]],
               out / "real_capture.png", f"weights: {tag} | real capture (no ground truth)")

    if results:
        (out / "metrics.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    main()
