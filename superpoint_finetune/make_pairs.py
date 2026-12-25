"""
Build pixel-aligned (original, FlatNet reconstruction) pairs for fine-tuning SuperPoint.

Source 1 (default): MIRFLICKR images that FlatNet was NOT trained on. The photos are found
    automatically (recorded folder, then a search of the project folders, then mirflickr25k.zip,
    then a ~3 GB download); --image_dir overrides this.
    FlatNet reconstructs its own training images better than new ones, so using them would make
    the reconstructions look easier than the TUM frames the odometry will see. Each image goes
    through the same simulator (PSF, sensor noise) as the FlatNet training set, then your FlatNet.
    Measurements are simulated in memory; only the 384x384 original + reconstruction are saved.

Source 2 (optional): TUM sequences already built by tum_lensless_slam/make_tum_dataset.py
    (original/ + reconstructed/). Adds real indoor scenes. Never include the sequences you
    evaluate the odometry on.

Output:
  data/<name>/orig/*.png, data/<name>/recon/*.png
  data/<name>/pairs_train.txt, pairs_val.txt     original<TAB>reconstruction, absolute paths
  data/<name>/info.json

Usage:
  python make_pairs.py --name mirflickr_unseen --n_train 5000 --n_val 200 --device cuda:0
  python make_pairs.py --name mirflickr_tum --tum_sequences fr2_desk fr3_long_office_household --device cuda:0
"""

import argparse
import json
import os
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sp_utils as S  # noqa: E402

_SIM = None
_FIT = "resize"


def _init(flatnet_dir, psf, sensor_cfg, fit):
    global _SIM, _FIT
    common, _ = S.flatnet_modules(flatnet_dir)
    _SIM = common.PhlatCamSimulator(psf, common.Sensor(**sensor_cfg))
    _FIT = fit


def _simulate(job):
    """Worker: image -> (index, 384x384 scene, raw measurement). None if unreadable."""
    i, src, seed = job
    common = sys.modules["common"]
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        return i, None, None
    scene = common.scene_from_image(img, fit=_FIT)
    return i, scene, _SIM.simulate(scene, np.random.default_rng(seed))


def _count_jpgs(d: Path, stop: int = 1000) -> int:
    n = 0
    if d.is_dir():
        for _ in d.glob("im*.jpg"):
            n += 1
            if n >= stop:
                break
    return n


def _walk(base: Path, filename: str, max_depth: int = 5):
    """Folders under base (up to max_depth levels) that contain `filename`. Skips our own big outputs."""
    base = Path(base)
    if not base.is_dir():
        return
    skip = {"meas", "recon", "orig", "runs", "results", "tum_data", ".git", "__pycache__"}
    for root, dirs, files in os.walk(base):
        depth = len(Path(root).relative_to(base).parts)
        dirs[:] = [d for d in dirs if d not in skip] if depth < max_depth else []
        if filename in files:
            yield Path(root)


def find_mirflickr(recorded: str, flatnet_dir: Path, project_root: Path) -> Path:
    """
    Locate the MIRFLICKR-25k photos (im1.jpg ... im25000.jpg):
      1. the folder recorded in the FlatNet dataset's info.json
      2. a search of the project folders (e.g. flatnet_data/) for im1.jpg
      3. an existing mirflickr25k.zip, extracted next to itself
      4. download (~3 GB) into flatnet_experiments/downloads/
    """
    cands = [Path(recorded)] if recorded else []
    cands.append(flatnet_dir / "downloads" / "mirflickr")
    for c in cands:
        if _count_jpgs(c) >= 1000:
            return c
    print(f"No MIRFLICKR photos in {recorded}; searching {project_root} ...")
    for c in _walk(project_root, "im1.jpg"):
        if _count_jpgs(c) >= 1000:
            print(f"  found {c}")
            return c
    for zdir in _walk(project_root, "mirflickr25k.zip"):
        print(f"  found {zdir / 'mirflickr25k.zip'}, extracting...")
        with zipfile.ZipFile(zdir / "mirflickr25k.zip") as zf:
            zf.extractall(zdir)
        if _count_jpgs(zdir / "mirflickr") >= 1000:
            return zdir / "mirflickr"
    print("  not found anywhere; downloading MIRFLICKR-25k (~3 GB)")
    import make_dataset  # flatnet_experiments/make_dataset.py (already on sys.path)

    return make_dataset.download_mirflickr(flatnet_dir / "downloads")


def flatnet_training_stems(dataset_dir: Path) -> set:
    """Image stems FlatNet trained/validated on (files are named <index>_<stem>.png)."""
    return {p.stem.split("_", 1)[1] for p in (dataset_dir / "orig").glob("*.png") if "_" in p.stem}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="mirflickr_unseen")
    p.add_argument("--out", type=Path, default=S.HERE / "data")
    p.add_argument("--flatnet_dir", type=Path, default=S.DEFAULT_FLATNET_DIR)
    p.add_argument("--flatnet_dataset", default="mirflickr_10k", help="dataset your FlatNet was trained on")
    p.add_argument("--ckpt_dir", type=Path, default=None, help="FlatNet weights (default: trained checkpoint)")
    p.add_argument("--image_dir", type=Path, default=None,
                   help="photos to use (default: the MIRFLICKR folder of the FlatNet dataset)")
    p.add_argument("--n_train", type=int, default=5000)
    p.add_argument("--n_val", type=int, default=200)
    p.add_argument("--tum_sequences", nargs="*", default=[],
                   help="extra TUM training sequences from tum_lensless_slam/tum_data (NOT your eval ones)")
    p.add_argument("--tum_root", type=Path, default=S.HERE.parent / "tum_lensless_slam" / "tum_data")
    p.add_argument("--tum_every", type=int, default=5, help="use every n-th TUM frame")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--workers", type=int, default=8, help="parallel simulation processes")
    p.add_argument("--seed", type=int, default=0)
    a, _ = p.parse_known_args(argv)

    common, train = S.flatnet_modules(a.flatnet_dir)
    fdir = Path(a.flatnet_dir).resolve()
    ds_dir = fdir / "datasets" / a.flatnet_dataset
    info = json.loads((ds_dir / "info.json").read_text())
    root = (a.out / a.name).resolve()
    for d in ("orig", "recon"):
        (root / d).mkdir(parents=True, exist_ok=True)

    # ---------------- images FlatNet never saw ---------------- #
    img_dir = Path(a.image_dir) if a.image_dir else find_mirflickr(info.get("image_dir", ""), fdir, fdir.parent)
    used = flatnet_training_stems(ds_dir)
    imgs = sorted(q for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPEG", "*.JPG") for q in img_dir.glob(ext))
    unseen = [q for q in imgs if q.stem not in used]
    need = a.n_train + a.n_val
    print(f"{len(imgs)} images in {img_dir}, {len(used)} used to train FlatNet, {len(unseen)} unseen")
    if len(unseen) < need:
        sys.exit(f"Only {len(unseen)} unseen images, need {need}. Lower --n_train/--n_val.")
    rng = np.random.default_rng(a.seed)
    chosen = [unseen[i] for i in rng.permutation(len(unseen))[:need]]
    jobs = [(i, src, a.seed + 100000 + i) for i, src in enumerate(chosen)]
    names = [f"{i:05d}_{src.stem}.png" for i, src in enumerate(chosen)]
    todo = [j for j in jobs if not ((root / "orig" / names[j[0]]).exists() and (root / "recon" / names[j[0]]).exists())]

    if todo:
        # simulation workers start before CUDA is initialised in this process
        pool = Pool(a.workers, initializer=_init,
                    initargs=(str(fdir), common.load_psf(common.ensure_repo(fdir / "flatnet")), info["sensor"],
                              info.get("fit", "resize")))
        repo = common.ensure_repo(fdir / "flatnet")
        ck = Path(a.ckpt_dir).resolve() if a.ckpt_dir else train.ckpt_dir(fdir / "runs", a.flatnet_dataset)
        print(f"FlatNet weights: {ck}")
        args, G, FFT = common.load_model(repo, ck, a.device)
        print(f"[simulate + reconstruct] {len(todo)} images")
        for k, (i, scene, raw) in enumerate(pool.imap_unordered(_simulate, todo, chunksize=2)):
            if scene is None:
                continue
            rec, _ = common.reconstruct(args, G, FFT, common.raw_to_input(raw), a.device)
            cv2.imwrite(str(root / "orig" / names[i]), scene)
            cv2.imwrite(str(root / "recon" / names[i]), (rec[:, :, ::-1] * 255).round().astype(np.uint8))
            print(f"\r  {k + 1}/{len(todo)}", end="", flush=True)
        print()
        pool.close()
        pool.join()

    pairs = [(str(root / "orig" / n), str(root / "recon" / n)) for n in names
             if (root / "orig" / n).exists() and (root / "recon" / n).exists()]
    train_pairs, val_pairs = pairs[:a.n_train], pairs[a.n_train:]

    # ---------------- optional TUM training frames ---------------- #
    for seq in a.tum_sequences:
        sdir = a.tum_root / seq
        if not (sdir / "reconstructed" / "rgb.txt").exists() or not (sdir / "original" / "rgb.txt").exists():
            sys.exit(f"{sdir} needs original/ and reconstructed/ (run tum_lensless_slam/make_tum_dataset.py)")
        rows = [l.split()[:2] for l in open(sdir / "original" / "rgb.txt") if l.strip() and not l.startswith("#")]
        added = 0
        for ts, rel in rows[::a.tum_every]:
            o, r = sdir / "original" / rel, sdir / "reconstructed" / rel
            if o.exists() and r.exists():
                train_pairs.append((str(o.resolve()), str(r.resolve())))
                added += 1
        print(f"  + {added} training pairs from TUM {seq}")
    if a.tum_sequences:
        print(f"  Do NOT evaluate the odometry on {a.tum_sequences}: they are now training data.")

    for split, rows in (("train", train_pairs), ("val", val_pairs)):
        (root / f"pairs_{split}.txt").write_text("".join(f"{o}\t{r}\n" for o, r in rows))
    meta = {"n_train": len(train_pairs), "n_val": len(val_pairs), "image_dir": str(img_dir),
            "flatnet_dataset": a.flatnet_dataset, "sensor": info["sensor"], "tum_sequences": a.tum_sequences}
    (root / "info.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    main()
