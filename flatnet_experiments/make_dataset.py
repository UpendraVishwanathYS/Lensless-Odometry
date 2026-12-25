"""
Build a simulated PhlatCam training set for FlatNet-Gen.

  datasets/<name>/meas/*.png       raw Bayer measurement (sensor window, 12-bit, uint16 PNG)
  datasets/<name>/orig/*.png       384x384 ground truth (what the repo loader would feed as target)
  datasets/<name>/text_files/{train,val}_{source,target}.txt   file lists, as in the repo
  datasets/<name>/info.json        simulation settings (reused for the TUM dataset later)

Images: MIRFLICKR-25k (downloaded) or any folder of photos (--image_dir).
The repo trained on ~9.9k ImageNet images + 103 val, so the defaults are 10000 / 100.

Usage:
  python make_dataset.py --name mirflickr_10k
  python make_dataset.py --name my_photos --image_dir /path/to/jpgs --n_train 2000 --n_val 50
"""

import argparse
import json
import sys
import urllib.request
import zipfile
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

MIRFLICKR_URL = "http://press.liacs.nl/mirflickr/mirflickr25k.v3b/mirflickr25k.zip"
_SIM = None


def download_mirflickr(dest: Path) -> Path:
    img_dir = dest / "mirflickr"
    if img_dir.is_dir() and any(img_dir.glob("im*.jpg")):
        return img_dir
    dest.mkdir(parents=True, exist_ok=True)
    z = dest / "mirflickr25k.zip"
    if not z.exists():
        print(f"Downloading {MIRFLICKR_URL} (~3 GB)")
        tmp = z.with_suffix(".part")
        urllib.request.urlretrieve(MIRFLICKR_URL, tmp,
                                   lambda b, bs, t: print(f"\r  {b * bs / 1e6:.0f}/{t / 1e6:.0f} MB", end=""))
        tmp.rename(z)
        print()
    print("Extracting...")
    with zipfile.ZipFile(z) as zf:
        zf.extractall(dest)
    return img_dir


def _init(psf, sensor):
    global _SIM
    _SIM = C.PhlatCamSimulator(psf, sensor)


def _make(job):
    src, meas, orig, seed, fit = job
    if meas.exists() and orig.exists():
        return True
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        return False
    scene = C.scene_from_image(img, fit=fit)
    cv2.imwrite(str(orig), scene)
    cv2.imwrite(str(meas), _SIM.simulate(scene, np.random.default_rng(seed)))
    return True


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="mirflickr_10k", help="Dataset name (folder under --out)")
    p.add_argument("--image_dir", type=Path, default=None, help="Your own photos (default: MIRFLICKR-25k)")
    p.add_argument("--out", type=Path, default=C.HERE / "datasets")
    p.add_argument("--downloads", type=Path, default=C.HERE / "downloads")
    p.add_argument("--repo", type=Path, default=C.DEFAULT_REPO)
    p.add_argument("--n_train", type=int, default=10000)
    p.add_argument("--n_val", type=int, default=100)
    p.add_argument("--fit", choices=["resize", "crop"], default="resize",
                   help="resize = squash to 384x384 like the repo's loader; crop = centre square")
    p.add_argument("--peak_dn", type=float, default=900.0)
    p.add_argument("--peak_jitter", type=float, default=0.0, help="e.g. 0.3 for +-30%% exposure variation")
    p.add_argument("--full_well", type=float, default=8000.0)
    p.add_argument("--read_noise", type=float, default=3.0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    a, _ = p.parse_known_args(argv)

    repo = C.ensure_repo(a.repo)
    psf = C.load_psf(repo)
    sensor = C.Sensor(a.peak_dn, a.peak_jitter, a.full_well, a.read_noise)
    img_dir = a.image_dir or download_mirflickr(a.downloads)

    imgs = sorted(p for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPEG", "*.JPG") for p in Path(img_dir).glob(ext))
    need = a.n_train + a.n_val
    if len(imgs) < need:
        sys.exit(f"Found {len(imgs)} images in {img_dir}, need {need}. Lower --n_train/--n_val.")
    rng = np.random.default_rng(a.seed)
    imgs = [imgs[i] for i in rng.permutation(len(imgs))[:need]]

    root = (a.out / a.name).resolve()
    for d in ("meas", "orig", "text_files"):
        (root / d).mkdir(parents=True, exist_ok=True)
    jobs = [(src, root / "meas" / f"{i:05d}_{src.stem}.png", root / "orig" / f"{i:05d}_{src.stem}.png",
             a.seed + i, a.fit) for i, src in enumerate(imgs)]

    print(f"Simulating {need} pairs -> {root}  (~8 MB per measurement)")
    ok = []
    with Pool(a.workers, initializer=_init, initargs=(psf, sensor)) as pool:
        for k, r in enumerate(pool.imap(_make, jobs, chunksize=4)):
            ok.append(r)
            print(f"\r  {k + 1}/{need}", end="", flush=True)
    print()

    good = [j for j, r in zip(jobs, ok) if r]
    split = {"train": good[:a.n_train], "val": good[a.n_train:]}
    for s, rows in split.items():
        (root / "text_files" / f"{s}_source.txt").write_text("".join(f"meas/{j[1].name}\n" for j in rows))
        (root / "text_files" / f"{s}_target.txt").write_text("".join(f"orig/{j[2].name}\n" for j in rows))

    info = {"n_train": len(split["train"]), "n_val": len(split["val"]), "image_dir": str(img_dir),
            "fit": a.fit, "sensor": sensor.__dict__, "psf": str(C.psf_path(repo)),
            "static_val_image": split["val"][0][1].name}
    (root / "info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    main()
