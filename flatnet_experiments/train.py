"""
Train FlatNet-Gen with the repo's own train.py and default config (ours_meas_1280_1408):
U-Net-128 + Wiener-initialised FFT layer, MSE + perceptual (VGG) + adversarial loss, AdamW,
cosine LR, 31 epochs, batch 5, train noise 5e-3.

The only additions are a named config pointing at our simulated dataset, and the compatibility
fixes in common.py. The named config changes nothing about the model or training:
  * data lists, output folders
  * our measurement files hold only the 1280x1408 sensor window, which is exactly what the
    repo's loader crops from a full capture, so the crop centre is set to the window centre.
    The PSF crop keeps the repo's centre (808, 965).

Usage:
  python train.py --dataset mirflickr_10k --gpu 0
  python train.py --dataset mirflickr_10k --gpu 0 --overrides num_epochs=10      # changes the setup
  python train.py --named_config ours_meas_1280_1408 --gpu 0   # repo config untouched, e.g. with the
                                                               # authors' real data in flatnet/data
Training resumes from the latest checkpoint if one exists; use --fresh to start over.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

BEGIN, END = "# >>> flatnet_experiments >>>", "# <<< flatnet_experiments <<<"


def exp_name(dataset: str) -> str:
    return f"ours-fft-1280-1408-learn-1280-1408-meas-1280-1408-sim-{dataset}"


def config_name(dataset: str) -> str:
    return "sim_" + "".join(c if c.isalnum() else "_" for c in dataset)


def ckpt_dir(runs: Path, dataset: str) -> Path:
    return Path(runs).resolve() / "ckpts" / exp_name(dataset)


def register_config(repo: Path, dataset_dir: Path, runs: Path) -> str:
    info = json.loads((dataset_dir / "info.json").read_text())
    name, exp = config_name(dataset_dir.name), exp_name(dataset_dir.name)
    runs = Path(runs).resolve()
    block = f'''

def {name}():
    exp_name = "{exp}"
    image_dir = Path(r"{dataset_dir}")
    text_file_dir = image_dir / "text_files"
    train_source_list = text_file_dir / "train_source.txt"
    train_target_list = text_file_dir / "train_target.txt"
    val_source_list = text_file_dir / "val_source.txt"
    val_target_list = text_file_dir / "val_target.txt"
    static_val_image = "{info['static_val_image']}"
    test_glob_pattern = "__no_test_set__/*.png"
    output_dir = Path(r"{runs}") / "output" / exp_name
    ckpt_dir = Path(r"{runs}") / "ckpts" / exp_name
    run_dir = Path(r"{runs}") / "tensorboard" / exp_name
    # files contain only the 1280x1408 sensor window -> crop centre = window centre
    meas_height = 1280
    meas_width = 1408
    meas_centre_x = 640
    meas_centre_y = 704
    # PSF crop unchanged from the repo default
    psf_centre_x = 808
    psf_centre_y = 965


named_config_ll.append({name})
'''
    begin, end = f"{BEGIN} {name}", f"{END} {name}"
    cfg = repo / "config.py"
    text = cfg.read_text()
    # remove every previous block for this dataset (whole marker lines only, so 'sim_a' never matches 'sim_a2')
    text = re.sub(rf"\n*^{re.escape(begin)}$.*?^{re.escape(end)}$\n?", "\n", text, flags=re.S | re.M)
    text = text.rstrip() + "\n\n\n" + begin + block + end + "\n"
    cfg.write_text(text)
    return name


def repair_checkpoints(ck: Path):
    """
    If a save was interrupted, a *_latest.pth file is incomplete and the repo's loader crashes on it
    (it only falls back to model.pth / FFT.pth / D.pth when model_latest.pth is missing).
    Move the whole *_latest set aside so the repo resumes from the intact set instead.
    """
    import time

    latest = [ck / n for n in ("model_latest.pth", "FFT_latest.pth", "D_latest.pth")]
    best = [ck / n for n in ("model.pth", "FFT.pth", "D.pth")]
    bad = [p.name for p in latest if p.exists() and not C.checkpoint_intact(p)]
    if not bad:
        return
    if not all(p.exists() and C.checkpoint_intact(p) for p in best[:2]):
        sys.exit(f"[resume] {', '.join(bad)} incomplete and no intact model.pth + FFT.pth to fall back to.\n"
                 f"Use an Epoch_N_* copy (rename to *_latest.pth) or start over with --fresh.")
    aside = ck / f"incomplete_{time.strftime('%Y%m%d_%H%M%S')}"
    aside.mkdir()
    for p in latest:
        if p.exists():
            p.rename(aside / p.name)
    print(f"[resume] {', '.join(bad)} incomplete (interrupted save). Moved the *_latest files to {aside.name}/;\n"
          f"         resuming from model.pth / FFT.pth / D.pth instead.")


def run_repo_script(repo: Path, script: str, named_config: str, overrides, gpu=None):
    argv = [script, "with", named_config, *overrides, "-p"]
    launcher = (
        f"import sys, runpy; sys.path.insert(0, {str(C.HERE)!r}); sys.path.insert(0, '.'); "
        f"import common; common.apply_compat(); sys.argv = {argv!r}; "
        f"runpy.run_path({script!r}, run_name='__main__')"
    )
    env = os.environ.copy()
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    print(f"[run] (cd {repo}) python {' '.join(argv)}")
    subprocess.run([sys.executable, "-c", launcher], cwd=repo, env=env, check=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="mirflickr_10k", help="Folder name under datasets/")
    p.add_argument("--datasets", type=Path, default=C.HERE / "datasets")
    p.add_argument("--runs", type=Path, default=C.HERE / "runs", help="Checkpoints, tensorboard, outputs")
    p.add_argument("--repo", type=Path, default=C.DEFAULT_REPO)
    p.add_argument("--named_config", default=None, help="Run an existing repo config instead (no dataset)")
    p.add_argument("--overrides", nargs="*", default=[], help="FlatNet config overrides, e.g. num_epochs=10")
    p.add_argument("--gpu", default=None)
    p.add_argument("--fresh", action="store_true", help="Delete existing checkpoints and start over")
    a, _ = p.parse_known_args(argv)

    repo = C.ensure_repo(a.repo)
    if a.named_config:
        run_repo_script(repo, "train.py", a.named_config, a.overrides, a.gpu)
        return

    ds = (a.datasets / a.dataset).resolve()
    if not (ds / "info.json").exists():
        sys.exit(f"{ds} is not a dataset. Run make_dataset.py first.")
    name = register_config(repo, ds, a.runs)
    ck = ckpt_dir(a.runs, a.dataset)
    if a.fresh and ck.exists():
        shutil.rmtree(ck)
        print(f"[fresh] removed {ck}")
    elif ck.exists() and any(ck.glob("*.pth")):
        repair_checkpoints(ck)
        print(f"[resume] continuing from checkpoints in {ck}")

    run_repo_script(repo, "train.py", name, a.overrides, a.gpu)
    print(f"\nDone. Checkpoints: {ck}\nTest: python test.py --dataset {a.dataset} --image some_photo.jpg")


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    main()
