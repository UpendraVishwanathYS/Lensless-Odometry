# FlatNet-Gen on simulated PhlatCam data

Train FlatNet-Gen yourself, with the repo's own code and default setup, on simulated PhlatCam
measurements, then test it on any image. The same simulator (`common.py`) will generate the synthetic
TUM dataset in the next pipeline, so the network sees exactly the kind of measurements it was trained on.

```
common.py        simulator, compatibility fixes, model loading (shared with the TUM pipeline)
make_dataset.py  images -> simulated measurement + ground-truth pairs
train.py         runs the repo's train.py
test.py          your photo / random validation pairs / validation scores / real capture
```

## Setup (uv)

```bash
# from the repo root
uv venv .venv --python 3.11 && source .venv/bin/activate
nvidia-smi    # check CUDA version, then pick the matching index URL (cu121 shown)
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
uv pip install -r flatnet_experiments/requirements.txt
```

The FlatNet repo (branch `flatnet-gen`) is cloned into `flatnet_experiments/flatnet/` on first use.

## 1. Make the dataset

```bash
cd flatnet_experiments
python make_dataset.py --name mirflickr_10k                  # MIRFLICKR-25k, 10000 train + 100 val
python make_dataset.py --name mine --image_dir /path/to/photos --n_train 2000 --n_val 50
```

Each measurement is about 8 MB, so 10k images need about 80 GB.

## 2. Train

```bash
tmux new -s flatnet
python train.py --dataset mirflickr_10k --gpu 0
```

Watch progress with `tensorboard --logdir runs/tensorboard`. Training resumes automatically if
checkpoints exist; add `--fresh` to start over. The first run downloads VGG-16 weights for the
perceptual loss.

## 3. Test

```bash
python test.py --dataset mirflickr_10k --image my_photo.jpg            # your photo
python test.py --dataset mirflickr_10k --random 4                      # random validation pairs
python test.py --dataset mirflickr_10k --val 0                         # PSNR / SSIM on all val images
python test.py --dataset mirflickr_10k --real                          # the repo's real capture
python test.py --ckpt_dir path/to/authors/ckpt_folder --real --image my_photo.jpg   # other weights
```

Results go to `results/<dataset>/`. In a notebook:

```python
import sys; sys.path.insert(0, "flatnet_experiments")
import test
test.main(["--dataset", "mirflickr_10k", "--image", "my_photo.jpg"])
```

## What is the same as the repo, and what differs

**Same**, from `ours_meas_1280_1408`:
* model (U-Net-128 + FFT layer), losses (MSE + VGG perceptual + adversarial), optimiser, LR schedule,
  31 epochs, batch 5, train-time noise 5e-3
* PSF `data/phase_psf/psf.npy`, 1280x1408 sensor window centred at (808, 965), 384x384 output
* data loader, 12-bit Bayer format

**Different:**
* Training data is simulated (MIRFLICKR through the PSF) instead of real captures of ImageNet on a
  monitor. To train on the authors' real data instead, download it into `flatnet/data/` and run
  `python train.py --named_config ours_meas_1280_1408 --gpu 0`.
* Measurement files store only the 1280x1408 sensor window, which is exactly the region the repo's
  loader crops from a full capture. Both give identical network inputs (checked against the repo's
  loader).
* `common.apply_compat()` re-adds `torch.rfft`/`irfft` and `collections.Mapping` for current
  PyTorch/Python, and replaces `recordclass` if it cannot be installed.

## Simulator

The scene (384x384, linear light) is convolved with the full PSF and cropped to the sensor window.
Noise is Poisson (shot) + Gaussian (read), with 12-bit quantisation. A point at the scene centre
reproduces `psf.npy` exactly. Options: `--peak_dn` (exposure; the real capture peaks at ~909),
`--peak_jitter` (random exposure per image), `--full_well` (photon budget), `--read_noise`.
