# FlatNet-Gen on simulated PhlatCam data

Train and test FlatNet-Gen with the [official repo](https://github.com/siddiquesalman/flatnet) (branch
`flatnet-gen`, default config `ours_meas_1280_1408`) on simulated PhlatCam measurements. The repo is
cloned into `flatnet/` on first use.

| File | Purpose |
|---|---|
| `common.py` | simulator, compatibility fixes, model loading |
| `make_dataset.py` | images → simulated measurement + ground-truth pairs |
| `train.py` | runs the repo's training |
| `test.py` | reconstruct your photo, validation pairs or the repo's real capture |

## Run

```bash
cd flatnet_experiments
python make_dataset.py --name mirflickr_10k              # MIRFLICKR-25k: 10,000 train + 100 val (~80 GB)
python train.py --dataset mirflickr_10k --gpu 0          # resumes automatically; --fresh to restart
python test.py --dataset mirflickr_10k --val 0           # PSNR / SSIM on the validation set
python test.py --dataset mirflickr_10k --image my_photo.jpg
```

Results go to `results/<dataset>/`.

The model, losses and training schedule are the repo's own. The only difference is the training data: it
is simulated (MIRFLICKR images through the real PSF, with shot and read noise) instead of real captures.
