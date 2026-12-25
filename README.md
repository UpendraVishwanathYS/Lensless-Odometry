# SLAM with Lensless Cameras

Can a lensless camera track its own motion? This project simulates a mask-based lensless camera
(PhlatCam), reconstructs images with **FlatNet**, and runs **monocular visual odometry** on the
reconstructions of TUM RGB-D sequences. To make features survive the blurry reconstructions,
**SuperPoint is distilled** from conventional images (teacher) to reconstructions (student), while
FlatNet and the LightGlue matcher stay frozen.

```
conventional image ──► lensless simulator ──► FlatNet ──► SuperPoint-FT ──► LightGlue ──► pose (RANSAC) ──► trajectory
   (whole frame)        PhlatCam PSF + noise   (frozen)     (student)         (frozen)
        │                                                       ▲
        └──────────────► SuperPoint teacher (frozen) ──► loss ──┘   training only
```

## Repository

Each experiment has its own folder and README. The folders find each other by relative path,
so keep their names.

| Folder | Experiment | Main scripts |
|---|---|---|
| [`flatnet_experiments/`](flatnet_experiments) | Simulated PhlatCam dataset; train and test FlatNet-Gen with the official repo | `make_dataset.py`, `train.py`, `test.py`, `common.py` |
| [`tum_lensless_slam/`](tum_lensless_slam) | Lensless TUM datasets, classical reconstructions, visual odometry, tables and GIFs | `make_tum_dataset.py`, `visual_slam.py`, `lensless_slam.py`, `reconstruct_classical.py`, `make_results.py`, `run_results.sh` |
| [`superpoint_finetune/`](superpoint_finetune) | Teacher-student distillation of SuperPoint onto FlatNet reconstructions | `make_pairs.py`, `train.py`, `visualize.py` |
| [`presentation/`](presentation) | Beamer deck with live tables and animated trajectories; narrated video | `main.tex`, `gif_to_slides.py`, `make_video.py` |

## Setup

Python 3.10 or 3.11 and an NVIDIA GPU. No sudo and nothing to compile.

```bash
git clone <this repo> lensless-slam && cd lensless-slam
python -m venv .venv && source .venv/bin/activate
nvidia-smi        # pick the PyTorch build for your CUDA version at pytorch.org (cu128 for RTX 50xx / Blackwell)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Downloads happen on first use:
- the official FlatNet repo, with the PhlatCam PSF, cloned into `flatnet_experiments/flatnet/`
- MIRFLICKR-25k (about 3 GB)
- the TUM sequences
- pretrained VGG-16, SuperPoint and LightGlue weights

## Run

Everything, start to finish (each step resumes or skips work already done):

```bash
bash run_all.sh                 # GPU 0;  GPU=1 bash run_all.sh for another
```

Or step by step:

```bash
# 1. FlatNet (official config ours_meas_1280_1408: 31 epochs, batch 5)
cd flatnet_experiments
python make_dataset.py --name mirflickr_10k                 # 10,000 train + 100 val simulated pairs
python train.py --dataset mirflickr_10k --gpu 0             # resumes from checkpoints; --fresh to restart
python test.py --dataset mirflickr_10k --val 0 --image my_photo.jpg

# 2. Lensless TUM sequences (original / lensless / reconstructed)
cd ../tum_lensless_slam
python make_tum_dataset.py --sequences fr1_xyz fr1_desk --device cuda:0

# 3. SuperPoint fine-tuning, on 5,000 MIRFLICKR images FlatNet never saw
cd ../superpoint_finetune
python make_pairs.py --name mirflickr_unseen --n_train 5000 --n_val 200 --device cuda:0
python train.py --data data/mirflickr_unseen --name sp_ft --device cuda:0

# 4. Odometry for every input x front-end, then tables, GIFs and the compiled slides
cd ../tum_lensless_slam
bash run_results.sh
```

## Results

Mean over TUM fr1_xyz and fr1_desk. Whole frames resized to 384 × 384; scale from ground truth.

| Input | Front-end | Tracked (%) ↑ | Rot err (°) ↓ | Dir err (°) ↓ | ATE (m) ↓ |
|---|---|---|---|---|---|
| Conventional | ORB | 94.1 | 1.93 | 23.0 | 0.226 |
| Conventional | SIFT | 85.5 | 1.09 | 14.9 | 0.183 |
| Conventional | SuperPoint+LG | 91.7 | 1.08 | 14.0 | 0.174 |
| Conventional | SuperPoint-FT+LG | 92.5 | 1.10 | 16.1 | 0.116 |
| Lensless (FlatNet, 17.1 dB / SSIM 0.56) | ORB | 94.4 | 2.93 | 39.0 | 0.365 |
| Lensless (FlatNet) | SIFT | 54.6 | 1.98 | 29.4 | 0.302 |
| Lensless (FlatNet) | SuperPoint+LG | 93.1 | **1.71** | 23.3 | 0.228 |
| Lensless (FlatNet) | SuperPoint-FT+LG | **95.0** | 1.73 | **22.1** | **0.170** |

Distilling SuperPoint cuts the lensless trajectory error by 25% (0.228 → 0.170 m). That puts the lensless
camera on par with a conventional camera using off-the-shelf SuperPoint (0.174 m). Neither the
reconstruction network nor the matcher changes.

## Method in brief

- **Simulator** (`flatnet_experiments/common.py`):
  - single depth plane in linear light, `y = window(PSF * x) + noise`
  - Poisson shot noise (8,000 e⁻ full well), 3 e⁻ read noise, 12-bit raw with peak at 900 DN
  - the real PhlatCam PSF from the FlatNet repo
- **FlatNet-Gen**: the official code and default config, run unchanged on PyTorch 2 via compatibility shims.
  The model is a learned Wiener FFT layer plus a U-Net. The loss is MSE + perceptual + adversarial.
- **Data splits**:
  - MIRFLICKR images for FlatNet and for SuperPoint are disjoint.
  - TUM sequences are used only for evaluation.
  - Each whole 640 × 480 frame is resized to 384 × 384 (no crop), and the intrinsics are scaled per axis.
- **SuperPoint distillation**: `L = KL(p_T ‖ p_S) + λ Σ_cells w (1 − ⟨d_T, d_S⟩)`.
  - Both images get the same warp. 20% of student inputs are originals.
  - LightGlue is not retrained.
- **Odometry**:
  - matching to the keyframe, essential matrix with RANSAC, keyframes chosen by parallax
  - metrics: ATE after Sim(3) alignment, and per-step rotation and direction errors

## References

- S. S. Khan et al., "FlatNet: Towards Photorealistic Scene Reconstruction from Lensless Measurements," TPAMI 2020.
- V. Boominathan et al., "PhlatCam: Designed Phase-Mask Based Thin Lensless Camera," TPAMI 2020.
- D. DeTone et al., "SuperPoint: Self-Supervised Interest Point Detection and Description," CVPRW 2018.
- P. Lindenberger et al., "LightGlue: Local Feature Matching at Light Speed," ICCV 2023.
- J. Sturm et al., "A Benchmark for the Evaluation of RGB-D SLAM Systems," IROS 2012.
- N. Antipa et al., "DiffuserCam: Lensless Single-Exposure 3D Imaging," Optica 2018.

Datasets keep their own licences: [MIRFLICKR-25k](https://press.liacs.nl/mirflickr/),
[TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) (CC BY 4.0), and the PSF and model code from the
[FlatNet repo](https://github.com/siddiquesalman/flatnet).
