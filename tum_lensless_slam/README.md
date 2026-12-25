# Lensless visual odometry on TUM RGB-D

Pure Python: OpenCV + NumPy, plus PyTorch for the learned front-end. Nothing to compile, no sudo.
Uses the FlatNet you trained in `flatnet_experiments/` (same simulator, PSF and sensor noise).

```
SLAM_using_lensless_camera/
├── flatnet_experiments/      your trained FlatNet
└── tum_lensless_slam/
    ├── make_tum_dataset.py   1. TUM -> original / lensless / reconstructed datasets
    ├── visual_slam.py        2. visual odometry on the original frames (baseline)
    ├── lensless_slam.py      3. visual odometry on the reconstructions + comparison table
    ├── vo.py                 the visual odometry and metrics
    └── pipeline_utils.py     TUM data, frame geometry, camera calibration
```

## Setup

```bash
# from the repo root, with the environment from the top-level README
pip install -r tum_lensless_slam/requirements.txt
```

## Run

```bash
cd tum_lensless_slam
python make_tum_dataset.py --sequences fr1_xyz fr1_desk --device cuda:0
python visual_slam.py      --sequences fr1_xyz fr1_desk --device cuda:0 --frontends orb sift superpoint
python lensless_slam.py    --sequences fr1_xyz fr1_desk --device cuda:0 --frontends orb sift superpoint
```

Main result: `results/comparison.csv` (also printed as a table).
Per run: `results/<seq>/<input>/<front-end>/` with `trajectory.png`, `trajectory.txt` (TUM format,
keyframes) and `metrics.json` (summary + every keyframe step).

## How the odometry works

For each frame: extract features, match them to the current keyframe, undistort with the TUM
calibration, estimate the essential matrix with RANSAC, recover rotation R and translation
direction t, and chain the motions into a trajectory.

A frame becomes the next keyframe once there is enough **parallax** (image motion caused by
translation, after removing the rotation; default 10 px). Rotation alone says nothing about the
direction of travel, so waiting for parallax gives far more reliable translation directions.
If matches start running out, a keyframe is taken anyway; if tracking fails for 15 frames, the
odometry restarts from the last pose.

Front-ends (`--frontends`):

| Name | Features | Matching |
|---|---|---|
| `orb` | ORB (OpenCV), the ORB-SLAM front-end | Hamming, ratio test + mutual check |
| `sift` | SIFT (OpenCV) | L2, ratio test + mutual check |
| `superpoint` | SuperPoint (learned) | LightGlue (learned), GPU if `--device cuda:N` |
| `superpoint_ft` | SuperPoint fine-tuned on lensless reconstructions (`../superpoint_finetune`, pass `--sp_weights`) | LightGlue (pretrained) |

**Scale.** A single camera cannot observe scale. With `--scale gt` (default) each step's length is
taken from ground truth, the standard simplification in monocular odometry benchmarks; rotation
and translation direction still come purely from the images. With `--scale none`, only the
scale-free metrics are meaningful.

## Metrics

| Metric | Meaning |
|---|---|
| Tracked (%) | Frames whose motion relative to the keyframe could be estimated |
| Rot err (deg) | Median rotation error per keyframe step |
| Dir err (deg) | Median translation-direction error per keyframe step (steps > 1 cm) |
| ATE (m) | Trajectory error after Sim(3) alignment (needs `--scale gt`) |
| PSNR / SSIM | Reconstruction quality vs. the original frames |

Rotation and direction errors don't depend on scale, so they compare original and lensless inputs
most directly.

## What this is and isn't

This is visual **odometry**: no map, no bundle adjustment, no loop closure. Errors accumulate over
time, so absolute numbers are higher than full SLAM systems like ORB-SLAM3 and are not comparable
to published ORB-SLAM3 results. Original and lensless frames go through the identical pipeline, so
the comparison between them is fair.

## Frame geometry

FlatNet reconstructs 384x384, TUM frames are 640x480. Every WHOLE frame (including the baseline) is
resized to 384x384: nothing is cropped, so the odometry sees the full field of view. The scale differs
per axis (x 0.6, y 0.8), which is still an exact pinhole camera; the intrinsics are transformed exactly
(`geometry.json`, `pipeline_utils.camera_for`). Datasets made with the old centre-crop geometry still load
(their `geometry.json` has a single `scale`), but don't mix the two in one `tum_data/` folder.

## Animated GIFs

```bash
python make_gif.py --sequence fr1_xyz                                   # original | lensless | reconstructed | odometry
python make_gif.py --sequence fr1_xyz --traj original/orb reconstructed/orb     # chosen trajectories only
python make_gif.py --sequence fr1_xyz --panels original reconstructed --traj    # images only, no trajectory panel
python make_gif.py --sequence fr1_xyz --start 200 --n_frames 150 --step 2 --fps 15 --size 256
```

Saved to `results/<seq>/<seq>_<panels>.gif`. The lensless panel shows the raw measurement
(contrast-stretched). The odometry panel draws each estimated trajectory (Sim(3)-aligned) growing
over the grey ground-truth path; the black dot is the true current camera position. Run the GIF after
`visual_slam.py` / `lensless_slam.py` so the trajectories exist. Size: ~0.1 MB per frame at 256 px.

## Classical reconstructions (Wiener, ADMM-TV)

```bash
python reconstruct_classical.py --sequences fr1_xyz fr1_desk --methods wiener admm --device cuda:0
python reconstruct_classical.py --sequences fr1_xyz --test_frame 100 --device cuda:0   # one-frame figure
python lensless_slam.py --sequences fr1_xyz fr1_desk --variants reconstructed wiener admm
```

Writes `tum_data/<seq>/wiener/` and `tum_data/<seq>/admm/` (TUM layout, 384x384) from the simulated
measurements, using the same exact forward model as the simulator (checked to float precision).
Wiener: closed form on the sensor window. ADMM-TV (Antipa et al. 2018): models the sensor crop, the
scene region and non-negativity; 50 iterations, LenslessPiCam scaling. On a simulated test image:
Wiener 15.3 dB, ADMM-TV 18.6 dB PSNR. `--tune` grid-searches the regularisation on a few frames.
