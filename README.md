# SLAM with Lensless Cameras

Monocular visual odometry on simulated lensless (PhlatCam) images of TUM RGB-D sequences, reconstructed
with FlatNet, using SuperPoint fine-tuned for lensless reconstructions.

![Pipeline](assets/pipeline.png)

SuperPoint is distilled from conventional images (teacher) to FlatNet reconstructions (student);
FlatNet and LightGlue stay frozen.

## Setup

```bash
git clone <this repo> lensless-slam && cd lensless-slam
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # match your CUDA (pytorch.org)
pip install -r requirements.txt
```

## Reproduce

All steps:

```bash
bash run_all.sh
```

Step by step:

```bash
cd flatnet_experiments
python make_dataset.py --name mirflickr_10k
python train.py --dataset mirflickr_10k --gpu 0
python test.py --dataset mirflickr_10k --val 0

cd ../tum_lensless_slam
python make_tum_dataset.py --sequences fr1_xyz fr1_desk --device cuda:0

cd ../superpoint_finetune
python make_pairs.py --name mirflickr_unseen --n_train 5000 --n_val 200 --device cuda:0
python train.py --data data/mirflickr_unseen --name sp_ft --device cuda:0

cd ../tum_lensless_slam
bash run_results.sh          # odometry, tables, GIFs, slides
```

## Results

Original | lensless measurement | FlatNet reconstruction | estimated trajectories (grey: ground truth).

![fr1_xyz](assets/fr1_xyz.gif)

![fr1_desk](assets/fr1_desk.gif)

Mean over TUM fr1_xyz and fr1_desk.

| Input | Front-end | Tracked (%) ↑ | Rot err (°) ↓ | Dir err (°) ↓ | ATE (m) ↓ |
|---|---|---|---|---|---|
| Conventional | ORB | 94.1 | 1.93 | 23.0 | 0.226 |
| Conventional | SIFT | 85.5 | 1.09 | 14.9 | 0.183 |
| Conventional | SuperPoint+LG | 91.7 | 1.08 | 14.0 | 0.174 |
| Lensless (FlatNet) | ORB | 94.4 | 2.93 | 39.0 | 0.365 |
| Lensless (FlatNet) | SIFT | 54.6 | 1.98 | 29.4 | 0.302 |
| Lensless (FlatNet) | SuperPoint+LG | 93.1 | **1.71** | 23.3 | 0.228 |
| Lensless (FlatNet) | SuperPoint-FT+LG | **95.0** | 1.73 | **22.1** | **0.170** |

## References:

- FlatNet model, training code and PhlatCam PSF: [siddiquesalman/flatnet](https://github.com/siddiquesalman/flatnet)
  (branch `flatnet-gen`). S. S. Khan et al., "FlatNet: Towards Photorealistic Scene Reconstruction from
  Lensless Measurements," TPAMI 2020.
- [MIRFLICKR-25k](https://press.liacs.nl/mirflickr/) (FlatNet and SuperPoint training images).
- [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) (evaluation sequences). J. Sturm et al., IROS 2012.
- [SuperPoint and LightGlue](https://github.com/cvg/LightGlue).
