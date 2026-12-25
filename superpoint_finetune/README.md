# Fine-tuning SuperPoint for lensless reconstructions

Teacher–student distillation. The pretrained SuperPoint looks at the **original** frame (teacher,
frozen). A copy of it looks at the pixel-aligned **FlatNet reconstruction** of the same frame
(student, trained) and learns to produce the same keypoints and descriptors.

```
SLAM_using_lensless_camera/
├── flatnet_experiments/     your trained FlatNet
├── tum_lensless_slam/       visual odometry (has the new front-end superpoint_ft)
└── superpoint_finetune/
    ├── make_pairs.py        (original, reconstruction) pairs
    ├── train.py             distillation training + validation
    ├── visualize.py         keypoint / match figures, pretrained vs fine-tuned
    └── sp_utils.py          shared code
```

## Why this design

* **No labels needed.** The reconstruction is pixel-aligned with the original, so the teacher's
  output on the original is a dense target for every cell of the reconstruction.
* **LightGlue keeps working.** LightGlue was trained on SuperPoint descriptors. Distilling the
  descriptors keeps the student in the same descriptor space, so the pretrained LightGlue needs no
  retraining.
* **Same scale as the odometry.** LightGlue's `extract()` upsamples images to 1024 px on the long
  side, and the odometry uses that, so training does too (`--resize 1024`, random 512 px crops).

## Setup

Same venv as the other two folders (torch, torchvision, kornia, lightglue).

## Run

```bash
cd superpoint_finetune

# 1. pairs: 5000 train + 200 val from MIRFLICKR images FlatNet never trained on
python make_pairs.py --name mirflickr_unseen --n_train 5000 --n_val 200 --device cuda:0

# 2. fine-tune (validates the pretrained model first = baseline, then every epoch)
python train.py --data data/mirflickr_unseen --name sp_ft --device cuda:0

# 3. look at it
python visualize.py --weights runs/sp_ft/superpoint_best.pth --device cuda:0 \
    --tum_seq ../tum_lensless_slam/tum_data/fr1_xyz/reconstructed --frame 100 --gap 10

# 4. the real test: odometry with pretrained vs fine-tuned SuperPoint
cd ../tum_lensless_slam
python lensless_slam.py --sequences fr1_xyz fr1_desk --device cuda:0 \
    --frontends superpoint superpoint_ft --sp_weights ../superpoint_finetune/runs/sp_ft/superpoint_best.pth
```

Step 4 adds `superpoint_ft` rows to `results/comparison.csv`, next to `superpoint`.
Also run `visual_slam.py` with `--frontends superpoint_ft --sp_weights ...` to check that
fine-tuning did not hurt the original images.

## Training details

| | |
|---|---|
| Detector loss | KL divergence between teacher and student softmax over the 65 bins of each 8x8 cell |
| Descriptor loss | 1 − cosine similarity, weighted by the teacher's keypoint probability (+ `--kp_floor` 0.1) |
| Augmentation | same homography / crop / flip for both images; brightness, contrast, gamma, blur, noise on the student input only |
| `--p_original 0.2` | 20% of student inputs are originals, so it still works on conventional images |
| `--l2sp` | optional penalty pulling weights towards the pretrained ones (default off) |
| `--freeze` | `none`, `conv1`, `conv2`, `conv3`, `encoder`: keep early layers fixed |
| Optimiser | AdamW, lr 1e-4, 200-step warm-up then cosine decay, 20 epochs, batch 8, bf16 |
| Checkpoints | `runs/<name>/superpoint_best.pth` (best by `--select`), `superpoint_last.pth`, `last.pt` (resume with `--resume`). Saved atomically, so an interrupted save never leaves a broken file |

## Validation metrics (printed each epoch, saved to `runs/<name>/history.csv`)

Epoch 0 is the pretrained SuperPoint, so every later row compares directly against it.

| Metric | Meaning |
|---|---|
| `repeat` | fraction of the teacher's keypoints (on the original) with a student keypoint within 3 px (on the reconstruction) |
| `xdom prec` / `correct` | mutual-nearest-neighbour descriptor matches between student-on-reconstruction and teacher-on-original that land within 3 px. Default model selection (`--select xdom_correct`) |
| `LightGlue hom prec` / `correct` | LightGlue matches between a reconstruction and a homography-warped copy of it; checks that LightGlue still works with the fine-tuned descriptors |

The homography check warps the same reconstruction, so both views share the same FlatNet
artifacts. That makes it optimistic, so treat it as a compatibility check. The odometry on TUM
(step 4) is the real result.

## Avoid data leakage

* `make_pairs.py` only uses MIRFLICKR images FlatNet did **not** train on, because FlatNet
  reconstructs its own training images unusually well.
* `--tum_sequences` adds real indoor frames to training. Never add the sequences you evaluate the
  odometry on.

## Experiments worth running

* `--freeze none` vs `--freeze encoder` (only the two heads trained)
* `--p_original 0` vs `0.2` (does mixing originals matter?)
* `--lambda_desc 0` (detector only) vs `--lambda_desc 1`
* training data: MIRFLICKR only vs MIRFLICKR + TUM (`--tum_sequences fr2_desk fr3_long_office_household`)
