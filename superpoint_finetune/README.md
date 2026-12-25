# Fine-tuning SuperPoint for lensless reconstructions

Teacher–student distillation: the pretrained SuperPoint (teacher, frozen) sees the original image; a copy
(student, trained) sees the FlatNet reconstruction of the same image and learns to output the same keypoints
and descriptors. The student stays in the teacher's descriptor space, so the pretrained
[LightGlue](https://github.com/cvg/LightGlue) matcher works without retraining.

| File | Purpose |
|---|---|
| `make_pairs.py` | (original, reconstruction) pairs from MIRFLICKR images FlatNet never saw |
| `train.py` | distillation training and validation |
| `visualize.py` | keypoint and match figures, pretrained vs fine-tuned |
| `sp_utils.py` | shared code |

## Run

```bash
cd superpoint_finetune
python make_pairs.py --name mirflickr_unseen --n_train 5000 --n_val 200 --device cuda:0
python train.py --data data/mirflickr_unseen --name sp_ft --device cuda:0
python visualize.py --weights runs/sp_ft/superpoint_best.pth --device cuda:0
```

The fine-tuned weights are saved to `runs/sp_ft/superpoint_best.pth`. `tum_lensless_slam/run_results.sh`
uses them for the odometry (`superpoint_ft`).

**Loss**, per 8×8 cell: KL divergence between the teacher's and student's keypoint scores, plus
1 − cosine similarity of their descriptors, weighted by the teacher's keypoint probability. Both images get
the same random warp; 20% of student inputs are originals, so it still works on conventional images.
