# Lensless visual odometry on TUM RGB-D

Simulated lensless versions of [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) sequences,
reconstructed with the FlatNet from `flatnet_experiments/`, and monocular visual odometry on them.
Each whole 640×480 frame is resized to 384×384 (no crop).

| File | Purpose |
|---|---|
| `make_tum_dataset.py` | TUM → original / lensless / reconstructed sequences |
| `reconstruct_classical.py` | Wiener and ADMM-TV reconstructions, for comparison |
| `visual_slam.py` | odometry on the original frames (baseline) |
| `lensless_slam.py` | odometry on the reconstructions |
| `vo.py`, `pipeline_utils.py` | odometry and metrics; TUM data and calibration |
| `make_results.py`, `make_gif.py` | tables and comparison GIFs |
| `run_results.sh` | everything after the dataset: odometry, tables, GIFs, slides |

## Run

```bash
cd tum_lensless_slam
python make_tum_dataset.py --sequences fr1_xyz fr1_desk --device cuda:0
bash run_results.sh
```

Or the odometry alone:

```bash
python visual_slam.py   --sequences fr1_xyz fr1_desk --device cuda:0 --frontends orb sift superpoint
python lensless_slam.py --sequences fr1_xyz fr1_desk --device cuda:0 --frontends orb sift superpoint
```

Front-ends: `orb`, `sift`, `superpoint` (with LightGlue), and `superpoint_ft` (fine-tuned in
`superpoint_finetune/`, pass `--sp_weights`). Results go to `results/<seq>/<input>/<front-end>/`
(`trajectory.png`, `trajectory.txt`, `metrics.json`).

**Odometry:** match each frame to the keyframe, estimate the essential matrix with RANSAC, and recover the
rotation and translation direction. Scale comes from ground truth. **Metrics:** tracked %, median
rotation and direction error per keyframe step, and ATE after Sim(3) alignment.
