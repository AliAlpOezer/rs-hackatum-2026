---
topic: sub1mm-plan
updated: 2026-11-29
---

# Plan: sub-1 mm ATE / RPE on seq11-20

## Where we are

Best run is ORB-SLAM3 stereo-inertial `orbslam3_si_nf3000`. Mean over seq01-10: ATE 2.15 mm,
RPE 1 s 2.27 mm, RPE rotation 0.227 deg (evo, SE3). These have all plateaued at 2.1-2.3 mm:
ESKF steps 1-3 (`tracks/imu_fusion/notes.md`), smoothing (`tracks/smoothing/notes.md`), the
subpixel patch (`si_patch3`), ORB parameter sweeps, and VI-BA v1 (`tracks/vi_ba/DESIGN.md`).

Comparison plots: `results/plots/basalt_si-si_nf3000-stereo/` (`compare.md`, `summary.png`).

| method | ATE mm | RPE 1 s mm | RPE rot deg |
|---|---|---|---|
| basalt_si | 6.20 | 5.54 | 0.438 |
| orbslam3_si_nf3000 | 2.15 | 2.27 | 0.227 |
| orbslam3_stereo | 2.17 | 2.40 | 0.229 |

## Error breakdown (orbslam3_si_nf3000, mm)

Low/high split: Gaussian low-pass of the SE3-aligned position error, sigma 15 frames (0.5 s).

| seq | SE3 ATE | Sim3 ATE | scale | low-freq | high-freq |
|---|---|---|---|---|---|
| seq01 | 1.70 | 1.55 | 0.996 | 1.39 | 0.74 |
| seq02 | 2.10 | 1.04 | 0.986 | 1.88 | 0.57 |
| seq03 | 1.19 | 1.15 | 0.998 | 0.87 | 0.68 |
| seq04 | 1.69 | 1.56 | 0.994 | 1.41 | 0.64 |
| seq05 | 1.32 | 1.16 | 0.995 | 1.12 | 0.48 |
| seq06 | 1.42 | 0.98 | 0.992 | 1.15 | 0.60 |
| seq07 | 1.08 | 0.98 | 1.004 | 0.77 | 0.63 |
| seq08 | 1.70 | 1.69 | 0.999 | 1.39 | 0.77 |
| seq09 | 1.79 | 1.71 | 1.004 | 1.46 | 0.79 |
| seq10 | 7.46 | 7.46 | 1.001 | 6.62 | 2.39 |

- The error is about 0.5 % of the motion extent.
- Low-frequency error dominates, and it is drift plus scale. seq10 is mostly z error.
- The high-frequency jitter of 0.5-0.8 mm is close to 1 mm by itself. Getting under 1 mm needs a better per-frame
  measurement as well as less drift.
- ORB tuning is exhausted: every setting lands within the 0.05 mm run-to-run noise.

## Already ruled out (calibration and frames are clean)

Details are in `tracks/orbslam3/notes.md`, sections "Scale bias check" and "Calibration and frame checks".

- **Baseline / global scale.** The baseline is 49.96 mm and every run uses its sequence's own `fx`. The Sim3 scale
  has mean 0.997 and std 0.005; it varies per sequence and is shared across methods. A leave-one-out
  global scale gives 2.145 -> 2.124 mm, within noise.
- **Lever arm (GT reference point).** The fitted offset is under 1 mm, and leave-one-out gives 2.145 -> 2.137 mm.
  GT is at the left camera.
- **Constant time shift.** Rejected earlier (`imu_fusion`, 21e335a).
- We can't ask the mentors. Whether GT is ZED SDK tracking or mocap stays unknown. If it is the
  ZED SDK, part of the jitter may be GT noise.

## Next steps

1. **DROID-SLAM stereo** (dense flow + global BA). Dense correspondences should lower the jitter, and
   global BA should lower the drift. On EuRoC it beats ORB-SLAM3 stereo-inertial. The runner is on branch
   `origin/spatial-ai/droid-slam` and hasn't been scored yet. Run it on a local NVIDIA GPU; recipe below.
2. **Add the IMU in batch** on top of the best visual trajectory. Reuse `tracks/vi_ba/backend.py`
   (GTSAM `CombinedImuFactor`, offset from `tracks/imu_fusion/eskf.py::estimate_offset`), with
   relative-pose `BetweenFactor`s from DROID instead of the KLT front end. The IMU gives
   per-sequence scale and gravity, and bridges fast motion (seq10).
3. **Ensemble:** average N runs after SE3 alignment (quaternion mean for rotation) to cut
   uncorrelated jitter.
4. **Submission:** `eval/to_submission.py` on seq11-20.

Keep a step only if it beats the current best mean by more than 0.05 mm on both ATE and RPE. Anything
learned is held out (leave-one-out on seq01-10).

## DROID-SLAM recipe (NVIDIA PC)

```bash
git checkout origin/spatial-ai/droid-slam -- tracks/spatial-ai/runners/droid_runner.py \
    tracks/spatial-ai/envs/install_droid.sh tracks/spatial-ai/notebooks/droid_rs_colab.ipynb
bash tracks/spatial-ai/envs/install_droid.sh ~/DROID-SLAM          # CUDA extensions + droid.pth
python data/tools/rs_to_seq.py <dataset_extracted>/seq01 data/seq01  # mp4 -> frames/, frames_right/
python tracks/spatial-ai/runners/droid_runner.py data/seq01 --droid-dir ~/DROID-SLAM \
    --stride 1 --image-size 600 960 --out results/seq01/droid_stereo.txt
uv run python tracks/imu_fusion/compare_evo.py <dataset_extracted> results \
    --out results/plots/droid-si_nf3000 \
    --methods droid_stereo='{seq}/droid_stereo.txt' orbslam3_si_nf3000='{seq}/orbslam3_si_nf3000.txt'
```

- DROID assumes a fixed 0.1 m stereo baseline internally. The runner rescales by `baseline_m / 0.1`,
  so leave that alone.
- The runner defaults (`--stride 2`, 320x512) throw away precision; use full resolution and every
  frame. If GPU memory runs out, try 480x768.
- Test seq01 (ORB SI 1.70 mm) and seq10 (7.46 mm) first, then all ten. Each run writes a `.json`
  sidecar with runtime and GPU memory. Log results in `tracks/spatial-ai/notes.md`.
