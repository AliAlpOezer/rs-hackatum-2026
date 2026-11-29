# ORB-SLAM3 experiment log

## Runs

Init = first saved pose after the first frame. Tracked = frames in the saved
(largest) map. ATE/RPE from `eval/evaluate.py --metric` against `gt.txt`
(camera frame). Real-data rows still to fill: seq01, seq10, seq20 first.

| Date | Seq | Mode | Settings | Init | Tracked | Resets / maps | ATE SE3 [m] | RPE 1 s [m] | Scale | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-28 | synth seq01 | stereo_inertial | default, placeholder noise | 0.07 s | 598/600 | 0 / 1 | 0.0028 | 0.0037 | 1.0006 | VIBA1+2 done, exit 0 |
| 2026-11-28 | synth seq01 | stereo | default | 0.00 s | 600/600 | 0 / 1 | 0.0019 | 0.0025 | 1.0014 | exit 139 in viewer teardown after saving |
| 2026-11-28 | synth seq01 | mono_inertial | default, placeholder noise | 0.07 s | 598/600 | 0 / 1 | 0.0124 | 0.0094 | 0.9964 | metric scale from IMU; exit 139 in teardown |
| 2026-11-28 | synth seq01 | stereo_inertial | `--imu-noise quiet --imu-noise-scale 2 --fast-init` | 0.07 s | 598/600 | 0 / 1 | | | | fastInit read by patched build |
| | seq01 | stereo_inertial | | | | | | | | |
| | seq10 | stereo_inertial | | | | | | | | |
| | seq20 | stereo_inertial | | | | | | | | |

Synthetic = `data/tools/synth_zed.py` (20 s, 601 frames, textured room, IMU rotated
and offset from the camera, irregular ~5 ms IMU ending 1.3 ms before the last
frame). It checks formats and frame conventions, not real-world robustness: there is
no motion blur, rolling shutter or exposure change. Control: leaving the
stereo-inertial output as body poses (no `T_b_c1`) gives RPE 1 s 0.645 m instead of 0.004 m.

## Findings (2026-11-28, ORB-SLAM3 4452a3c, Ubuntu 24.04, GCC 13, OpenCV 4.6, Pangolin 0.9.1)

- **IMU past the end.** `stereo_inertial_euroc.cc:170` and `mono_inertial_euroc.cc:178`
  loop `while(imu[k] <= cam[ni])` without bounds checks. On the R&S data the IMU ends
  ~1 ms before the last frame, so the last frame reads past the vector. In our build,
  the old converter output did not crash: `LoadIMU` reserves 5000 entries and a 20 s
  sequence has ~4000, so the read lands in reserved, uninitialized memory. That is
  undefined behaviour; it may crash elsewhere. The converter now keeps only frames
  with `imu[0] <= t < imu[-1]` (strict, since `<=` also overruns on an exact tie)
  and logs the count in `conversion.yaml` (1 trailing frame on synth).
- **`Camera.type: "Rectified"` segfaults for stereo.** `Settings::readCamera2` never
  sets `originalCalib2_` for Rectified, and `operator<<(Settings)` dereferences it
  when printing. The generated yamls use `PinHole` with zero distortion and
  `Stereo.T_c1_c2` = [I, (b,0,0)]. ORB-SLAM3's internal stereoRectify then maps every
  pixel to itself (checked with the same OpenCV call: max offset 3e-5 px); if a right
  camera's cx differed slightly, it would unify the two instead.
- **`IMU.fastInit` is ignored in v1.0 yamls.** Upstream reads it only in
  `Tracking::ParseIMUParamFile` (legacy format); `newParameterLoader` drops it.
  `patches/0002` fixes that. The stereo-inertial init check needs
  `|avgA_cur - avgA_last| >= 0.5 m/s^2` between two consecutive frames, which gentle
  handheld motion can fail for a long time ("not enough acceleration" in the log,
  counted by `run.sh`).
- **Viewer teardown crash.** `stereo_euroc` and `mono_inertial_euroc` (viewer on, under
  `xvfb-run`) exit with SIGSEGV after "End of saving trajectory" (Qt timers stopped
  from another thread). The trajectory is complete; `run.sh` reports and continues.
- **Output.** `SaveTrajectoryEuRoC` writes ns (`1e9*t`, fixed, 6 decimals) and, for
  IMU sensors, `T_world_body`; only the largest map is saved, so a reset loses
  the frames before it from the file.

## Subpixel keypoints (patch 0003, 2026-11-28, not yet run in ORB-SLAM3)

Why: the error budget (`tracks/vi_ba/DESIGN.md`) leaves ~2 mm of slow drift, which no
pose-level filter removed. Stock ORB-SLAM3 keypoints sit on the integer grid of their
pyramid level (1.2^level px at full resolution); only the stereo `uR` gets a parabola fit.

Offline check (Python, OpenCV 5.1): two copies of a real `left.mp4` frame shifted by a
known subpixel offset, FAST threshold 20, nearest-neighbour corner matching; error of
the matched displacement, median / RMS in full-resolution px, 5 shifts x 4 frames:

| Level | integer | N=3, all refined | N=5, all refined | N=5, keep only shift < 2 px |
|---|---|---|---|---|
| 0 (seq01) | 0.47 / 0.72 | 0.20 / 0.58 | 0.15 / 0.51 | 0.43 / 0.78 |
| 2 (seq01) | 0.73 / 1.13 | 0.31 / 0.93 | 0.24 / 0.80 | 0.62 / 1.17 |
| 0 (seq10) | 0.47 / 0.71 | 0.20 / 0.57 | 0.16 / 0.50 | 0.43 / 0.76 |

- Any reject threshold is worse than none: a corner refined in one frame and not in the
  next carries a systematic offset. `cornerSubPix` never leaves its window (max shift
  = N), median shift 1.7 px for N=5 on a seq01 frame, so the refined point is a different, gradient-defined
  corner location, consistent across frames.
- Limits: pure translation and identical interpolation in both copies, no blur, rotation or
  scale change; it shows localisation repeatability, not ATE. Only an ORB-SLAM3 run decides.
- Matcher fix: the stereo correlation compares the left patch at `round(uL/s)`, so stock
  `uR` is relative to that integer centre. The patch computes `uR = uL - s*(round(uL/s) - uR_level)`,
  identical to stock when `uL` is on the grid.

| Date | Mode | Settings | subPixel | ATE SE3 mean [mm] | RPE 1 s mean [mm] | seq10 ATE | Notes |
|---|---|---|---|---|---|---|---|
| | stereo | 3000 features | 0 | | | | baseline, run twice |
| | stereo | 3000 features | 5 | | | | |
| | stereo_inertial | `--handheld-init`, 3000 features | 0 | | | | baseline, run twice |
| | stereo_inertial | `--handheld-init`, 3000 features | 3 | | | | |
| | stereo_inertial | `--handheld-init`, 3000 features | 5 | | | | |

## Open items

- IMU noise values are placeholders. The synthetic quiet-window estimate is flagged
  "NOT static" (no still phase in that motion); check whether real sequences start still.
- Camera-IMU time offset assumed 0. Cross-correlating the gyro with the rotation rate
  of `trajectory.txt` would give an estimate (but the SDK trajectory already fuses the IMU).
- `trajectory.txt` may be ZED SDK tracking, not independent ground truth; to confirm
  with the data owner. GT velocities and biases are zero placeholders.
- Converter assumptions were checked on seq01 only; verify on a second sequence.
- World frame: ORB-SLAM3 inertial world is gravity-aligned at the first keyframe, not
  the R&S trajectory frame. `eval/` aligns; check whether the R&S scoring does.

## Scale bias check (2026-11-29, rejected)

Sim3 scale per sequence (evo `align(correct_scale=True)`, scale that maps the estimate onto GT):

| | stereo | si_nf3000 | si_nf3000_eskf | basalt_si |
|---|---|---|---|---|
| mean | 0.9974 | 0.9968 | 0.9968 | 1.0009 |
| std | 0.0057 | 0.0053 | 0.0053 | 0.0102 |

Calibration looks sane: baseline 49.96 mm, fx ~370 px at 960 px wide, matching the ZED X Mini.
The scale error varies by sequence (0.986 on seq02, 1.004 on seq07/09) more than it is biased.
Across methods it correlates strongly (stereo vs si 0.94, si vs basalt 0.69), so it depends on
the sequence (scene, or GT), not on the method.
A leave-one-out global scale on si_nf3000 moves mean SE3 ATE 2.145 -> 2.124 mm. That is within
the 0.05 mm run-to-run noise, and seq07/09/10 get worse. Not adopted.
Remaining lever for scale: per-sequence scale from the IMU (batch VI-BA), not a constant.

## Calibration and frame checks (2026-11-29, nothing to fix)

- Each run's yaml uses that sequence's own `fx` (370.29-370.43 px). The baseline is 49.96 mm in every `calibration.json`.
- Lever arm: fitted a constant offset `l` in the camera frame, GT ~ align(p_est + R_est l), on si_nf3000.
  Fitted on all sequences, l = [0.37, 0.17, -0.50] mm. Fitted per sequence, it stays under 1 mm on every
  sequence except seq10, where it is noisy. Leave-one-out mean ATE goes 2.145 -> 2.137 mm.
  So GT is referenced at the left camera with no offset. Not adopted.
- Earlier: a constant time shift was rejected (`imu_fusion`, 21e335a), and so was a global scale (above).
  Calibration and frame conventions are clean. The remaining error is the estimator's own.
