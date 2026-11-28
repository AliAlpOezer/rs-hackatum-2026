# Batch visual-inertial bundle adjustment (design, 2026-11-28)

Goal: lower ATE SE3 on the hidden seq11-20 by solving every frame of a sequence jointly
from stereo feature observations and IMU, instead of filtering ORB-SLAM3's finished poses
(steps 1-3 in `../imu_fusion/notes.md` plateaued at ~2.28 mm mean, seq10 ~9.3 mm, because
a pose-level filter cannot undo stereo drift).

## Invariants

- Output: TUM `T_world_cam` (left camera), seconds, one pose per camera frame, written to
  `results/<seq>/vi_ba.txt`. Scored with `../imu_fusion/score.py` and `eval/evaluate.py`.
- Nothing is fitted to seq01-10 ground truth. Per-sequence quantities (time offset,
  biases, gravity direction) are estimated from that sequence's own sensor data, so the
  same code runs unchanged on seq11-20.
- Raw data stays in `G:/My Drive/dataset_extracted/<seq>` and is never committed.

## Components and seams

1. **Front end** (`frontend.py`, Windows, OpenCV). Input: `left.mp4`, `right.mp4`,
   `timestamps.csv`. KLT tracking of corners in the left image across frames, stereo
   match along the same row (images are rectified, distortion zero), forward-backward and
   RANSAC outlier checks, re-detection when tracks run low.
   **Seam:** `<work>/<seq>/tracks.npz` with `t` (frame times, s), and per observation
   `frame`, `track`, `uL`, `uR`, `v` (pixels). This file is the only thing the back end
   reads from the images, so either side can be swapped (e.g. SuperPoint + LightGlue).
2. **Back end** (`backend.py`, WSL Ubuntu, GTSAM 4.2 Linux wheel). Per frame: pose,
   velocity, IMU bias. Factors: `CombinedImuFactor` between frames (IMU preintegration,
   gyro deg/s -> rad/s), `GenericStereoFactor3D` per observation with Huber loss and
   `body_P_sensor` = IMU->left camera from `calibration.json`, priors on the first state.
   Landmarks from stereo triangulation. Initial poses: Jonas's ORB-SLAM3 stereo trajectory.
   Camera-IMU time offset: estimated per sequence with `estimate_offset` from
   `../imu_fusion/eskf.py` and applied to IMU timestamps (GTSAM has no native offset
   variable). World frame gravity-aligned from the first 0.5 s of accelerometer data.
   Solver: Levenberg-Marquardt over the whole sequence (~600 frames).

## Rejected alternatives

- Pure PyTorch or scipy `least_squares` on Windows: would need our own IMU preintegration
  and a sparse Schur solver; GTSAM has both, tested.
- GTSAM on Windows: no wheel for Python 3.12 (checked `gtsam`, `gtsam-develop`).
- Mounting `G:` inside WSL: needs sudo; the tracks-file seam makes it unnecessary.
- Exporting ORB-SLAM3's own map points: needs the C++ tap and a Linux ORB-SLAM3 build,
  neither available on this laptop. Revisit if the Python front end is the bottleneck.

## Order

1. Front end on seq10, check track counts and stereo disparity sanity.
2. Back end on seq10 with initial poses from stereo; compare ATE with stereo (9.47) and
   step 1 ESKF (9.28).
3. All ten sequences; then per-feature weights (held-out only) and a learned matcher.

## Progress and findings

- 2026-11-28: GTSAM 4.2 in WSL tested (`uv run --python 3.12 --with gtsam`):
  `CombinedImuFactor`, `GenericStereoFactor3D`, `Cal3_S2Stereo` present.
- 2026-11-28: `frontend.py` first run on seq10 (33 s): 36k stereo observations, 7.3k
  tracks, median track length 1 frame, median disparity 11 px (~1.7 m depth). Too weak.
  Cause found: in fast frames the left/right row mismatch on "rectified" images is
  4-9 px at the best frame pairing (frame 100: 9.0 px; frames 150/200: 0.4/0.8 px).
  No whole-frame L/R offset (pairing 0 always best). Likely blur or sub-frame L/R
  exposure skew, so the strict ROW_MAX = 1 px rejects most matches exactly where the
  IMU matters. Next: loosen the row gate (or gate on epipolar error scaled by motion),
  relax the temporal RANSAC threshold for fast motion, check `data/tools/check_stereo.py`
  output for the same effect, then write `backend.py`.
- 2026-11-28: row-gate theory disproved: the per-frame median L/R row offset is never
  above 2 px, so the 9 px was scatter from bad point-wise KLT matches. Temporal KLT is
  fine (70-90% survive per frame at up to 17 px flow). Stereo now uses SGBM disparity
  sampled at each corner: seq10 92k observations (was 39k), every frame has >= 53
  observations from tracks spanning >= 3 frames (median 122).
- 2026-11-28: `backend.py` v1 (all frames, LM, Huber 1 px, stereo poses as initial guess
  only, step 1 noise densities, gravity from mean world-frame specific force). 25 s per
  sequence in WSL. Offset estimate -12 ms on seq10 (matches the earlier measurement).
  ATE SE3 / RPE 1 s (mm), `eval/evaluate.py --metric`:

  | Seq | stereo | step 1 ESKF | VI-BA v1 |
  |---|---|---|---|
  | seq10 | 9.5 / 10.8 | 9.3 / 10.4 | 9.3 / **9.0** |
  | seq01 | 1.9 / 2.4 | 1.9 / 2.1 | **2.3** / 2.3 (scale 1.003 vs 0.995) |

  seq10 drift improves 13% but ATE does not move; seq01 regresses. Suspects, in order:
  the scale shift on seq01 (SGBM disparity bias or baseline; compare landmark depth with
  stereo-only BA), the hard-coded noise densities, and outlier landmarks (no
  reprojection-based rejection yet). Next: ablate on seq01 (stereo-only BA without IMU
  factors; then IMU on), and only then run all ten sequences.
- 2026-11-28: seq01 ablation (ATE SE3 / RPE 1 s mm, scale): stereo 1.9 / 2.4 (0.995);
  stereo-only BA 2.3 / 2.2 (1.003); + 3 px rejection 2.0 / 2.2 (1.001); VI-BA 2.3 / 2.3
  (1.003); VI-BA + rejection 2.0 / 2.2 (1.001). The regression comes from our visual
  front end, not the IMU: stereo-only BA is just as bad, and the IMU adds nothing on top.
  17% of observations are > 3 px off after the first solve, so the tracks are noisy.
  Rejection is now on by default (`--reject-px 3`). Next, for all sequences rather than
  seq10: front-end quality (subpixel disparity from SGBM is quantized to 1/16 px but
  sampled at the rounded pixel; refine per corner, or use KLT left->right seeded with the
  SGBM disparity), then IMU noise values, then all ten sequences.
- 2026-11-28: subpixel stereo (KLT left->right seeded by SGBM, row < 1 px, agrees with
  SGBM < 1 px). seq01: outliers after first solve 17% -> 8%, RPE 1 s 2.0 mm (best of all
  methods; stereo 2.4) but ATE 2.7 mm (stereo 1.9). Lower RPE with higher ATE = low-
  frequency drift: our tracks are short (median 6 frames) and never re-identify old
  landmarks, while ORB-SLAM3 matches against its map and closes loops. Structural next
  step for all sequences: long-term data association (descriptor matching of new
  corners against existing landmarks, loop-closure factors), not more per-frame tuning.
- 2026-11-28: long-term landmark re-identification added (`reid.py`, `frontend.py --init`):
  lost tracks keep their last stereo world point and ORB descriptor; new corners within
  15 px of a landmark's projection (initial stereo pose) and Hamming <= 40 with ratio 0.8
  reuse the old track id. Not yet evaluated. The first all-ten run (before reid) was
  stopped by Claude Code for low system memory after seq01-02 (seq03 back end cut off);
  run sequences one at a time with SEQS="seqNN" and few other apps open.
