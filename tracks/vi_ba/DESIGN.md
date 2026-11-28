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
