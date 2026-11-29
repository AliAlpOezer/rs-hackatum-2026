# results

One folder per sequence, one TUM file per method (`timestamp_s tx ty tz qx qy qz qw`, `T_world_cam`):

```
seqNN/
  gt.txt                     ground truth, seconds (same for every run)
  <method>.txt               trajectory of one run
  logs/<method>.log|.yaml    ORB-SLAM3 console output + exact settings of that run
runs/<method>.md             what the run changed (README + summary of the raw run folder)
imu_fusion/                  ESKF training logs/params + compare plots
plots/                       compare_evo.py plot sets
```

`eval/benchmark.py results ...` scores every `seqNN/*.txt` except `gt.txt`.

## Method names

| Prefix | Run |
|---|---|
| `orbslam3_stereo` | ORB-SLAM3 stereo, stock settings |
| `orbslam3_si` | ORB-SLAM3 stereo-inertial, stock (seq01 lost tracking, missing) |
| `orbslam3_stereo_patch3` / `orbslam3_si_patch3` | with subpixel keypoint patch |
| `orbslam3_si_<variant>` | stereo-inertial with early VIBA (1.5/3 s) + initMinMotion 0.002 (`tracks/imu_fusion/notes.md`): `viba` = that alone, `nf2500`/`nf3000` = ORB features, `th35`/`th60` = stereo ThDepth, `fast15` = FAST 15/5, `nf3000_th60`, `nf3000_rep` (repeat), `nf3000_noviba` = stock VIBA 5/15, `stockcheck` (seq01 stock repeat) |
| `orbslam3_<run>_eskf` | ESKF IMU fusion on top of that run (`tracks/imu_fusion`) |
| `eskf`, `eskf_learned`, `eskf_trust` | ESKF steps 1-3 (`tracks/imu_fusion/notes.md`) |
| `<method>_smooth10[_gauss][_causal]` | 10-pose sliding-window mean of `<method>` (`tracks/smoothing/notes.md`) |
| `orbslam3_stereo_v0`, `orbslam3_si_v0`, `orbslam3_mono_inertial` | older seq01-only runs |
| `droid_mono` | DROID-SLAM monocular, stock `droid.pth`, 320x512, stride 2 (`tracks/droid_slam/run_droid.py`); no metric scale |
| `droid_stereo` / `droid_stereo_eskf` | DROID-SLAM stereo (metric via ZED baseline, rescaled from DROID's hardcoded 0.1 m), `--stereo` flag of the same runner; `_eskf` = loosely coupled IMU fusion on top (`tracks/imu_fusion/eskf.py`) |

New ORB-SLAM3 run: `ORB_SLAM3/run_euroc_color.sh -m <mode> ... ../orbslam3_runs/<name>` then
`python tracks/orbslam3/collect_run.py ../orbslam3_runs/<name>/<mode> orbslam3_<name>`.
