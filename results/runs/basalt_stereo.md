# basalt_stereo

Source: `/home/jonas/hackatum/basalt_runs/latest/stereo`

## Summary

```
seq01 600/600 frames, ATE 0.0025 m
seq02 599/599 frames, ATE 0.0026 m
seq03 600/600 frames, ATE 0.0034 m
seq04 601/601 frames, ATE 0.0044 m
seq05 601/601 frames, ATE 0.0040 m
seq06 600/600 frames, ATE 0.0062 m
seq07 601/601 frames, ATE 0.0042 m
seq08 601/601 frames, ATE 0.0040 m
seq09 601/601 frames, ATE 0.0071 m
seq10 600/600 frames, ATE 3.8157 m
```

## Run README

# Basalt results: stereo

One folder per sequence:

| File | Content |
|------|---------|
| `f_<seq>.txt`     | **Left camera** pose of every processed frame (T_world_cam0), same frame as ORB-SLAM3's f_ files. |
| `f_imu_<seq>.txt` | Raw Basalt output: **IMU/body** pose of every frame (T_world_imu). |
| `gt.txt`          | Ground truth, copied unchanged from `dataset_extracted/<seq>/trajectory.txt`. Timestamps in **milliseconds**. |
| `gt_s.txt`        | Same ground truth with timestamps converted to **seconds**, matching f_ files. Use this one for evaluation. |
| `ate.json`        | Basalt's own ATE (position RMSE after SE3 alignment) vs `mav0/state_groundtruth_estimate0`. |
| `calib.json`      | Basalt calibration generated from `mav0/*/sensor.yaml` + IMU noise overrides. |
| `config.json`     | Exact Basalt VIO config used for the run. |
| `<seq>.log`       | Full basalt_vio console output. |

All trajectory files are TUM format: `timestamp[s] tx ty tz qx qy qz qw`.

- Basalt has no keyframe trajectory output and no loop closure (pure odometry), so there is no kf_ file.
- Basalt world frame is gravity aligned (z up) for stereo_inertial; align before comparing (SE3).
- Basalt never drops frames from the output: every frame it processed has a pose.

Example evaluation with evo:

    evo_ape tum seq01/gt_s.txt seq01/f_seq01.txt -a --plot
