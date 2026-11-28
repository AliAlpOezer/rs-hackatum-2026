# smoothing

Post-processing of existing trajectories: `smooth.py` replaces each pose with the mean of a
sliding window of 10 poses (~0.33 s at 30 Hz). Translation is averaged directly; rotation uses
the weighted quaternion mean (Markley 2007). The idea: a person moves the handheld slowly and
smoothly, so frame-to-frame jitter should be noise.

```
uv run python tracks/smoothing/smooth.py results/seq*/orbslam3_si_nf3000.txt [--kernel gauss] [--causal] [--poses 10]
# -> results/<seq>/orbslam3_si_nf3000_smooth10[_gauss][_causal].txt
```

- `box` (default): equal weights, centered window (-5..+4 poses).
- `gauss`: Gaussian weights, sigma = window/4.
- `causal`: only the current and 9 past poses (live-capable), lags by ~half a window.

## 2026-11-28: 10-pose window on seq01-10

Three base methods, `eval/evaluate.py --metric`, medians over seq01-10, "better" = sequences
where SE(3) ATE beat the unsmoothed run.

| method | ATE SE3 [m] | RPE 1 s [m] | better |
|---|---|---|---|
| orbslam3_si_nf3000 | 0.0017 | 0.0019 | - |
| + smooth10 | 0.0020 | 0.0024 | 0/10 |
| + smooth10_gauss | 0.0016 | 0.0018 | 3/10 |
| + smooth10_causal | 0.0114 | 0.0157 | 0/10 |
| orbslam3_stereo | 0.0016 | 0.0016 | - |
| + smooth10 | 0.0021 | 0.0026 | 0/10 |
| + smooth10_gauss | 0.0016 | 0.0019 | 5/10 |
| + smooth10_causal | 0.0114 | 0.0157 | 0/10 |
| orbslam3_si_nf3000_eskf | 0.0016 | 0.0017 | - |
| + smooth10 | 0.0020 | 0.0024 | 0/10 |
| + smooth10_gauss | 0.0016 | 0.0018 | 3/10 |
| + smooth10_causal | 0.0114 | 0.0157 | 0/10 |

Findings:
- Smoothing doesn't help. ORB-SLAM3 is already at ~1.6 mm ATE and its jitter is below
  the real motion, so a box window cuts off real motion and makes ATE/RPE worse.
- The Gaussian kernel comes out about even (median unchanged, wins on 3-5 of 10 sequences).
- The causal version is ~7x worse: its ~5-frame lag dominates at these motion speeds.
  It isn't usable live without lag compensation (e.g. extrapolating with velocity or IMU).
- Earlier seconds-based test (seq01, centered box): 0.2 s -> ATE 2.5 mm, 0.5 s -> 3.2 mm,
  1.0 s -> 8.7 mm against 1.6 mm unsmoothed. Wider windows get monotonically worse.

Next: try it on noisier methods (spatial-ai / learned VO), where the jitter is likely
larger than the motion.
