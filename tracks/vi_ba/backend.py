"""Batch visual-inertial bundle adjustment over a whole sequence (GTSAM, run in WSL).

    uv run --python 3.12 --with gtsam --with scipy python tracks/vi_ba/backend.py \\
        ../vi_ba_work/seq10 results/results_euroc_color/stereo/f_seq10.txt results/seq10/vi_ba.txt

<work> holds tracks.npz, imu.csv and calibration.json from frontend.py. The stereo
trajectory (TUM T_world_cam) is only the initial guess. Output: TUM T_world_cam.
"""

import argparse
import json
from pathlib import Path

import gtsam
import numpy as np
from gtsam.symbol_shorthand import B, L, V, X
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

MIN_TRACK = 3        # frames a track must span to enter the graph
MAX_DEPTH = 8.0      # m, drop far landmarks (disparity < ~2.3 px)
PIX_SIGMA = 1.0      # px
HUBER_K = 1.345
GYRO, ACCEL = 2e-3, 2e-2            # continuous noise densities (step 1 defaults)
GYRO_WALK, ACCEL_WALK = 1e-4, 1e-3


def to_T(p, q):
    T = np.eye(4)
    T[:3, :3] = R.from_quat(q).as_matrix()
    T[:3, 3] = p
    return T


def estimate_offset(t_imu, gyr, t_cam, q_cam, rng=0.05, step=0.0005):
    """Seconds to subtract from IMU stamps so |gyro| lines up with the stereo rotation rate."""
    r = R.from_quat(q_cam)
    dt = np.diff(t_cam)
    ts, ws = (t_cam[1:] + t_cam[:-1]) / 2, (r[1:] * r[:-1].inv()).magnitude() / dt
    gn = np.linalg.norm(gyr, axis=1)
    m = (ts > t_imu[0] + rng) & (ts < t_imu[-1] - rng)
    return max((np.corrcoef(np.interp(ts[m] + o, t_imu, gn), ws[m])[0, 1], o)
               for o in np.arange(-rng, rng + 1e-9, step))[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("work", type=Path)
    ap.add_argument("init", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--no-imu", action="store_true", help="stereo-only BA (ablation)")
    ap.add_argument("--reject-px", type=float, default=3.0, help="drop observations above this after a first solve; 0 = off")
    a = ap.parse_args()

    z = np.load(a.work / "tracks.npz")
    t = z["t"]
    cal = json.loads((a.work / "calibration.json").read_text())
    c = cal["left"]
    K = gtsam.Cal3_S2Stereo(c["fx"], c["fy"], 0.0, c["cx"], c["cy"], cal["baseline_m"])
    T_c_b = np.array(cal["imu_to_left_camera"]["matrix_4x4_rowmajor"]).reshape(4, 4)
    T_b_c = np.linalg.inv(T_c_b)
    imu = np.genfromtxt(a.work / "imu.csv", delimiter=",", names=True)
    t_imu = imu["timestamp_ms"] / 1e3
    acc = np.c_[imu["ax"], imu["ay"], imu["az"]]
    gyr = np.deg2rad(np.c_[imu["gx"], imu["gy"], imu["gz"]])

    # initial camera poses at frame times
    init = np.loadtxt(a.init)
    q = np.clip(t, init[0, 0], init[-1, 0])
    p0 = np.stack([np.interp(q, init[:, 0], init[:, k]) for k in (1, 2, 3)], 1)
    r0 = Slerp(init[:, 0], R.from_quat(init[:, 4:8]))(q)
    T_wc0 = [to_T(p0[i], r0[i].as_quat()) for i in range(len(t))]
    T_wb0 = [T @ T_c_b for T in T_wc0]

    offset = estimate_offset(t_imu, gyr, init[:, 0], init[:, 4:8])
    t_imu = t_imu - offset
    # gravity in the stereo world frame: mean world-frame specific force is -g
    Rwb = Slerp(t, R.from_matrix(np.array([T[:3, :3] for T in T_wb0])))(np.clip(t_imu, t[0], t[-1]))
    g_w = -Rwb.apply(acc).mean(0)
    g_w *= 9.81 / np.linalg.norm(g_w)
    print(f"offset {offset * 1e3:+.1f} ms, |g| fixed 9.81, g_w {np.round(g_w, 3)}")

    params = gtsam.PreintegrationCombinedParams(g_w)
    params.setGyroscopeCovariance(np.eye(3) * GYRO**2)
    params.setAccelerometerCovariance(np.eye(3) * ACCEL**2)
    params.setIntegrationCovariance(np.eye(3) * 1e-8)
    params.setBiasOmegaCovariance(np.eye(3) * GYRO_WALK**2)
    params.setBiasAccCovariance(np.eye(3) * ACCEL_WALK**2)

    graph, vals = gtsam.NonlinearFactorGraph(), gtsam.Values()
    vel0 = np.gradient(np.array([T[:3, 3] for T in T_wb0]), t, axis=0)
    for i, T in enumerate(T_wb0):
        vals.insert(X(i), gtsam.Pose3(T))
        if not a.no_imu:
            vals.insert(V(i), vel0[i])
            vals.insert(B(i), gtsam.imuBias.ConstantBias())
    graph.add(gtsam.PriorFactorPose3(X(0), gtsam.Pose3(T_wb0[0]), gtsam.noiseModel.Isotropic.Sigma(6, 1e-4)))
    if not a.no_imu:
      graph.add(gtsam.PriorFactorVector(V(0), vel0[0], gtsam.noiseModel.Isotropic.Sigma(3, 0.1)))
      graph.add(gtsam.PriorFactorConstantBias(B(0), gtsam.imuBias.ConstantBias(),
                                            gtsam.noiseModel.Diagonal.Sigmas(np.r_[[0.2] * 3, [0.02] * 3])))

    for i in range(0 if a.no_imu else len(t) - 1):
        pim = gtsam.PreintegratedCombinedMeasurements(params, gtsam.imuBias.ConstantBias())
        m = np.flatnonzero((t_imu >= t[i]) & (t_imu < t[i + 1]))
        ts = np.r_[t[i], t_imu[m], t[i + 1]]
        for k in range(len(ts) - 1):  # zero-order hold on the latest sample
            j = m[max(0, k - 1)] if len(m) else np.searchsorted(t_imu, t[i]) - 1
            if ts[k + 1] > ts[k]:
                pim.integrateMeasurement(acc[j], gyr[j], ts[k + 1] - ts[k])
        graph.add(gtsam.CombinedImuFactor(X(i), V(i), X(i + 1), V(i + 1), B(i), B(i + 1), pim))

    noise = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(HUBER_K),
                                           gtsam.noiseModel.Isotropic.Sigma(3, PIX_SIGMA))
    body_P_cam = gtsam.Pose3(T_b_c)
    fr, tr, uL, uR, v = z["frame"], z["track"], z["uL"], z["uR"], z["v"]
    span = np.bincount(tr)
    n_lm = n_obs = 0
    for k in np.unique(tr[span[tr] >= MIN_TRACK]):
        idx = np.flatnonzero(tr == k)
        i0 = idx[0]
        zc = c["fx"] * cal["baseline_m"] / (uL[i0] - uR[i0])
        if zc > MAX_DEPTH:
            continue
        pc = np.array([(uL[i0] - c["cx"]) * zc / c["fx"], (v[i0] - c["cy"]) * zc / c["fy"], zc, 1.0])
        vals.insert(L(k), (T_wc0[fr[i0]] @ pc)[:3])
        for i in idx:
            graph.add(gtsam.GenericStereoFactor3D(gtsam.StereoPoint2(uL[i], uR[i], v[i]), noise,
                                                  X(fr[i]), L(k), K, body_P_cam))
        n_lm += 1
        n_obs += len(idx)
    print(f"{len(t)} frames, {n_lm} landmarks, {n_obs} stereo factors")

    lm = gtsam.LevenbergMarquardtParams()
    lm.setMaxIterations(a.iters)
    print(f"error before {graph.error(vals):.4g}")
    res = gtsam.LevenbergMarquardtOptimizer(graph, vals, lm).optimize()
    print(f"error after  {graph.error(res):.4g}")
    if a.reject_px > 0:  # drop stereo observations that stay far off after the first solve
        g2, dropped = gtsam.NonlinearFactorGraph(), 0
        for k in range(graph.size()):
            f = graph.at(k)
            if isinstance(f, gtsam.GenericStereoFactor3D) and                     np.linalg.norm(f.unwhitenedError(res)) > a.reject_px:
                dropped += 1
                continue
            g2.add(f)
        res = gtsam.LevenbergMarquardtOptimizer(g2, res, lm).optimize()
        print(f"dropped {dropped} observations > {a.reject_px} px, error {g2.error(res):.4g}")

    rows = []
    for i in range(len(t)):
        T = res.atPose3(X(i)).matrix() @ T_b_c
        rows.append(np.r_[t[i], T[:3, 3], R.from_matrix(T[:3, :3]).as_quat()])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(a.out, np.array(rows), fmt="%.9f")
    if a.no_imu:
        return
    b = res.atConstantBias(B(len(t) - 1))
    print(f"final bias acc {np.round(b.accelerometer(), 3)} gyro {np.round(b.gyroscope(), 4)}")


if __name__ == "__main__":
    main()
