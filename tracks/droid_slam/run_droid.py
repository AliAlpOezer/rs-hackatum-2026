"""Run monocular DROID-SLAM on an EuRoC-layout sequence, write a TUM trajectory (T_world_cam, seconds).

Run with the DROID-SLAM venv python, e.g.
  cd DROID-SLAM && .venv/bin/python ../rs-hackatum-2026/tracks/droid_slam/run_droid.py \
      ../rs-hackatum-2026/data/euroc/seq01 ../rs-hackatum-2026/results/seq01/droid_mono.txt
"""
import argparse
import glob
import json
import os
import sys
import time
from argparse import Namespace

import cv2
import numpy as np
import torch

def load_frames(seq, size):
    cal = json.load(open(os.path.join(seq, "calibration.json")))["left"]  # rectified, no distortion
    sx, sy = size[1] / cal["width"], size[0] / cal["height"]
    intr = torch.as_tensor([cal["fx"] * sx, cal["fy"] * sy, cal["cx"] * sx, cal["cy"] * sy])
    files = sorted(glob.glob(os.path.join(seq, "mav0/cam0/data/*.png")))
    tstamps = np.array([int(os.path.basename(f)[:-4]) * 1e-9 for f in files])
    return files, tstamps, intr, size


def stream(files, intr, size, step=1, stereo=False):
    for t in range(0, len(files), step):
        fs = [files[t]] + ([files[t].replace("cam0", "cam1")] if stereo else [])  # already rectified
        imgs = [cv2.resize(cv2.imread(f), (size[1], size[0])) for f in fs]
        yield t, torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float(), intr


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seq")
    p.add_argument("out")
    p.add_argument("--droid-root", default="/home/jonas/hackatum/DROID-SLAM")
    p.add_argument("--weights", default=None)
    p.add_argument("--buffer", type=int, default=256)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--size", type=int, nargs=2, default=[320, 512], metavar=("H", "W"),
                   help="network input, multiples of 8; 1.6 aspect matches the 960x600 ZED frames")
    p.add_argument("--stereo", action="store_true", help="metric scale from the ZED baseline")
    a = p.parse_args()

    sys.path.append(os.path.join(a.droid_root, "droid_slam"))
    from droid import Droid  # noqa: E402

    torch.multiprocessing.set_start_method("spawn")
    files, tstamps, intr, size = load_frames(a.seq, tuple(a.size))
    args = Namespace(
        weights=a.weights or os.path.join(a.droid_root, "droid.pth"), buffer=a.buffer, image_size=list(size),
        disable_vis=True, stereo=a.stereo, upsample=False, asynchronous=False,
        beta=0.3, filter_thresh=2.4, warmup=15, keyframe_thresh=3.0,
        frontend_thresh=17.5, frontend_window=20, frontend_radius=2, frontend_nms=1,
        backend_thresh=24.0, backend_radius=2, backend_nms=2,
        frontend_device="cuda", backend_device="cuda",
    )
    t_start = time.time()
    droid = Droid(args)
    for t, img, k in stream(files, intr, size, a.stride, a.stereo):
        droid.track(t, img, intrinsics=k)
    traj = droid.terminate(stream(files, intr, size, 1, a.stereo))  # [N, 7] tx ty tz qx qy qz qw, camera-to-world

    if a.stereo:  # DROID hardcodes a 0.1 m baseline (projective_ops.py, droid_kernels.cu); rescale to the real one
        base = json.load(open(os.path.join(a.seq, "calibration.json")))["baseline_m"]
        traj[:, :3] *= base / 0.1
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savetxt(a.out, np.column_stack([tstamps[: len(traj)], traj]), fmt="%.9f")
    info = dict(vars(a), out=str(a.out), poses=len(traj), runtime_s=round(time.time() - t_start, 1),
                gpu_peak_mb=round(torch.cuda.max_memory_allocated() / 2**20))
    json.dump(info, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    print(f"wrote {len(traj)} poses -> {a.out} ({info['runtime_s']} s)")
