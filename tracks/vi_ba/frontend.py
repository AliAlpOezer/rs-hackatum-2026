"""Stereo KLT front end: feature tracks with left/right pixel observations per frame.

    python tracks/vi_ba/frontend.py "G:/My Drive/dataset_extracted/seq10" ../vi_ba_work/seq10

Writes <out>/tracks.npz (plus copies of imu.csv and calibration.json): t (frame times, s), and per observation frame, track, uL, uR, v.
Images are rectified with zero distortion (calibration.json), so a stereo match must lie
on the same row.
"""

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

MAX_CORNERS = 300
MIN_TRACKS = 150
MIN_DIST = 20
FB_MAX = 0.5      # px, forward-backward KLT error
RANSAC_PX = 2.0   # px, temporal fundamental-matrix inlier threshold
MIN_DISP = 1.0    # px, ~18 m depth at fx 370, baseline 5 cm
LK = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def klt(a, b, pts):
    """Track pts from image a to b with a forward-backward check; returns (new pts, ok mask)."""
    if len(pts) == 0:
        return pts, np.zeros(0, bool)
    p1, s1, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None, **LK)
    p0, s0, _ = cv2.calcOpticalFlowPyrLK(b, a, p1, None, **LK)
    ok = (s1[:, 0] == 1) & (s0[:, 0] == 1) & (np.linalg.norm(p0 - pts, axis=2)[:, 0] < FB_MAX)
    return p1, ok


SGBM = cv2.StereoSGBM_create(minDisparity=0, numDisparities=64, blockSize=5, P1=8 * 25, P2=32 * 25,
                             disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
                             mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def stereo(left, right, pts):
    """Disparity at each left point from semi-global matching along rows; returns (uR, ok).

    Point-wise KLT left->right failed its forward-backward check on about half the corners
    even in slow frames (DESIGN.md); SGBM uses the rectification directly.
    """
    disp = SGBM.compute(left, right).astype(np.float32) / 16.0
    x = np.clip(np.round(pts[:, 0, 0]).astype(int), 0, left.shape[1] - 1)
    y = np.clip(np.round(pts[:, 0, 1]).astype(int), 0, left.shape[0] - 1)
    d = disp[y, x]
    ok = d > MIN_DISP
    # subpixel refinement: KLT left->right seeded with the SGBM disparity, kept only if it
    # stays on the row and agrees with SGBM
    seed = pts.copy()
    seed[:, 0, 0] -= np.where(ok, d, 0)
    pr, s, _ = cv2.calcOpticalFlowPyrLK(left, right, pts, seed, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                                        **{**LK, "maxLevel": 1})
    dk = pts[:, 0, 0] - pr[:, 0, 0]
    ok &= (s[:, 0] == 1) & (np.abs(pr[:, 0, 1] - pts[:, 0, 1]) < 1.0) & (np.abs(dk - d) < 1.0)
    return pts[:, 0, 0] - dk, ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("seq", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()

    t = np.loadtxt(a.seq / "timestamps.csv", delimiter=",", skiprows=1) / 1e3
    cl, cr = cv2.VideoCapture(str(a.seq / "left.mp4")), cv2.VideoCapture(str(a.seq / "right.mp4"))
    obs = []  # (frame, track, uL, uR, v)
    prev, pts, ids, next_id = None, np.zeros((0, 1, 2), np.float32), np.zeros(0, int), 0
    for f in range(len(t)):
        okl, L = cl.read()
        okr, Rr = cr.read()
        if not (okl and okr):
            raise SystemExit(f"video ended at frame {f}, timestamps has {len(t)}")
        L, Rr = cv2.cvtColor(L, cv2.COLOR_BGR2GRAY), cv2.cvtColor(Rr, cv2.COLOR_BGR2GRAY)
        if prev is not None and len(pts):
            pts, ok = klt(prev, L, pts)
            if ok.sum() >= 8:  # geometric outlier check between consecutive frames
                _, inl = cv2.findFundamentalMat(prev_pts[ok], pts[ok], cv2.FM_RANSAC, RANSAC_PX, 0.999)
                if inl is not None:
                    ok[np.flatnonzero(ok)[inl[:, 0] == 0]] = False
            pts, ids = pts[ok], ids[ok]
        if len(pts) < MIN_TRACKS:
            mask = np.full(L.shape, 255, np.uint8)
            for x, y in pts[:, 0]:
                cv2.circle(mask, (int(x), int(y)), MIN_DIST, 0, -1)
            new = cv2.goodFeaturesToTrack(L, MAX_CORNERS - len(pts), 0.01, MIN_DIST, mask=mask)
            if new is not None:
                pts = np.concatenate([pts, new.astype(np.float32)])
                ids = np.concatenate([ids, np.arange(next_id, next_id + len(new))])
                next_id += len(new)
        uR, ok = stereo(L, Rr, pts)
        for k in np.flatnonzero(ok):
            obs.append((f, ids[k], pts[k, 0, 0], uR[k], pts[k, 0, 1]))
        prev, prev_pts = L, pts.copy()
        if f % 100 == 0:
            print(f"frame {f}: {len(pts)} tracks, {ok.sum()} stereo")
    o = np.array(obs)
    a.out.mkdir(parents=True, exist_ok=True)
    for name in ("imu.csv", "calibration.json"):  # the WSL back end cannot read G:
        shutil.copyfile(a.seq / name, a.out / name)
    np.savez_compressed(a.out / "tracks.npz", t=t, frame=o[:, 0].astype(int), track=o[:, 1].astype(int),
                        uL=o[:, 2], uR=o[:, 3], v=o[:, 4])
    lens = np.bincount(o[:, 1].astype(int))
    lens = lens[lens > 0]
    print(f"{len(o)} observations, {len(lens)} tracks, median length {np.median(lens):.0f} frames, "
          f"median disparity {np.median(o[:, 2] - o[:, 3]):.1f} px")


if __name__ == "__main__":
    main()
