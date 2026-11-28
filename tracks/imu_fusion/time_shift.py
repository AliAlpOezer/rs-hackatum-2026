"""Does a constant time shift of our poses lower ATE against R&S ground truth?

Reads each estimate's pose at t - d (linear position, slerp rotation) and reports it at t,
for d in a sweep. Per sequence it prints the best d; then it checks whether one global d
generalizes by leave-one-sequence-out: d is picked on nine sequences, scored on the tenth.

    python tracks/imu_fusion/time_shift.py "G:/My Drive/dataset_extracted" results
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from score import METHODS, score

SHIFTS_MS = np.arange(-20, 20.5, 0.5)


def shifted(est, d):
    t = est[:, 0]
    q = np.clip(t - d, t[0], t[-1])
    p = np.stack([np.interp(q, t, est[:, k]) for k in (1, 2, 3)], 1)
    r = Slerp(t, R.from_quat(est[:, 4:8]))(q).as_quat()
    return np.column_stack([t, p, r])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("gt_dir", type=Path)
    ap.add_argument("results", type=Path)
    ap.add_argument("--methods", nargs="+", default=["orbslam3_stereo", "eskf"])
    a = ap.parse_args()

    for m in a.methods:
        seqs, table = [], []  # table[i][j] = ATE of seq i at shift j
        for gt_path in sorted(a.gt_dir.glob("seq*/trajectory.txt")):
            f = a.results / METHODS[m].format(seq=gt_path.parent.name)
            if not f.exists():
                continue
            gt = np.loadtxt(gt_path)
            gt[:, 0] /= 1e3
            est = np.loadtxt(f)
            seqs.append(gt_path.parent.name)
            table.append([score(gt, shifted(est, d / 1e3))["ate"] for d in SHIFTS_MS])
        A = np.array(table)
        z = int(np.argmin(np.abs(SHIFTS_MS)))
        print(f"\n## {m}: ATE SE3 mm\n")
        print("| Seq | no shift | best shift | ATE at best | LOO shift | ATE at LOO |")
        print("|---|---|---|---|---|---|")
        loo = []
        for i, s in enumerate(seqs):
            b = int(np.argmin(A[i]))
            j = int(np.argmin(np.delete(A, i, 0).mean(0)))  # global shift chosen without seq i
            loo.append(A[i, j])
            print(f"| {s} | {A[i, z]:.2f} | {SHIFTS_MS[b]:+.1f} ms | {A[i, b]:.2f} | {SHIFTS_MS[j]:+.1f} ms | {A[i, j]:.2f} |")
        g = int(np.argmin(A.mean(0)))
        print(f"| mean | {A[:, z].mean():.2f} | global {SHIFTS_MS[g]:+.1f} ms | {A[:, g].mean():.2f} | | {np.mean(loo):.2f} |")


if __name__ == "__main__":
    main()
