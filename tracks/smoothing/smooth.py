"""Sliding-window smoothing of an existing TUM trajectory.

    python tracks/smoothing/smooth.py results/seq01/orbslam3_si_nf3000.txt [more.txt ...]
        [--poses 10] [--kernel box|gauss] [--causal] [-o out.txt]

A person moves a handheld slowly and smoothly, so frame-to-frame jitter in the
estimated pose is mostly noise. Each output pose is the weighted mean of the
`--poses` neighbouring input poses (default 10, ~0.33 s at 30 Hz):

- translation: weighted arithmetic mean,
- rotation: weighted quaternion mean (Markley et al. 2007: eigenvector of
  sum w q q^T with the largest eigenvalue, sign-invariant).

At sequence ends the window is truncated.

`--causal` uses only the current and past poses (what a live device could do); it
adds a lag of about half the window. The default centered window has no lag but
needs future frames.

Output: TUM, T_world_cam, seconds, same timestamps as the input. Default path is
next to the input: <method>_smooth<N>[_gauss][_causal].txt.
"""

import argparse
from pathlib import Path

import numpy as np


def read_tum(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.loadtxt(path, comments="#", ndmin=2)
    data = data[np.argsort(data[:, 0], kind="stable")]
    return data[:, 0], data[:, 1:4], data[:, 4:8]  # t, xyz, qxyzw


def write_tum(path: Path, t: np.ndarray, p: np.ndarray, q: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for ti, pi, qi in zip(t, p, q):
            f.write(f"{ti:.9f} " + " ".join(f"{v:.9f}" for v in (*pi, *qi)) + "\n")


def quat_mean(q: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted mean of unit quaternions (N, 4); invariant to q vs -q."""
    m = (q * w[:, None]).T @ q
    _, vecs = np.linalg.eigh(m)
    mean = vecs[:, -1]
    return mean if mean[3] >= 0 else -mean


def smooth(p: np.ndarray, q: np.ndarray, poses: int = 10, kernel: str = "box",
           causal: bool = False) -> tuple[np.ndarray, np.ndarray]:
    n = len(p)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    # Offsets of the window relative to the current pose, e.g. 10 poses -> -5..+4.
    offsets = np.arange(-(poses - 1), 1) if causal else np.arange(poses) - poses // 2
    # Gaussian: window spans about +-2 sigma (centered) or 2 sigma back (causal).
    sigma = max(poses - 1, 1) / 2 if causal else max(poses, 2) / 4
    kernel_w = np.exp(-0.5 * (offsets / sigma) ** 2) if kernel == "gauss" else np.ones(poses)

    p_out = np.empty_like(p)
    q_out = np.empty_like(q)
    for i in range(n):
        idx = i + offsets
        keep = (idx >= 0) & (idx < n)  # truncate at the sequence ends
        idx, w = idx[keep], kernel_w[keep]
        w = w / w.sum()
        p_out[i] = w @ p[idx]
        q_out[i] = quat_mean(q[idx], w)
    return p_out, q_out


def default_out(src: Path, poses: int, kernel: str, causal: bool) -> Path:
    name = f"{src.stem}_smooth{poses}"
    if kernel == "gauss":
        name += "_gauss"
    if causal:
        name += "_causal"
    return src.with_name(name + ".txt")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traj", type=Path, nargs="+", help="results/<seq>/<method>.txt")
    ap.add_argument("--poses", type=int, default=10, help="window length in poses (default 10)")
    ap.add_argument("--kernel", choices=("box", "gauss"), default="box", help="weighting inside the window")
    ap.add_argument("--causal", action="store_true", help="use only past poses (live-capable, adds lag)")
    ap.add_argument("-o", "--out", type=Path, help="output path (only with a single input)")
    args = ap.parse_args()

    if args.poses < 1:
        ap.error("--poses must be >= 1")
    if args.out and len(args.traj) > 1:
        ap.error("-o works with a single input only")
    for src in args.traj:
        if src.stem == "gt":
            print(f"skip {src} (ground truth)")
            continue
        t, p, q = read_tum(src)
        p_s, q_s = smooth(p, q, args.poses, args.kernel, args.causal)
        dst = args.out or default_out(src, args.poses, args.kernel, args.causal)
        write_tum(dst, t, p_s, q_s)
        shift = np.linalg.norm(p_s - p, axis=1)
        print(f"{src} -> {dst}  ({len(t)} poses, mean shift {shift.mean() * 100:.2f} cm, "
              f"max {shift.max() * 100:.2f} cm)")


if __name__ == "__main__":
    main()
