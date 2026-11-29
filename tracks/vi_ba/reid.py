"""Long-term landmark re-identification for the front end.

Lost tracks are kept as landmarks (world point from stereo depth and the initial pose,
plus an ORB descriptor). New corners are matched against landmarks that project within
RADIUS px in the current frame (using the initial pose) and whose descriptor is within
MAX_HAMMING; a match reuses the old track id, so the back end sees the same 3D point again.
"""

import cv2
import numpy as np

RADIUS = 15.0      # px, projection gate
MAX_HAMMING = 40   # of 256 bits
RATIO = 0.8        # best / second-best distance among gated candidates
ORB = cv2.ORB_create(edgeThreshold=31, patchSize=31)


def describe(img, pts):
    """ORB descriptors at pts (N,1,2); returns (descriptors (N,32) uint8, valid mask)."""
    kps = [cv2.KeyPoint(float(x), float(y), 31) for x, y in pts[:, 0]]
    kept, desc = ORB.compute(img, kps)
    out, ok = np.zeros((len(pts), 32), np.uint8), np.zeros(len(pts), bool)
    if desc is None:
        return out, ok
    pos = {(round(k.pt[0], 2), round(k.pt[1], 2)): i for i, k in enumerate(kept)}
    for i, (x, y) in enumerate(pts[:, 0]):
        j = pos.get((round(float(x), 2), round(float(y), 2)))
        if j is not None:
            out[i], ok[i] = desc[j], True
    return out, ok


class Landmarks:
    def __init__(self, fx, fy, cx, cy, w, h):
        self.K = (fx, fy, cx, cy)
        self.size = (w, h)
        self.ids, self.pw, self.desc = [], [], []

    def add(self, ids, p_world, desc):
        self.ids.extend(ids)
        self.pw.extend(p_world)
        self.desc.extend(desc)

    def match(self, pts, desc, valid, T_wc, exclude):
        """Old track id per new corner, or -1. Matched landmarks are removed from the store."""
        out = np.full(len(pts), -1)
        if not self.ids:
            return out
        fx, fy, cx, cy = self.K
        P = np.array(self.pw)
        T_cw = np.linalg.inv(T_wc)
        pc = P @ T_cw[:3, :3].T + T_cw[:3, 3]
        front = pc[:, 2] > 0.1
        uv = np.full((len(P), 2), -1e9)
        uv[front] = np.c_[fx * pc[front, 0] / pc[front, 2] + cx, fy * pc[front, 1] / pc[front, 2] + cy]
        D = np.array(self.desc)
        ids = np.array(self.ids)
        used = set()
        for i in np.flatnonzero(valid):
            cand = np.flatnonzero(np.linalg.norm(uv - pts[i, 0], axis=1) < RADIUS)
            cand = [c for c in cand if c not in used and ids[c] not in exclude]
            if not cand:
                continue
            ham = np.unpackbits(D[cand] ^ desc[i], axis=1).sum(1)
            order = np.argsort(ham)
            best = ham[order[0]]
            if best > MAX_HAMMING or (len(order) > 1 and best > RATIO * ham[order[1]]):
                continue
            used.add(cand[order[0]])
            out[i] = ids[cand[order[0]]]
        if used:
            keep = [k for k in range(len(ids)) if k not in used]
            self.ids = [self.ids[k] for k in keep]
            self.pw = [self.pw[k] for k in keep]
            self.desc = [self.desc[k] for k in keep]
        return out
