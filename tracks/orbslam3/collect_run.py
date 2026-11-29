"""Copy one run_euroc_color.sh run into the per-sequence results layout.

    python tracks/orbslam3/collect_run.py <mode_dir> <prefix> [--results results]

<mode_dir> is what ORB_SLAM3/run_euroc_color.sh writes, e.g. ../orbslam3_runs/si_nf3000/stereo_inertial,
holding seqNN/{f_seqNN.txt, gt_s.txt, seqNN.log, seqNN.yaml}, README.md and summary.txt. Per sequence:

    f_seqNN.txt        -> <results>/seqNN/<prefix>.txt        (TUM, T_world_cam, s)
    seqNN.log / .yaml  -> <results>/seqNN/logs/<prefix>.log / .yaml
    gt_s.txt           -> <results>/seqNN/gt.txt              (only if missing; GT is the same for every run)

README.md + summary.txt -> <results>/runs/<prefix>.md. Keyframe files (kf_*) are dropped.
Sequences with an empty or missing f_ file are skipped (tracking failed).
"""

import argparse
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode_dir", type=Path)
    ap.add_argument("prefix", help="method name, e.g. orbslam3_si_nf3000")
    ap.add_argument("--results", type=Path, default=Path("results"))
    a = ap.parse_args()

    for seq_dir in sorted(a.mode_dir.glob("seq*/")):
        seq = seq_dir.name
        out = a.results / seq
        f = seq_dir / f"f_{seq}.txt"
        if not f.is_file() or f.stat().st_size == 0:
            print(f"skip {seq}: no {f}")
            continue
        (out / "logs").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, out / f"{a.prefix}.txt")
        for ext in ("log", "yaml"):
            src = seq_dir / f"{seq}.{ext}"
            if src.is_file():
                shutil.copyfile(src, out / "logs" / f"{a.prefix}.{ext}")
        gt = seq_dir / "gt_s.txt"
        if gt.is_file() and not (out / "gt.txt").exists():
            shutil.copyfile(gt, out / "gt.txt")
        print(f"{seq}: {a.prefix}.txt")

    parts = [f"# {a.prefix}\n\nSource: `{a.mode_dir}`\n"]
    if (a.mode_dir / "summary.txt").is_file():
        parts.append("## Summary\n\n```\n" + (a.mode_dir / "summary.txt").read_text().rstrip() + "\n```\n")
    if (a.mode_dir / "README.md").is_file():
        parts.append("## Run README\n\n" + (a.mode_dir / "README.md").read_text())
    (a.results / "runs").mkdir(parents=True, exist_ok=True)
    (a.results / "runs" / f"{a.prefix}.md").write_text("\n".join(parts))


if __name__ == "__main__":
    main()
