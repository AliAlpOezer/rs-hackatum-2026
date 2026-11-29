"""Score one or more ORB-SLAM3 runs against results/seqNN/gt.txt with evo.

    uv run python tracks/imu_fusion/eval_runs.py <prefix> [<prefix> ...] [--results results]

<prefix> is a method name, e.g. orbslam3_si_viba: reads results/seqNN/<prefix>.txt and
results/seqNN/logs/<prefix>.log (see tracks/orbslam3/collect_run.py). Per sequence: ATE (SE3-aligned, mm), RPE 1 s translation
(mm), tracked poses and how often VIBA 1 / VIBA 2 fired. Last row is the mean over sequences.
"""

import argparse
import copy
from pathlib import Path

import numpy as np
from evo.core import metrics, sync
from evo.tools import file_interface


def score(seq_dir: Path, prefix: str):
    est_f, gt_f, log_f = seq_dir / f"{prefix}.txt", seq_dir / "gt.txt", seq_dir / "logs" / f"{prefix}.log"
    if not est_f.is_file() or est_f.stat().st_size == 0:
        return None
    gt = file_interface.read_tum_trajectory_file(str(gt_f))
    est = file_interface.read_tum_trajectory_file(str(est_f))
    gt, est = sync.associate_trajectories(gt, est, max_diff=0.01)
    est = copy.deepcopy(est)
    est.align(gt, correct_scale=False)
    ape = metrics.APE(metrics.PoseRelation.translation_part)
    ape.process_data((gt, est))
    rpe = metrics.RPE(metrics.PoseRelation.translation_part, delta=30,  # 30 fps -> 1 s
                      delta_unit=metrics.Unit.frames, all_pairs=False)
    rpe.process_data((gt, est))
    log = log_f.read_text(errors="ignore") if log_f.exists() else ""
    return dict(ate=1e3 * ape.get_statistic(metrics.StatisticsType.rmse),
                rpe=1e3 * rpe.get_statistic(metrics.StatisticsType.rmse),
                n=est.num_poses, v1=log.count("start VIBA 1"), v2=log.count("start VIBA 2"),
                resets=log.count("Not enough motion"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("prefixes", nargs="+")
    ap.add_argument("--results", type=Path, default=Path("results"))
    a = ap.parse_args()
    for run in a.prefixes:
        print(f"\n## {run}\n\n| seq | ATE mm | RPE 1 s mm | poses | VIBA1/2 | resets |\n|---|---|---|---|---|---|")
        rows = []
        for seq in sorted(a.results.glob("seq*/")):
            r = score(seq, run)
            if r is None:
                print(f"| {seq.name} | FAILED | | | | |")
                continue
            rows.append(r)
            print(f"| {seq.name} | {r['ate']:.2f} | {r['rpe']:.2f} | {r['n']} | {r['v1']}/{r['v2']} | {r['resets']} |")
        if rows:
            print(f"| mean | {np.mean([r['ate'] for r in rows]):.2f} | {np.mean([r['rpe'] for r in rows]):.2f} "
                  f"| {sum(r['n'] for r in rows)} | {sum(r['v1'] > 0 for r in rows)}/{sum(r['v2'] > 0 for r in rows)} "
                  f"| {sum(r['resets'] for r in rows)} |")


if __name__ == "__main__":
    main()
