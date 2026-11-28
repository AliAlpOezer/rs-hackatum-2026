#!/usr/bin/env bash
# ESKF on an ORB-SLAM3 stereo-inertial run, then evo comparison plots.
# Usage: tracks/imu_fusion/run_si_fusion.sh [run] [raw_root] [out_dir]
#   run:      results/<run>/stereo_inertial/seqNN/f_seqNN.txt is the ESKF input (default si_nf3000)
#   raw_root: R&S recordings with seqNN/{imu.csv,calibration.json,trajectory.txt} (default ../dataset_extracted)
#   out_dir:  plots + compare.md (default results/plots/si-sif-<run>-<run>f)
# Writes results/seqNN/orbslam3-<run>-imu-fusion.txt and compares stereo_inertial, si_fusion,
# <run> and <run>_fusion. Extra ESKF flags via ESKF_ARGS (e.g. ESKF_ARGS="--pos 4e-3").
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
RUN="${1:-si_nf3000}"
RAW="$(realpath "${2:-$ROOT/../dataset_extracted}")"
OUT="${3:-results/plots/si-sif-${RUN}-${RUN}f}"
ESKF_ARGS="${ESKF_ARGS:-}"
FUSED="orbslam3-${RUN}-imu-fusion.txt"

JOBS="${JOBS:-$(nproc)}"
LOGS="results/plots/logs_${RUN}"
mkdir -p "$LOGS"
eskf_one() {
    seq="$1"
    in="results/$RUN/stereo_inertial/$seq/f_${seq}.txt"
    [ -s "$in" ] || { echo "skip $seq: no $in"; return 0; }
    # CPU torch only: the default PyPI wheel pulls several GB of CUDA libraries.
    # shellcheck disable=SC2086
    if OMP_NUM_THREADS=1 uv run --with torch --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match python tracks/imu_fusion/eskf.py "$RAW/$seq" "$in" \
        "results/$seq/$FUSED" $ESKF_ARGS >"$LOGS/$seq.log" 2>&1; then
        echo "ESKF $seq done"
    else
        echo "ESKF $seq FAILED (see $LOGS/$seq.log)"
    fi
}
export -f eskf_one
export RUN RAW FUSED ESKF_ARGS LOGS
echo "ESKF on results/$RUN/stereo_inertial ($JOBS parallel)..."
for d in results/"$RUN"/stereo_inertial/seq*/; do basename "$d"; done | xargs -P "$JOBS" -I{} bash -c 'eskf_one {}'

uv run python tracks/imu_fusion/compare_evo.py "$RAW" results --out "$OUT" --methods \
    stereo_inertial si_fusion \
    "$RUN=$RUN/stereo_inertial/{seq}/f_{seq}.txt" \
    "${RUN}_fusion={seq}/$FUSED"
echo "plots: $OUT"
