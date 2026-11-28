#!/usr/bin/env bash
# Front end (Windows, OpenCV) + back end (WSL, GTSAM) for every sequence, then score.
# Run from the repo root in Git Bash:
#   tracks/vi_ba/run_all.sh "G:/My Drive/dataset_extracted" ../vi_ba_work
# Env: SEQS (default seq01..seq10). Writes results/<seq>/vi_ba.txt.
set -euo pipefail
RAW="$1"
WORK="$2"
SEQS="${SEQS:-seq01 seq02 seq03 seq04 seq05 seq06 seq07 seq08 seq09 seq10}"
REPO_WSL="/mnt/c/Users/alial/dev/rs-hackatum-2026"

for seq in $SEQS; do
  echo "=== $seq"
  uv run -q python tracks/vi_ba/frontend.py "$RAW/$seq" "$WORK/$seq" \
    --init results/results_euroc_color/stereo/f_$seq.txt | tail -1
  wsl -d Ubuntu -- bash -lc "cd $REPO_WSL && ~/.local/bin/uv run -q --no-project --python 3.12 \
    --with gtsam --with scipy --with numpy python tracks/vi_ba/backend.py $WORK/$seq \
    results/results_euroc_color/stereo/f_$seq.txt results/$seq/vi_ba.txt" | grep -E "offset|dropped"
done
