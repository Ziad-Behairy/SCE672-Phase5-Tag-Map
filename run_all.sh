#!/usr/bin/env bash
# After the trials, the lock and the tape: scores, figures, video. (The lock comes first: scripts/replay.py --lock.)
#
#   ./run_all.sh                                   # scores, figures, video of trial 1
#   VIDEO_ARGS="--trial 2 --phone ~/Videos/p5_trial2.mp4 --phone-offset 3.1" ./run_all.sh
#   ./run_all.sh --no-video
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
VIDEO=1
for a in "$@"; do case "$a" in --no-video) VIDEO=0 ;; *) echo "unknown option $a"; exit 2 ;; esac; done
echo "== 1/4 tests";   $PY -m pytest -q
echo "== 2/4 replay (must match the lock)"; $PY scripts/replay.py
echo "== 3/4 scores and figures"; $PY scripts/score.py; $PY scripts/figures.py
if [ $VIDEO = 1 ]; then echo "== 4/4 video"; $PY scripts/make_video.py ${VIDEO_ARGS:---trial 1}; fi
