#!/usr/bin/env bash
# Simulated Phase 5 day on any Ubuntu 24.04 + ROS 2 Jazzy machine (rm_tag_map built and sourced, RUN_ON_ROBOT step 0):
#
#   source /opt/ros/jazzy/setup.bash && source ~/ros2_ws/install/setup.bash
#   sim/run_sim.sh             # ~10 min: calibration, 5 trials, lock, tape, score, figures, video
#   TRIALS=8 sim/run_sim.sh
#
# Runs in a scratch copy of the repo, so config/ and data/ of the repo are NEVER touched. Results: sim/output/.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${SIM_WORK:-$(mktemp -d)/phase5_sim}"
OUT="$REPO/sim/output"
PY=${PYTHON:-python3}
echo "repo: $REPO"
echo "scratch copy: $WORK"
mkdir -p "$WORK"
(cd "$REPO" && tar --exclude=./data/trials --exclude=./data/calibration --exclude=./data/discarded \
   --exclude=./data/frames --exclude=./results --exclude=./sim/output --exclude=./.git \
   --exclude=./config/calibration.yaml --exclude=./data/tape.yaml -cf - .) | (cd "$WORK" && tar -xf -)
mkdir -p "$WORK/data" "$WORK/results"
ros2 pkg prefix rm_tag_map >/dev/null || { echo "build and source the workspace first (RUN_ON_ROBOT step 0)"; exit 1; }
ros2 daemon start >/dev/null 2>&1 || true
(cd "$WORK" && $PY sim/sim_day.py --work "$WORK" --trials "${TRIALS:-5}" "$@") 2>&1 | tee "$WORK/sim_day.log"

echo "== collecting into sim/output"
rm -rf "$OUT"
mkdir -p "$OUT/config" "$OUT/data"
cp "$WORK/config/params.yaml" "$WORK/config/calibration.yaml" "$OUT/config/"
cp -r "$WORK/data/calibration" "$WORK/data/trials" "$OUT/data/"
cp "$WORK/data/tape.yaml" "$OUT/data/"
cp -r "$WORK/results" "$OUT/results"
cp "$WORK/sim_truth.json" "$WORK/sim_day.log" "$OUT/"
echo "DONE: $OUT"
