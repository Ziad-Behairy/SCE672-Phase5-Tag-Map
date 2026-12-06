# SCE-672 Phase 5 — Mapping three tags from one range

KFUPM · Advanced Robotics (SCE-672) · Prof. Aamer Iqbal Bhatti · Ziad Aboelkhir
DJI RoboMaster EP Core · Ubuntu 24.04 · ROS 2 Jazzy · `robomaster_ros` driver · 720p

The robot starts at (0, 0) facing Tag 1 on a flat board with Tags 2 and 3 to either side. It measures the range to
the board **once** with its ToF sensor, logs a burst of frames showing all three tags, drives straight **half of
that range on odometry**, and logs a second burst at halfway. A four-state Kalman filter,
x = (D, s, y2, y3), fuses the range, the odometry and the **relative bearings** z = β_i − β_1 (heading error cancels)
with scalar updates only — no matrix is ever inverted — and gives the tag positions, the three pairwise distances
and their uncertainty.

## What is where

| | |
|---|---|
| `kf_tags/estimator.py` | **K6–K29** of the sheet; `TagFilter.update` is K11–K24 as one function |
| `tests/test_worked_example.py` | reproduces **every number** of the sheet's worked example |
| `kf_tags/config.py`, `kf_tags/trial.py` | noise rules N5/N6/N7, K2; one trial's logs → the estimate |
| `src/rm_tag_map/` | ROS 2 package: three-tag detector, mission node (range → bursts → half drive), launch |
| `scripts/` | layout and alpha checks, calibration N3–N7, replay + lock, scoring, figures, video, printable tags |
| `sim/` | simulated EP (board, three tags, biased ToF, odometry errors) and a full simulated day |
| `docs/PLAN.md`, `docs/RUN_ON_ROBOT.md` | the layout check and plan; the robot day, step by step |

## Quick start
```bash
python3 -m pytest -q                        # worked example + logic + fits
python3 scripts/check_layout.py             # the sheet's layout with the measured camera
sim/run_sim.sh                              # the whole day in simulation (ROS 2 needed)
```

## The protocol the sheet asks for
1. Calibrate **before** the trials, never from the scored distances: alpha check, N6 ToF, N3–N5 σ_rel, N7 σ_s.
2. Five or more trials (`ros2 launch rm_tag_map map.launch.py trial:=N`).
3. `python3 scripts/replay.py --lock` — the estimates are frozen with a hash and a time stamp.
4. Only then tape the tag-to-tag distances (`data/tape.yaml`) and run `scripts/score.py` (signed error, MAE,
   range, mean signed error per pair), `scripts/figures.py` (K27, K28, K29 map), `scripts/make_video.py`.

## Frame and reference points (K1)
Origin: the camera at the start. +x: from the camera through Tag 1. +y: to the left. Tag 1 = (D, 0),
Tag 2 = (D, y2), Tag 3 = (D, y3). The ToF sensor sits Δx ahead of the camera, so D_r = r + Δx (minus the N6 bias).
In a straight drive the camera, the sensor and the robot's centre all travel the same s.
