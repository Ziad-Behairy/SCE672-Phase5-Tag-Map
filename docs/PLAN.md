# Phase 5 plan: repo layout, layout check, run order

## 1. Layout check with the measured camera (alpha = 633.6 px, u0 = 632.5 px, 1280 px wide)

The sheet's limits assume the course alpha = 905 px. The measured value gives a wider picture:

| | course alpha 905 | measured alpha 633.6 |
|---|---|---|
| half-field | 35.27 deg | 44.95 deg left, 45.62 deg right |
| widest bearing in the D/4 rule (halfway, y = D/4) | 26.57 deg | 26.57 deg |
| heading margin before that tag leaves the picture | 8.7 deg | 18.4 deg |
| one-pixel floor sqrt(2)/alpha (N5) | 1.56 mrad | **2.23 mrad** |

So the field of view is NOT the limit any more. The sheet's suggested layout (D = 2.400, y2 = +0.600,
y3 = -0.450) is kept as it is. The columns it puts the tags at:

| | Tag 1 | Tag 2 (+0.600) | Tag 3 (-0.450) |
|---|---|---|---|
| start, u (px) | 632.5 | 474.1 | 751.3 |
| halfway, u (px) | 632.5 | 315.7 | 870.1 |

**The real limit is tag size at the start.** A tag at 2.47 m (Tag 2 from the start) is alpha x size / range wide:
155 mm -> 40 px, 200 mm -> 51 px. Phase 4 detected a 155 mm tag at about 2.06 m (48 px). So:

- print the three tags with a **200 mm black square** (tag36h11 IDs 1, 2, 3) on one flat matt board at least
  1.4 m wide (tags span 1.05 m centre to centre, plus half a tag each side), square to the path;
- first test on the day: robot at the start, all three tags detected in > 95 % of frames. If not, fall back to
  D = 2.000, y2 = +0.500, y3 = -0.375 (still inside the rule: 1.6 <= D <= 2.6, |y| <= D/4).

**What the measured alpha now matters for.** The two viewpoints fix the ratio (D - s)/D, which does not depend on
alpha. But y_i = D tan z, and tan z is (column difference)/alpha: **a 1 % error in alpha is a 1 % error in every
pairwise distance** (6 mm on d12, 10 mm on d23). Phase 2's fx = 628.6 and Phase 4's 633.6 differ by 0.8 %. So the
new `scripts/check_alpha.py` fits alpha and u0 from a tag at five or more taped lateral offsets at a known depth,
on a separate setup (never the scored board), and reports the residuals (a pattern in them = lens distortion).

**ToF and the floor.** The beam is 20 deg wide: its lower edge meets the floor at 5.7 x the sensor height. N6 is
run at three distances spanning D with the real board; a reading short of the tape means the floor (or the board
edge) is in the beam.

## 2. Repo layout

```
kf_tags/                pure numpy, no ROS
  estimator.py          K6-K29 (done, tested: do not rewrite)
  config.py             params.yaml + calibration.yaml, N5/N6/N7/K2 rules
  trial.py              the replay format -> readings -> estimate (one trial)
config/
  params.yaml           hand-written: camera, tag IDs, planned layout, bursts, drive (Phase 4 values)
  calibration.yaml      written ONLY by the calibration scripts (values + provenance)
src/rm_tag_map/         ROS 2 package (Jazzy, ament_python)
  tag_detector.py       three tags -> tags/bearings [stamp, u1..3, b1..3, m1..3]; annotated frames for the video
  core.py               ROS-free: OdomIncrements + DriveController (Phase 4), Mission, MissionLog
  map_node.py           WAIT -> RANGE -> START_BURST -> DRIVE -> STOP -> SETTLE -> HALF_BURST -> DONE
  launch/map.launch.py  detector + map node; trial:=N, calib:=true (N7 drive), save_frames:=true
scripts/
  check_layout.py       the table above for any D, y2, y3, tag size and alpha
  check_alpha.py        alpha, u0 from >= 5 taped offsets (least squares, residuals)
  calib_sigma_rel.py    N3-N5: >= 200 parked frames at halfway -> sigma_rel
  calib_tof.py          N6: 3 distances x 50 readings -> bias line, sigma_r
  calib_travel.py       N7: 3 drives of ~D/2 + tape -> sigma_s
  replay.py             K30: every trial -> results/estimates.csv; --lock freezes them before the tape
  score.py              data/tape.yaml (after the lock) -> signed errors, MAE, range, mean signed error per pair
  figures.py            K29 map with 95 % ellipses, K27 shifts, K28 gate, error plot
  make_video.py         camera with the three tags + live map + numbers -> results/video/phase5_demo.mp4
sim/                    simulated EP (three tags on a board, ToF with a bias, odometry scale error) + sim day
tests/                  worked example (done) + config/trial/replay/core tests
report/                 LaTeX (Phase 4 template, KFUPM style), filled from results/
docs/RUN_ON_ROBOT.md    the robot day, one step at a time
```

## 3. Order of work

1. Code (no robot): package, scripts, simulator; full simulated day passes end to end.
2. Robot day 1, calibration only (each step needs Ziad's OK before anything moves):
   sign check (10 cm push), check_alpha, board + layout, detection test at the start, N6 ToF,
   N3-N5 parked at halfway, N7 three drives.
3. Robot day 2: five (or more) trials, filmed (save_frames:=true + phone). `replay.py --lock`.
4. Only then tape d12, d13, d23 -> data/tape.yaml -> `score.py`, figures, report, video.
