# SCE-672 Phase 5: map three tags from one range, one odometry figure and relative bearings

Student: Ziad Aboelkhir, KFUPM, Prof. Aamer Iqbal Bhatti. RoboMaster EP Core, Ubuntu 24.04, ROS 2 Jazzy,
`robomaster_ros` driver, 720p. The sheet is `docs/SCE672_Project_Phase_5.pdf` (revised 30 Nov 2026): read it first.
This is the most important phase: aim for a professional map, report and video.

## What the sheet requires (do not drop any of it)
1. Start at (0, 0) facing Tag 1; Tags 1-3 on one flat matt board, square to the path. D in 1.6-2.6 m, side tags
   within D/4 (suggested D = 2.400, y2 = +0.600, y3 = -0.450). Log start bearings of all three tags; ToF range to
   the board once; D = r + dx (sensor ahead of camera).
2. Drive straight half the measured distance on odometry; at halfway observe all three tags.
3. Estimate tag positions and pairwise distances with the K6-K29 filter; explain frame and reference points.
4. Calibration before trials, never from the scored distances: N3-N5 sigma_rel (>= 200 frames parked at halfway,
   floor sqrt(2)/alpha), N6 ToF at 3 distances x 50, N7 three drives of ~D/2.
5. At least 5 trials; tape the pairwise distances only after estimating. Report signed error, MAE, range, mean
   signed error per pair; K27 range vs odometry shift; K28 mean d2 and rejections; K29 95% ellipses.
6. Submit: report (sketch/photo, plot), GitHub repo with the K11-K24 function and the worked-example test,
   YouTube video (detection, distance measurement, straight drive, estimates).

## Done and tested (do not rewrite)
- `kf_tags/estimator.py`: pure numpy, scalar updates only, K6-K29 (init, update, distances, sensor_shift,
  gate_report, ellipse, run, bearing, sigma_rel_floor).
- `tests/test_worked_example.py`: 10 tests reproduce every number of the sheet's worked example. `python3 -m pytest -q`.

## Reuse (do not rebuild)
- Phase 4 repo `~/sce672_phase4`: `src/rm_bearing_ekf/` (tag detector, drive node WAIT->DRIVE->STOP->SETTLE->DONE,
  odom pose handling, glitch guard, stall watchdog), `scripts/` (sign_check, check_alpha, calib_bearing,
  calib_odom, add_measurement, replay, fill_report, make_video), `report/` LaTeX template, `sim/` simulator,
  `run_all.sh`, `docs/RUN_ON_ROBOT.md`.
- Phase 4 measured the camera: alpha = 633.6 px, u0 = 632.5 px at 720p (course value 905 rejected). Re-check
  with `check_alpha.py`; the sheet's 35.27 deg half-field and D/4 rule assume 905, so recheck the layout with
  the measured alpha.
- Phase 4 signs: `drive_sign: -1.0`, `odom_v_sign: -1.0`; beta > 0 = tag left of centre = +y.

## Rules
- Keep `kf_tags/` ROS-free. Run `pytest -q` after any change to it.
- Never tune sigmas on trial errors; they come from calibration runs only.
- Never invent or edit measurements: tape values come only from Ziad. I control the robot: never move it,
  send cmd_vel or launch a drive without my explicit OK for that step.
- Explain in Egyptian Arabic, commands in code blocks, one step at a time on robot days.
- Second opinions: Antigravity CLI through `multi-model-web` (`ask_antigravity` / `ask_gemini`), default
  Neon/Medium, never the web bridge. Check every worker answer before using it.
