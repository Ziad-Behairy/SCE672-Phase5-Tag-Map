# Run day: Phase 5 on the robot (Ubuntu 24.04, ROS 2 Jazzy)

**Rule for every step that moves the robot: Ziad says OK first.** Every script prints the next command.

Bring: steel tape (mm), masking tape, marker, the **three tags printed at 200 mm** (`docs/tags_print.pdf`, print at
100 % and measure the square), **one flat matt white board ≥ 1.4 m wide**, a spare single print of Tag 1 for the alpha
check, phone + tripod, a box to lift the wheels, charged battery.
Three terminals: **T1** driver, **T2** nodes, **T3** scripts. In each:
`source ~/rm_setup.sh && source ~/ros2_ws/install/setup.bash && cd ~/sce672_phase5`

## 0. Once, before the lab (PC only)
```bash
ln -s ~/sce672_phase5/src/rm_tag_map ~/ros2_ws/src/rm_tag_map
cd ~/ros2_ws && colcon build --symlink-install --packages-select rm_tag_map && source install/setup.bash
cd ~/sce672_phase5 && python3 -m pytest -q          # expect: all passed
python3 scripts/check_layout.py                      # expect: LAYOUT OK
sim/run_sim.sh                                       # optional: the whole day in simulation (~10 min)
```
pupil-apriltags is used if installed (Phases 2-4); without it the detector uses OpenCV's AprilTag 36h11 dictionary.

## 1. Driver (T1)
```bash
ros2 launch robomaster_ros ep.launch conn_type:=sta video_resolution:=720 chassis_timeout:=0.6 tof_0:=true chassis_twist_to_wheel_speeds:=true
```
Check in T3: `ros2 topic hz /odom`, `ros2 topic hz /camera/image_color`, `ros2 topic echo /range_0 --field range`.
Arm at the Phase 3/4 pose: `~/sce672_phase4/scripts/robot/arm_home.sh`.

## 2. Sign check (hands only, no commands)
T2 `ros2 run rm_tag_map tag_detector`, T3 `python3 scripts/sign_check.py`: push 10 cm forward → `sum ds ≈ +0.10`;
turn ~20° left → `sum dtheta ≈ +0.35`; Tag 1 left in the picture → `beta > 0`. (Phase 4 signs: drive -1, odom_v -1.)

## 3. Alpha check + lens depth (separate setup, NOT the scored board)
One Tag 1 print, centre at lens height (0.33 m), facing the robot. `front` is taped from the **front bumper**
(the same edge as `tof_behind_front`); five lateral offsets at **two** depths:
```bash
python3 scripts/check_alpha.py --front 1.30 --left 0.60      # then 0.30, 0.00, -0.30, -0.60
python3 scripts/check_alpha.py --front 1.80 --left 0.60      # then 0.30, 0.00, -0.30, -0.60
python3 scripts/check_alpha.py --fit --fit-lens              # residuals < ~0.5 px and no pattern? then:
python3 scripts/check_alpha.py --fit --fit-lens --apply      # alpha, u0 and lens_behind_front
```
Why: every pairwise distance scales with 1/alpha (1 % in alpha = 1 % in d23 = 10 mm), and
tof_dx = lens_behind_front - tof_behind_front, so the fitted pinhole depth also sets D = r + dx
(taped to the glass 0.120 m, Phase 4 fit 0.167 m: 4.7 cm in D, about 2 % in every distance).

## 4. The board and the start
Board square to the path, Tag 1 centre on the path line, Tag 2 **left** (+0.600), Tag 3 **right** (−0.450), all at
the same height; do NOT tape the tag-to-tag distances yet (only where to stick them). Start mark: camera ≈ 2.40 m
from the board. Measure **Δx = how far the ToF sensor face is ahead of the camera lens** and write it in
`config/params.yaml` → `robot.tof_dx`. Then T2 detector, T3: `ros2 topic echo /tags/bearings` — all three u finite.

## 5. N6 ToF (board at three distances, robot parked square to it)
Tape from the **sensor face** to the board, 50 readings each:
```bash
python3 scripts/calib_tof.py --distance 1.80
python3 scripts/calib_tof.py --distance 2.30
python3 scripts/calib_tof.py --distance 2.80
python3 scripts/calib_tof.py --fit
```
A reading >10 % short of the tape = floor or board edge in the beam: fix the setup.

## 6. N3-N5 relative-bearing noise (robot parked at HALFWAY, ~1.2 m from the board)
```bash
python3 scripts/calib_sigma_rel.py --frames 300
```
Then **Ctrl+C the detector in T2** (the launch file starts its own).

## 7. N7 travel (three drives of ~D/2, needs OK — the robot moves)
```bash
python3 scripts/calib_travel.py --drive 1     # then 2, 3; tape the travel after each (floor mark at the chassis front)
python3 scripts/calib_travel.py --fit
```
Commit the calibration (`config/calibration.yaml`, `data/calibration/`) before any trial. Never change it after.

## 8. Dry run, wheels on the box (needs OK)
`ros2 launch rm_tag_map map.launch.py trial:=99` → `WAIT → RANGE → START_BURST → DRIVE → STOP → SETTLE → HALF_BURST → DONE`.
Then `rm -r data/trials/trial_99`.

## 9. Trials N = 1 … 5 or more (each start needs OK)
1. Robot on the start marks facing Tag 1. Don't touch it after this.
2. T2: `ros2 launch rm_tag_map map.launch.py trial:=N` (filmed trials: add `save_frames:=true`, phone recording first,
   clap in view of the phone when you press Enter).
3. Wait for `HALF_BURST -> DONE (complete)` and the printed estimate. Anything else = NOT VALID: same N again.
4. **No tape between the tags.**

## 10. After the last trial, in this order
```bash
python3 scripts/replay.py --lock               # freezes the estimates (sha256 + time)
# NOW tape d12, d13, d23 between the tag centres: cp data/tape.example.yaml data/tape.yaml, fill it in
python3 scripts/score.py                       # signed error, MAE, range, mean signed error per pair
python3 scripts/figures.py                     # map with 95 % ellipses, K27, K28, convergence, errors
python3 scripts/make_video.py --trial 1 --phone ~/Videos/p5_trial1.mp4 --phone-offset <s>
```
or simply `./run_all.sh` after the lock and the tape.
