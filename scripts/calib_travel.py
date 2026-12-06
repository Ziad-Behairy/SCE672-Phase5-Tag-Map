#!/usr/bin/env python3
"""N7: the travel noise sigma_s from three straight drives of about D/2, each taped.

Driver running in terminal 1. Each drive is the trial's own drive (path on odometry, heading on odometry yaw),
without ToF or bursts: ros2 launch rm_tag_map map.launch.py trial:=K calib:=true  -> data/calibration/drive_0K/

    python3 scripts/calib_travel.py --drive 1            # launches drive 1 (ASK BEFORE: the robot moves), then the tape
    python3 scripts/calib_travel.py --drive 1 --no-launch --tape 1.213   # type in a drive already done
    python3 scripts/calib_travel.py --fit                # sigma_s = RMS(tape - odometry) -> config/calibration.yaml

Tape: the distance the robot actually moved, e.g. a floor mark at the chassis front edge before and after.
In a straight drive with no turning the camera, the sensor and the centre all travel the same s.
Raw numbers: data/calibration/travel_drives.csv.
"""
import argparse
import json
import math
import subprocess

from p5common import CALIB_DIR, ROOT, C, append_csv, next_step, now_str, read_csv

DRIVES = CALIB_DIR / 'travel_drives.csv'
COLS = ['drive', 'time', 'path_length', 'odom_travelled', 'tape', 'error', 'reason', 'valid']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--drive', type=int)
    ap.add_argument('--no-launch', action='store_true')
    ap.add_argument('--tape', type=float, help='m, taped travel (else asked for)')
    ap.add_argument('--fit', action='store_true')
    a = ap.parse_args()

    if not a.fit:
        if a.drive is None:
            ap.error('--drive K or --fit')
        if not a.no_launch:
            subprocess.run(['ros2', 'launch', 'rm_tag_map', 'map.launch.py', f'trial:={a.drive}', 'calib:=true',
                            f'repo_root:={ROOT}'], check=False)
        summ = json.loads((CALIB_DIR / f'drive_{a.drive:02d}' / 'summary.json').read_text())
        odo = float(summ['s_o'])
        tape = a.tape if a.tape is not None else float(input(f'odometry says {odo:.4f} m. Taped travel (m): '))
        rows = [r for r in read_csv(DRIVES) if int(r['drive']) != a.drive] if DRIVES.exists() else []
        if DRIVES.exists():
            DRIVES.unlink()
        append_csv(DRIVES, COLS, [[r[c] for c in COLS] for r in rows] + [[
            a.drive, now_str(), summ['path_length'], f'{odo:.5f}', f'{tape:.4f}', f'{tape - odo:+.5f}',
            summ['reason'], summ['valid']]])
        print(f'drive {a.drive}: odometry {odo:.4f} m, tape {tape:.4f} m, tape - odometry {1000 * (tape - odo):+.1f} mm'
              + ('' if summ['valid'] else f'   NOT VALID ({summ["reason"]}): redo this drive'))
        next_step('next drive, or: python3 scripts/calib_travel.py --fit')
        return

    rows = [r for r in read_csv(DRIVES) if r['valid'] == 'True']
    if len(rows) < 3:
        raise SystemExit(f'{len(rows)} valid drives: N7 asks for three')
    err = [float(r['error']) for r in rows]
    odo = [float(r['odom_travelled']) for r in rows]
    rms = math.sqrt(sum(e * e for e in err) / len(err))
    mean = sum(err) / len(err)
    for r in rows:
        print(f'drive {r["drive"]}: odometry {float(r["odom_travelled"]):.4f}  tape {float(r["tape"]):.4f}  '
              f'error {1000 * float(r["error"]):+.1f} mm')
    print(f'\nsigma_s = RMS = {1000 * rms:.1f} mm ({100 * rms / (sum(odo) / len(odo)):.2f} % of the travel); '
          f'mean error {1000 * mean:+.1f} mm (a shared sign = a scale error, N8)')
    rec = dict(step='N7', date=now_str(), drives=len(rows), errors=err, rms=rms, mean=mean,
               file='data/calibration/travel_drives.csv')
    path = C.write_calibration({'noise': {'sigma_s': round(rms, 5)}}, 'travel', rec)
    print(f'written to {path}')
    next_step('calibration complete: python3 scripts/check_layout.py, then trials '
              '(ros2 launch rm_tag_map map.launch.py trial:=1)')


if __name__ == '__main__':
    main()
