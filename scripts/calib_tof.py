#!/usr/bin/env python3
"""N6: the ToF range noise sigma_r and its bias, with the real board at three tape-measured distances spanning D.

Robot parked square to the board, driver running with tof_0:=true. Tape from the ToF SENSOR FACE to the board:

    python3 scripts/calib_tof.py --distance 1.80        # 50 readings at 1.80 m
    python3 scripts/calib_tof.py --distance 2.40
    python3 scripts/calib_tof.py --distance 2.90
    python3 scripts/calib_tof.py --fit                  # bias line + sigma_r -> config/calibration.yaml
    python3 scripts/calib_tof.py --fit --no-correct     # no correction: sigma_r = 5 % of the reading (DJI)

Bias at each distance = mean reading - tape. With the correction, bias(r) = c0 + c1 r is fitted to the three means
and sigma_r = the LARGEST error left after correcting, over every single reading (sheet N6). A mean reading well
short of the tape means the beam sees the floor or the board edge (its lower edge meets the floor at ~5.7 x the
sensor height): fix the setup, do not correct it away.
Readings: data/calibration/tof_readings.csv.
"""
import argparse

import numpy as np

from p5common import CALIB_DIR, C, append_csv, collect_ranges, next_step, now_str, read_csv, std

READINGS = CALIB_DIR / 'tof_readings.csv'
COLS = ['time', 'tape', 'reading']


def fit(tape, reading, correct=True):
    """tape, reading: one entry per single reading. Returns c0, c1, sigma_r, per-distance table."""
    tape, reading = np.asarray(tape, float), np.asarray(reading, float)
    dists = sorted(set(tape.tolist()))
    table = []
    for d in dists:
        r = reading[tape == d]
        table.append(dict(tape=d, n=int(r.size), mean=float(r.mean()), std=float(r.std(ddof=1)) if r.size > 1 else 0.0,
                          bias=float(r.mean() - d)))
    if not correct:
        return 0.0, 0.0, None, table
    means = np.array([t['mean'] for t in table])
    bias = np.array([t['bias'] for t in table])
    A = np.column_stack([np.ones_like(means), means])
    (c0, c1), *_ = np.linalg.lstsq(A, bias, rcond=None)
    left = reading - (c0 + c1 * reading) - tape
    for t in table:
        m = tape == t['tape']
        t['max_error_after'] = float(np.max(np.abs(left[m])))
    return float(c0), float(c1), float(np.max(np.abs(left))), table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--distance', type=float, help='m, tape from the sensor face to the board')
    ap.add_argument('--n', type=int, default=50)
    ap.add_argument('--fit', action='store_true')
    ap.add_argument('--no-correct', action='store_true')
    a = ap.parse_args()
    cfg = C.load()
    tc = cfg['tof']

    if not a.fit:
        if a.distance is None:
            ap.error('--distance or --fit')
        rs = collect_ranges(a.n, topic=tc['topic'], lo=tc['min_valid'], hi=tc['max_valid'])
        if len(rs) < a.n:
            raise SystemExit('not enough readings: nothing saved')
        append_csv(READINGS, COLS, [[now_str(), a.distance, f'{r:.4f}'] for r in rs])
        m = sum(rs) / len(rs)
        print(f'tape {a.distance:.3f} m: mean {m:.4f} m, std {std(rs) * 1000:.1f} mm, bias {1000 * (m - a.distance):+.1f} '
              f'mm ({100 * (m - a.distance) / a.distance:+.2f} %)')
        if m < 0.9 * a.distance:
            print('WARNING: more than 10 % short of the tape: the floor or the board edge is probably in the beam')
        next_step('next distance, or: python3 scripts/calib_tof.py --fit')
        return

    rows = read_csv(READINGS)
    tape = [float(r['tape']) for r in rows]
    reading = [float(r['reading']) for r in rows]
    if len(set(tape)) < 3:
        raise SystemExit(f'{len(set(tape))} distances in {READINGS}: N6 asks for three spanning D')
    c0, c1, sr, table = fit(tape, reading, not a.no_correct)
    print(f'{"tape":>6} {"n":>3} {"mean":>7} {"std mm":>7} {"bias mm":>8} {"bias %":>7}' +
          ('' if a.no_correct else f' {"max err after mm":>16}'))
    for t in table:
        print(f'{t["tape"]:6.3f} {t["n"]:3d} {t["mean"]:7.4f} {1000 * t["std"]:7.1f} {1000 * t["bias"]:+8.1f} '
              f'{100 * t["bias"] / t["tape"]:+7.2f}' + ('' if a.no_correct else f' {1000 * t["max_error_after"]:16.1f}'))
    if a.no_correct:
        print('\nno correction: sigma_r = 5 % of the reading in every trial (DJI figure)')
        values = {'noise': {'sigma_r': None}, 'tof_correction': {'c0': 0.0, 'c1': 0.0}}
    else:
        print(f'\nbias(r) = {1000 * c0:+.1f} mm {100 * c1:+.3f} % x r     sigma_r = {1000 * sr:.1f} mm '
              f'(largest single-reading error left)')
        values = {'noise': {'sigma_r': round(sr, 5)}, 'tof_correction': {'c0': round(c0, 5), 'c1': round(c1, 6)}}
    rec = dict(step='N6', date=now_str(), corrected=not a.no_correct, c0=c0, c1=c1, sigma_r=sr, distances=table,
               file='data/calibration/tof_readings.csv')
    path = C.write_calibration(values, 'tof', rec)
    print(f'written to {path}')
    next_step('N7: python3 scripts/calib_travel.py --drive 1     (three drives of ~D/2, tape each)')


if __name__ == '__main__':
    main()
