#!/usr/bin/env python3
"""Fit the camera's alpha and u0 from one tag at several taped positions. NOT the scored board: use a separate tag.

Why it matters in Phase 5: y_i = depth x tan(z) and tan(z) = (column difference) / alpha, so a 1 % error in alpha
is a 1 % error in every pairwise distance (the two viewpoints only fix (D - s)/D, which alpha does not touch).

Robot parked, driver + detector running (ros2 run rm_tag_map tag_detector). Put Tag 1's print (or any tag of
the three IDs) at `front` m ahead of the CHASSIS FRONT edge (taped along the robot's axis) and `left` m to the left
(+ = left), at camera height, facing the robot. One point per call, then fit:

    python3 scripts/check_alpha.py --front 1.30 --left  0.60
    python3 scripts/check_alpha.py --front 1.30 --left  0.30
    python3 scripts/check_alpha.py --front 1.30 --left  0.00
    python3 scripts/check_alpha.py --front 1.30 --left -0.30
    python3 scripts/check_alpha.py --front 1.30 --left -0.60
    python3 scripts/check_alpha.py --fit                 # alpha, u0 by least squares, residuals per point
    python3 scripts/check_alpha.py --fit --fit-lens      # also the lens depth (needs points at 2+ depths)
    python3 scripts/check_alpha.py --fit --apply         # write alpha, u0 into config/calibration.yaml

Model (pinhole, column only, sheet N2):  u = u0 - alpha * left / (front + lens_behind_front)
A pattern in the residuals (both ends the same sign) is lens distortion: report it.
Points: data/calibration/alpha_points.csv.
"""
import argparse
import math

import numpy as np

from p5common import CALIB_DIR, C, append_csv, collect_frames, next_step, now_str, read_csv, std

POINTS = CALIB_DIR / 'alpha_points.csv'
COLS = ['time', 'tag', 'front', 'left', 'n', 'u_mean', 'u_std']
FX_PHASE2 = 628.6


def fit(front, left, u, lens, fit_lens):
    """Least squares for (alpha, u0[, lens]). Gauss-Newton; linear when the lens depth is fixed."""
    front, left, u = map(np.asarray, (front, left, u))
    if not fit_lens:
        A = np.column_stack([np.ones_like(u), -left / (front + lens)])
        (u0, alpha), *_ = np.linalg.lstsq(A, u, rcond=None)
        return float(alpha), float(u0), lens
    p = np.array([*fit(front, left, u, lens, False)[:2], lens])
    for _ in range(50):
        a, u0, e = p
        depth = front + e
        r = u - (u0 - a * left / depth)
        J = np.column_stack([-left / depth, np.ones_like(u), a * left / depth ** 2])
        step, *_ = np.linalg.lstsq(J, r, rcond=None)
        p = p + step
        if np.max(np.abs(step)) < 1e-9:
            break
    return float(p[0]), float(p[1]), float(p[2])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--front', type=float, help='m, chassis front edge -> tag plane, along the robot axis')
    ap.add_argument('--left', type=float, help='m, tag centre left of the robot axis (+ = left)')
    ap.add_argument('--tag', type=int, default=1, help='which of the three tags (1, 2, 3) is used')
    ap.add_argument('--frames', type=int, default=100)
    ap.add_argument('--fit', action='store_true')
    ap.add_argument('--fit-lens', action='store_true')
    ap.add_argument('--apply', action='store_true')
    a = ap.parse_args()
    cfg = C.load()

    if not a.fit:
        if a.front is None or a.left is None:
            ap.error('give --front and --left for a point, or --fit')
        frames, _ = collect_frames(a.frames, need=(a.tag,))
        us = [f[2][a.tag - 1] for f in frames if math.isfinite(f[2][a.tag - 1])][:a.frames]
        if len(us) < 10:
            raise SystemExit('too few frames with the tag')
        append_csv(POINTS, COLS, [[now_str(), a.tag, a.front, a.left, len(us), f'{np.mean(us):.3f}',
                                   f'{std(us):.3f}']])
        print(f'point: front {a.front:.3f} m, left {a.left:+.3f} m -> u = {np.mean(us):.2f} +- {std(us):.2f} px '
              f'({len(us)} frames). {POINTS}')
        next_step('next offset, or: python3 scripts/check_alpha.py --fit')
        return

    rows = read_csv(POINTS)
    if len(rows) < 3:
        raise SystemExit(f'{len(rows)} points in {POINTS}: take at least 3 (5 recommended)')
    front = [float(r['front']) for r in rows]
    left = [float(r['left']) for r in rows]
    u = [float(r['u_mean']) for r in rows]
    lens0 = float(cfg['robot']['lens_behind_front'])
    if a.fit_lens and len(set(front)) < 2:
        raise SystemExit('--fit-lens needs points at two or more depths')
    alpha, u0, lens = fit(front, left, u, lens0, a.fit_lens)
    print(f'{"front":>7} {"left":>7} {"u meas":>8} {"u model":>8} {"resid px":>8}')
    res = []
    for f, l, um in zip(front, left, u):
        model = u0 - alpha * l / (f + lens)
        res.append(um - model)
        print(f'{f:7.3f} {l:+7.3f} {um:8.2f} {model:8.2f} {um - model:+8.2f}')
    rms = math.sqrt(sum(r * r for r in res) / len(res))
    old = cfg['camera']
    print(f'\nalpha = {alpha:.1f} px   u0 = {u0:.1f} px   lens behind front = {lens:.3f} m   RMS residual {rms:.2f} px')
    print(f'config now: alpha {old["alpha"]:.1f}, u0 {old["u0"]:.1f}.  Phase 2 camera_info fx = {FX_PHASE2}.  '
          f'Change in alpha {100 * (alpha / old["alpha"] - 1):+.2f} % -> every pairwise distance moves by about '
          f'{-100 * (alpha / old["alpha"] - 1):+.2f} %')
    if a.apply:
        rec = dict(step='alpha check', date=now_str(), points=len(rows), alpha=alpha, u0=u0, lens_behind_front=lens,
                   rms_px=rms, fit_lens=a.fit_lens, file=str(POINTS.relative_to(CALIB_DIR.parents[1])))
        values = {'camera': {'alpha': round(alpha, 2), 'u0': round(u0, 2)}}
        if a.fit_lens:      # the fitted pinhole depth also sets tof_dx = lens depth - ToF depth (kf_tags.config.load)
            values['robot'] = {'lens_behind_front': round(lens, 4)}
        path = C.write_calibration(values, 'alpha', rec)
        print(f'written to {path}')
    else:
        next_step('python3 scripts/check_alpha.py --fit --apply      (if the fit is good)')


if __name__ == '__main__':
    main()
