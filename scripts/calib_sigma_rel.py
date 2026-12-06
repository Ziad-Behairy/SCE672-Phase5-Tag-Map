#!/usr/bin/env python3
"""N3-N5: the relative-bearing noise sigma_rel, robot PARKED AT HALFWAY, all three tags in view.

    python3 scripts/calib_sigma_rel.py                    # 300 frames (>= 200), then sigma_rel -> calibration.yaml
    python3 scripts/calib_sigma_rel.py --frames 400
    python3 scripts/calib_sigma_rel.py --from-csv data/calibration/sigma_rel_frames.csv   # recompute only

N3 for every frame z2 = beta2 - beta1, z3 = beta3 - beta1 (angles, not columns, with the current alpha, u0)
N4 sigma_rel = the larger of std(z2), std(z3)
N5 never below sqrt(2)/alpha (one pixel's flicker in each of two markers); R = sigma_rel^2 in the estimator
Also printed: std of each single bearing, to show the shared part (heading wobble) that the difference cancels.
Frames: data/calibration/sigma_rel_frames.csv. This run never sees the tag-to-tag tape distances.
"""
import argparse
import math

import numpy as np

from p5common import CALIB_DIR, C, append_csv, collect_frames, next_step, now_str, read_csv
from kf_tags.estimator import bearing

FRAMES_CSV = CALIB_DIR / 'sigma_rel_frames.csv'
COLS = ['time', 'stamp', 'u1', 'u2', 'u3']


def compute(us, alpha, u0):
    b = np.array([[bearing(u, alpha, u0) for u in row] for row in us])
    z2, z3 = b[:, 1] - b[:, 0], b[:, 2] - b[:, 0]
    s2, s3 = float(np.std(z2, ddof=1)), float(np.std(z3, ddof=1))
    floor = math.sqrt(2.0) / alpha
    return dict(n=len(us), std_z2=s2, std_z3=s3, measured=max(s2, s3), floor=floor, sigma_rel=max(s2, s3, floor),
                std_b=[float(v) for v in np.std(b, axis=0, ddof=1)], mean_z2=float(np.mean(z2)),
                mean_z3=float(np.mean(z3)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--frames', type=int, default=300)
    ap.add_argument('--from-csv')
    a = ap.parse_args()
    cfg = C.load()
    alpha, u0 = float(cfg['camera']['alpha']), float(cfg['camera']['u0'])
    if a.from_csv:
        us = [[float(r[f'u{i}']) for i in (1, 2, 3)] for r in read_csv(a.from_csv)]
    else:
        if a.frames < 200:
            raise SystemExit('N3 asks for at least 200 frames')
        if FRAMES_CSV.exists():
            FRAMES_CSV.unlink()
        frames, ok = collect_frames(a.frames)
        good = [f for f in frames if ok(f)][:a.frames]
        us = [f[2] for f in good]
        append_csv(FRAMES_CSV, COLS, [[f'{f[0]:.3f}', f'{f[1]:.6f}', *(f'{u:.3f}' for u in f[2])] for f in good])
        if len(us) < 200:
            raise SystemExit(f'only {len(us)} complete frames: N3 needs >= 200')
    r = compute(us, alpha, u0)
    mr = 1000
    print(f'\nN3  {r["n"]} frames with all three tags (alpha {alpha:.1f}, u0 {u0:.1f})')
    print(f'    single bearings std: {", ".join(f"{v * mr:.3f}" for v in r["std_b"])} mrad')
    print(f'N4  std(z2) = {r["std_z2"] * mr:.3f} mrad   std(z3) = {r["std_z3"] * mr:.3f} mrad   '
          f'-> larger {r["measured"] * mr:.3f} mrad')
    print(f'N5  floor sqrt(2)/alpha = {r["floor"] * mr:.3f} mrad   ->  sigma_rel = {r["sigma_rel"] * mr:.3f} mrad'
          + ('   (the FLOOR: measured flicker is below one pixel)' if r['measured'] < r['floor'] else ''))
    rec = dict(step='N3-N5', date=now_str(), alpha=alpha, u0=u0, **r, file='data/calibration/sigma_rel_frames.csv')
    path = C.write_calibration({'noise': {'sigma_rel': float(r['sigma_rel'])}}, 'sigma_rel', rec)
    print(f'written to {path}')
    next_step('N6: python3 scripts/calib_tof.py --distance <tape m>   (three distances spanning D)')


if __name__ == '__main__':
    main()
