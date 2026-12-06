#!/usr/bin/env python3
"""Where the planned tags land in the picture, at the start and at halfway, with the measured camera.

    python3 scripts/check_layout.py                                  # the layout in params.yaml (layout_plan)
    python3 scripts/check_layout.py --D 2.0 --y2 0.5 --y3 -0.375 --tag-size 0.155
    python3 scripts/check_layout.py --alpha 905 --u0 640             # the sheet's course camera

Checks the sheet's rule (1.6 <= D <= 2.6, |y| <= D/4), the margin to the picture edge (including half the tag and
a heading error), the tag width in pixels (detection), and the N5 floor.
"""
import argparse
import math

from p5common import C


def main():
    cfg = C.load()
    lay, cam = cfg['layout_plan'], cfg['camera']
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--D', type=float, default=lay['D'])
    ap.add_argument('--y2', type=float, default=lay['y2'])
    ap.add_argument('--y3', type=float, default=lay['y3'])
    ap.add_argument('--tag-size', type=float, default=lay['tag_size'])
    ap.add_argument('--alpha', type=float, default=cam['alpha'])
    ap.add_argument('--u0', type=float, default=cam['u0'])
    ap.add_argument('--width', type=int, default=cam['width'])
    ap.add_argument('--heading-error', type=float, default=5.0, help='deg')
    ap.add_argument('--min-px', type=float, default=45.0, help='tag width needed for reliable detection (px)')
    a = ap.parse_args()
    D, ys = a.D, {1: 0.0, 2: a.y2, 3: a.y3}
    ok = True
    print(f'camera alpha {a.alpha:.1f} px, u0 {a.u0:.1f} px: half-field {math.degrees(math.atan(a.u0 / a.alpha)):.2f} deg '
          f'left, {math.degrees(math.atan((a.width - a.u0) / a.alpha)):.2f} deg right')
    rule = 1.6 <= D <= 2.6 and abs(a.y2) <= D / 4 + 1e-9 and abs(a.y3) <= D / 4 + 1e-9 and a.y2 * a.y3 < 0
    print(f'sheet rule (1.6 <= D <= 2.6, |y| <= D/4 = {D / 4:.3f}, opposite sides): {"OK" if rule else "BROKEN"}')
    ok &= rule
    print(f'\n{"":8} {"tag":>4} {"range":>6} {"bearing":>8} {"u px":>7} {"width px":>8} {"edge margin px":>15}')
    for where, depth in (('start', D), ('halfway', D / 2)):
        for k, y in ys.items():
            rng = math.hypot(depth, y)
            beta = math.atan2(y, depth)
            u = a.u0 - a.alpha * math.tan(beta)
            wpx = a.alpha * a.tag_size / rng
            worst = []
            for dh in (-a.heading_error, a.heading_error):
                uu = a.u0 - a.alpha * math.tan(beta + math.radians(dh))
                worst.append(min(uu - wpx / 2, a.width - uu - wpx / 2))
            margin = min(worst)
            flag = '' if margin > 0 and wpx >= a.min_px else '  <-- CHECK'
            ok &= not flag
            print(f'{where:8} {k:4d} {rng:6.3f} {math.degrees(beta):+8.2f} {u:7.1f} {wpx:8.1f} {margin:15.1f}{flag}')
    print(f'\nN5 floor sqrt(2)/alpha = {1000 * math.sqrt(2) / a.alpha:.3f} mrad')
    print(f'a 1 % error in alpha -> about 1 % in every pairwise distance '
          f'({10 * abs(a.y2):.1f}, {10 * abs(a.y3):.1f}, {10 * abs(a.y2 - a.y3):.1f} mm)')
    print('\nLAYOUT OK' if ok else '\nLAYOUT NEEDS A LOOK (see the flags)')


if __name__ == '__main__':
    main()
