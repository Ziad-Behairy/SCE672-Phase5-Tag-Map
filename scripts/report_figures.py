#!/usr/bin/env python3
"""Report figures that are photographs: the labelled setup (a frame of the filmed trial) and what the robot saw.

    python3 scripts/report_figures.py --trial 5 --phone data/phone/phone_trial.mp4 --phone-frame 0
Output: report/figures/fig_setup_photo.png, report/figures/fig_robot_view.png
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'report' / 'figures'
TAG = {1: '#2A78D6', 2: '#EB6834', 3: '#0F9E7E'}


def setup_photo(clip, k):
    tr = json.loads(Path(clip).with_suffix('.track.json').read_text())
    o = tr['frames'][k]
    img = cv2.cvtColor(cv2.imread(str(Path(clip).parent / 'frames' / f'{k:04d}.jpg')), cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(4.6, 8.2), dpi=220)
    ax.imshow(img, interpolation='lanczos')
    ax.set_axis_off()
    box = dict(boxstyle='round,pad=0.3', fc='white', ec='none', alpha=0.88)
    for key, t in o['tags'].items():
        kk = int(key)
        c = t['corners'] + [t['corners'][0]]
        ax.plot([p[0] for p in c], [p[1] for p in c], color=TAG[kk], lw=1.6)
        ax.annotate(f'Tag {kk}', t['c'], xytext=(t['c'][0] + (-30 if kk == 2 else 25 if kk == 3 else 0),
                                                 t['c'][1] - 48), color=TAG[kk], fontsize=8, fontweight='bold',
                    ha='center', bbox=box, arrowprops=dict(arrowstyle='-', color=TAG[kk], lw=0.8))
    cs = sorted(o['tags'][k_]['c'] for k_ in o['tags'])
    ax.plot([cs[0][0], cs[-1][0]], [cs[0][1], cs[-1][1]], ls='--', color='white', lw=1)
    if o.get('mark'):
        ax.annotate('tape mark at halfway', o['mark'], xytext=(o['mark'][0] + 60, o['mark'][1] + 30), fontsize=7.5,
                    bbox=box, arrowprops=dict(arrowstyle='->', lw=0.8))
    if o.get('board'):
        ax.annotate('board line: three tags,\none straight line', o['tags']['1']['c'],
                    xytext=(310, 40), fontsize=7.5, bbox=box, arrowprops=dict(arrowstyle='->', lw=0.8))
    ax.annotate('tape measure on the path\n(start mark to the board)', (255, 420), xytext=(300, 520), fontsize=7.5,
                bbox=box, arrowprops=dict(arrowstyle='->', lw=0.8))
    ax.annotate('RoboMaster EP Core at the start\n(camera on the arm, ToF on the chassis front)', (200, 650),
                xytext=(20, 805), fontsize=7.5, bbox=box, arrowprops=dict(arrowstyle='->', lw=0.8))
    fig.savefig(OUT / 'fig_setup_photo.png', bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def robot_view(trial):
    runs = sorted((ROOT / 'data' / 'frames' / f'trial_{trial:02d}').glob('*'))
    files = sorted(runs[-1].glob('*.jpg'))
    import csv
    rows = list(csv.DictReader(open(ROOT / 'data' / 'trials' / f'trial_{trial:02d}' / 'frames.csv')))
    stamps = {r['where']: float(r['stamp']) for r in rows}
    first = {}
    for r in rows:
        first.setdefault(r['where'], float(r['stamp']))
    picks = []
    for where in ('start_burst', 'half_burst'):
        ns = int(round(first[where] * 1e9))
        best = min(files, key=lambda p: abs(int(p.stem) - ns))
        picks.append(best)
    fig, axs = plt.subplots(1, 2, figsize=(10, 2.9), dpi=200)
    for ax, p, ttl in zip(axs, picks, ('(a) start: D$_r$ ahead, start burst', '(b) halfway: after the drive')):
        ax.imshow(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB))
        ax.set_title(ttl, fontsize=9)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(OUT / 'fig_robot_view.png', bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    return stamps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--trial', type=int, default=5)
    ap.add_argument('--phone', default=str(ROOT / 'data' / 'phone' / 'phone_trial.mp4'))
    ap.add_argument('--phone-frame', type=int, default=0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    setup_photo(a.phone, a.phone_frame)
    robot_view(a.trial)
    print(f'{OUT}/fig_setup_photo.png, fig_robot_view.png')


if __name__ == '__main__':
    main()
