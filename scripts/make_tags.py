#!/usr/bin/env python3
"""Printable tags: docs/tags_print.pdf, one A4 page per tag (tag36h11 IDs from params.yaml), black square of
layout_plan.tag_size (200 mm), with centre ticks on all four sides for taping centre-to-centre.

    python3 scripts/make_tags.py
    python3 scripts/make_tags.py --size 0.18

Print at 100 % (no 'fit to page'), then MEASURE the black square with a ruler: the bearing does not care about its
size, but detection range does. Glue on the white matt board; the board is the white quiet zone around the tag.
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                    # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages                # noqa: E402
from matplotlib.patches import Rectangle                           # noqa: E402

from p5common import ROOT, C                                       # noqa: E402
import sys                                                         # noqa: E402
sys.path.insert(0, str(ROOT / 'src' / 'rm_tag_map'))
from rm_tag_map.detect import marker_image                        # noqa: E402

A4 = (210.0, 297.0)                                                # mm
MM = 1 / 25.4


def main():
    cfg = C.load()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--size', type=float, default=cfg['layout_plan']['tag_size'], help='black square, m')
    a = ap.parse_args()
    s = a.size * 1000
    out = ROOT / 'docs' / 'tags_print.pdf'
    with PdfPages(out) as pdf:
        for k, tag_id in enumerate(cfg['tags']['ids'], start=1):
            fig = plt.figure(figsize=(A4[0] * MM, A4[1] * MM))
            ax = fig.add_axes([0, 0, 1, 1])
            ax.set_xlim(0, A4[0])
            ax.set_ylim(0, A4[1])
            ax.axis('off')
            x0, y0 = (A4[0] - s) / 2, (A4[1] - s) / 2 + 20
            cells = marker_image(tag_id, 80)[5::10, 5::10]        # one value per cell (8 x 8), row 0 = top
            c = s / cells.shape[0]
            for i, row in enumerate(cells):                       # vector squares: crisp at any printer resolution
                for j, v in enumerate(row):
                    if v < 128:
                        ax.add_patch(Rectangle((x0 + j * c, y0 + s - (i + 1) * c), c, c, fc='black', ec='black',
                                               lw=0.3))
            cx, cy = A4[0] / 2, y0 + s / 2
            for (xa, ya, xb, yb) in ((cx, y0 - 2, cx, y0 - 9), (cx, y0 + s + 2, cx, y0 + s + 9),
                                     (x0 - 2, cy, x0 - 9, cy) if x0 > 10 else (0, 0, 0, 0),
                                     (x0 + s + 2, cy, x0 + s + 9, cy) if x0 > 10 else (0, 0, 0, 0)):
                ax.plot([xa, xb], [ya, yb], color='black', lw=0.6)
            ax.text(A4[0] / 2, y0 - 16, f'Tag {k}  ·  tag36h11 ID {tag_id}  ·  black square {s:.0f} mm  ·  '
                                        f'print at 100 % and measure', ha='center', va='top', fontsize=9)
            ax.text(A4[0] / 2, y0 - 24, 'ticks mark the centre lines (tape the pairwise distances between centres)',
                    ha='center', va='top', fontsize=7.5, color='#555555')
            pdf.savefig(fig)
            plt.close(fig)
    print(out)


if __name__ == '__main__':
    main()
