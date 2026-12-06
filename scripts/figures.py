#!/usr/bin/env python3
"""Report figures from the logged trials (recomputed with the current calibration, same as replay.py).

    python3 scripts/figures.py            # results/figures/*.png and *.pdf

fig_map          K29: plan view (start, halfway, rays, board, the three tags with 95 % ellipses) + a zoom per tag
                 showing every trial's estimate and ellipse (and the tape, once score.py has run)
fig_k27          how far the bearings moved the range (D - D_r) and the odometry (s - s_o), per trial
fig_k28          mean d2 over the accepted readings per trial (should be near 1) and the rejections
fig_convergence  one trial: D, y2, y3 with +-2 sigma after each reading (the K24 record)
fig_errors       only after score.py: signed error per pair and trial with +-2 sigma
Colours: Tag 1 blue, Tag 2 orange, Tag 3 aqua (validated categorical slots 1-3), the same in the video.
"""
import argparse
import json
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                   # noqa: E402
import numpy as np                                                # noqa: E402
from matplotlib.patches import Ellipse, FancyBboxPatch, Polygon   # noqa: E402

from p5common import RESULTS, ROOT, C                             # noqa: E402
from kf_tags import trial as T                                    # noqa: E402

FIG = RESULTS / 'figures'
TAG = {1: '#257de0', 2: '#f47230', 3: '#00b894'}
INK, INK2, GRID, BOARD = '#191919', '#666666', '#e6e6e6', '#b9b9b9'
PAIR_COLOR = {'d12': TAG[2], 'd13': TAG[3], 'd23': '#6a4ce2'}
LABEL = {'d12': 'Tags 1–2', 'd13': 'Tags 1–3', 'd23': 'Tags 2–3'}


def style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 9.5, 'axes.titlesize': 10.5, 'axes.titleweight': 'bold',
        'axes.labelsize': 9.5, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
        'ytick.color': INK2, 'text.color': INK, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.7,
        'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'savefig.dpi': 220,
        'figure.dpi': 110, 'axes.axisbelow': True, 'lines.linewidth': 2})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(FIG / f'{name}.{ext}', bbox_inches='tight')
    plt.close(fig)
    print(FIG / f'{name}.png')


def ellipse(kf, tag, **kw):
    centre, semi, vecs = kf.ellipse(tag)
    ang = math.degrees(math.atan2(vecs[1, 1], vecs[0, 1]))      # direction of the larger axis
    return Ellipse(centre, 2 * semi[1], 2 * semi[0], angle=ang, **kw)


def robot(ax, x, color, label=None):
    L, W = 0.32, 0.24                                             # EP footprint, camera at the front centre
    pts = np.array([[x - L, -W / 2], [x, -W / 2], [x + 0.04, 0], [x, W / 2], [x - L, W / 2]])
    ax.add_patch(Polygon(pts, closed=True, fc=color, ec='white', lw=1.5, alpha=0.9, zorder=4, label=label))


# ------------------------------------------------------------------ figures
def fig_map(results, tape):
    fig = plt.figure(figsize=(12, 4.9))
    gs = fig.add_gridspec(3, 2, width_ratios=[2.3, 1], hspace=0.75, wspace=0.16)
    ax = fig.add_subplot(gs[:, 0])
    D = np.mean([r.x[0] for r in results])
    s = np.mean([r.x[1] for r in results])
    ys = {1: 0.0, 2: np.mean([r.x[2] for r in results]), 3: np.mean([r.x[3] for r in results])}
    ax.add_patch(FancyBboxPatch((D - 0.012, min(ys.values()) - 0.2), 0.024, max(ys.values()) - min(ys.values()) + 0.4,
                                boxstyle='round,pad=0,rounding_size=0.006', fc=BOARD, ec='none', zorder=2))
    ax.text(D, max(ys.values()) + 0.23, 'board', color=INK2, fontsize=8.5, va='bottom', ha='center')
    ax.plot([0, s], [0, 0], color=INK2, lw=1.3, ls=(0, (5, 3)), zorder=3)
    ax.annotate('', xy=(s, -0.36), xytext=(0, -0.36), arrowprops=dict(arrowstyle='<->', color=INK2, lw=1))
    ax.text(s / 2, -0.40, f's = {s:.3f} m (odometry, corrected)', ha='center', va='top', color=INK2, fontsize=8.5)
    ax.annotate('', xy=(D, -0.62), xytext=(0, -0.62), arrowprops=dict(arrowstyle='<->', color=INK2, lw=1))
    ax.text(D / 2, -0.66, f'D = {D:.3f} m (ToF + odometry + bearings)', ha='center', va='top', color=INK2, fontsize=8.5)
    for k in (1, 2, 3):
        for x0 in (0.0, s):
            ax.plot([x0, D], [0, ys[k]], color=TAG[k], lw=0.9, alpha=0.45, zorder=3)
    robot(ax, 0.0, '#9a9a9a')
    robot(ax, s, '#5c5c5c')
    ax.text(-0.02, 0.17, 'start (0, 0)', ha='center', fontsize=8.5, color=INK)
    ax.text(s, 0.17, 'halfway', ha='center', fontsize=8.5, color=INK)
    for k in (1, 2, 3):
        rep = results[len(results) // 2]
        e = ellipse(rep.kf, k, fc=TAG[k], ec=TAG[k], alpha=0.22, lw=1.2, zorder=5)
        ax.add_patch(e)
        ax.plot(D, ys[k], 'o', ms=8, color=TAG[k], mec='white', mew=2, zorder=6)
        ax.text(D + 0.17, ys[k], f'Tag {k}\n({D:.3f}, {ys[k]:+.3f})', va='center', fontsize=9, color=INK)
    ax.set_aspect('equal')
    ax.set_xlim(-0.42, D + 0.72)
    ax.set_ylim(min(ys.values()) - 0.45, max(ys.values()) + 0.35)
    ax.set_xlabel('x (m): from the camera at the start through Tag 1')
    ax.set_ylabel('y (m): + to the left')
    ax.set_title(f'Estimated map, {len(results)} trials (mean; ellipses: 95 %, trial {rep.name[-2:]})', loc='left')

    for row, k in enumerate((1, 2, 3)):
        z = fig.add_subplot(gs[row, 1])
        for r in results:
            e = ellipse(r.kf, k, fc='none', ec=TAG[k], lw=1, alpha=0.55)
            z.add_patch(e)
            yk = 0.0 if k == 1 else r.x[k]
            z.plot(r.x[0], yk, 'o', ms=4.5, color=TAG[k], mec='white', mew=0.8, zorder=4)
        if tape and k > 1:
            yt = tape['d12'] if k == 2 else -tape['d13']
            z.axhline(yt, color=INK, lw=1, ls=(0, (4, 2)))
            z.text(0.99, yt, 'tape ', transform=z.get_yaxis_transform(), va='bottom', ha='right', fontsize=8,
                   color=INK)
        z.set_title(f'Tag {k}: every trial, 95 % ellipses' + (' (y ≡ 0)' if k == 1 else ''),
                    loc='left', fontsize=9.5)
        z.set_xlim(D - 0.16, D + 0.16)
        yc = ys[k]
        z.set_ylim(yc - 0.045, yc + 0.045)
        z.set_ylabel('y (m)', fontsize=8.5)
        z.tick_params(labelsize=8)
        if row == 2:
            z.set_xlabel('x (m)   (zoom, axes not to the same scale)', fontsize=8.5)
    save(fig, 'fig_map')


def fig_k27(rows):
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.2), sharey=False)
    n = np.arange(1, len(rows) + 1)
    for ax, key, sig, title in ((axs[0], 'dD', 'sigma_r', 'Range: D − D$_r$'), (axs[1], 'ds', 'sigma_s',
                                                                                 'Odometry: s − s$_o$')):
        v = np.array([1000 * r[key] for r in rows])
        sg = np.array([1000 * r[sig] for r in rows])
        ax.fill_between(n, -sg, sg, color=GRID, alpha=0.7, lw=0, step='mid', label='±1σ of the sensor')
        ax.bar(n, v, width=0.55, color=TAG[1], ec='white', lw=2)
        for x, y in zip(n, v):
            ax.text(x, y + (2 if y >= 0 else -2), f'{y:+.0f}', ha='center', va='bottom' if y >= 0 else 'top',
                    fontsize=8, color=INK)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(n)
        ax.set_xticklabels([r['trial'][-2:] for r in rows])
        ax.set_xlabel('trial')
        ax.set_ylabel('moved by the bearings (mm)')
        ax.set_title(title, loc='left')
        ax.grid(axis='x', visible=False)
    axs[0].legend(loc='lower right', fontsize=8)
    fig.suptitle('K27: how far the bearings moved each sensor', x=0.01, ha='left', fontweight='bold', fontsize=11)
    fig.tight_layout()
    save(fig, 'fig_k27')


def fig_k28(rows):
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    n = np.arange(1, len(rows) + 1)
    v = [r['mean_d2'] for r in rows]
    ax.bar(n, v, width=0.55, color=TAG[1], ec='white', lw=2)
    ax.axhline(1.0, color=INK, lw=1.2, ls=(0, (4, 2)))
    ax.text(n[-1] + 0.45, 1.0, 'ideal 1', va='bottom', ha='right', fontsize=8, color=INK)
    for x, y, r in zip(n, v, rows):
        ax.text(x, y + 0.03, f'{y:.2f}\n{r["rejected"]} rej.', ha='center', va='bottom', fontsize=7.5, color=INK)
    ax.set_xticks(n)
    ax.set_xticklabels([r['trial'][-2:] for r in rows])
    ax.set_xlabel('trial')
    ax.set_ylabel('mean d² (accepted readings)')
    ax.set_ylim(0, max(1.4, max(v) * 1.35))
    ax.set_title('K28: was σ$_{rel}$ honest?  (gate d² > 3.84 rejects)', loc='left')
    ax.grid(axis='x', visible=False)
    fig.tight_layout()
    save(fig, 'fig_k28')


def fig_convergence(res):
    hist = res.kf.history
    i = np.arange(1, len(hist) + 1)
    X = np.array([h.x for h in hist])
    S = np.array([h.sigma for h in hist])
    n_start = sum(1 for h in hist if h.reading.where == 'start')
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.1))
    for ax, j, name, c in ((axs[0], 0, 'D (m)', TAG[1]), (axs[1], 2, 'y$_2$ (m)', TAG[2]), (axs[2], 3, 'y$_3$ (m)', TAG[3])):
        ax.fill_between(i, X[:, j] - 2 * S[:, j], X[:, j] + 2 * S[:, j], color=c, alpha=0.18, lw=0)
        ax.plot(i, X[:, j], color=c)
        ax.axvline(n_start + 0.5, color=INK2, lw=1, ls=(0, (4, 2)))
        ax.text(n_start * 0.5, 1.0, 'start', transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=8,
                color=INK2)
        ax.text(n_start + (len(hist) - n_start) * 0.5, 1.0, 'halfway', transform=ax.get_xaxis_transform(),
                ha='center', va='bottom', fontsize=8, color=INK2)
        ax.set_xlabel('reading (one relative bearing each)')
        ax.set_title(name, loc='left', pad=14)
        lo, hi = np.percentile(X[:, j] - 2 * S[:, j], 2), np.percentile(X[:, j] + 2 * S[:, j], 98)
        ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
    fig.suptitle(f'Filter after each reading, {res.name} (band: ±2σ)', x=0.01, ha='left', fontweight='bold', fontsize=11)
    fig.tight_layout()
    save(fig, 'fig_convergence')


def fig_errors(scores):
    trials = scores['trials']
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    n = np.arange(1, len(trials) + 1)
    for ax, p in zip(axs, ('d12', 'd13', 'd23')):
        e = np.array([1000 * t[f'{p}_err'] for t in trials])
        sg = np.array([1000 * t[f'{p}_sigma'] for t in trials])
        ax.axhline(0, color=INK2, lw=1)
        ax.errorbar(n, e, yerr=2 * sg, fmt='o', ms=7, color=PAIR_COLOR[p], mec='white', mew=1.5, ecolor=PAIR_COLOR[p],
                    elinewidth=1.4, capsize=3)
        m = scores['pairs'][p]['mean_signed'] * 1000
        ax.axhline(m, color=PAIR_COLOR[p], lw=1, ls=(0, (4, 2)))
        ax.text(n[-1] + 0.3, m, f'mean {m:+.1f}', va='bottom', ha='right', fontsize=8, color=INK)
        ax.set_xticks(n)
        ax.set_xticklabels([t['trial'][-2:] for t in trials])
        ax.set_xlabel('trial')
        ax.set_title(f'{LABEL[p]}: MAE {1000 * scores["pairs"][p]["mae"]:.1f} mm', loc='left')
        ax.grid(axis='x', visible=False)
    axs[0].set_ylabel('estimate − tape (mm), bars ±2σ')
    fig.tight_layout()
    save(fig, 'fig_errors')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--convergence-trial', help='e.g. trial_01 (default: the first)')
    a = ap.parse_args()
    style()
    cfg = C.load()
    results = [T.estimate(f, cfg) for f in T.trial_folders(ROOT) if T.load_summary(f).get('valid')]
    if not results:
        raise SystemExit('no valid trial')
    rows = [r.as_dict() for r in results]
    scores_file = RESULTS / 'summary.json'
    scores = json.loads(scores_file.read_text()) if scores_file.exists() else None
    tape = scores['tape'] if scores else None
    fig_map(results, tape)
    fig_k27(rows)
    fig_k28(rows)
    conv = next((r for r in results if r.name == a.convergence_trial), results[0])
    fig_convergence(conv)
    if scores:
        fig_errors(scores)


if __name__ == '__main__':
    main()
