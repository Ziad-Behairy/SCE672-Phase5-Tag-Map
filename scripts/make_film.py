#!/usr/bin/env python3
"""The Phase 5 film (1920x1080, 30 fps, H.264), drawn with cairo from the logs: every number on screen is logged.

  title -> the experiment -> calibration -> one trial in real time (phone footage with the tape ruler, the tags and
  the odometry marker drawn on it | robot camera | live map | live charts) -> the filter, one reading at a time
  -> five trials scored against the tape -> what we ran into -> end

    python3 scripts/make_film.py --trial 5 --phone data/phone/phone_trial.mp4 --phone-start 8.45
    python3 scripts/make_film.py --stills 3 12 40      # PNG stills at those film times, no video
--phone-start: log time (s) of the phone clip's first frame. The tape ruler uses the clip's .track.json
(scripts/phone_track.py): start mark at 0, the tape's mark at --mark-at m, the board end at --board-at m.
Output: results/video/phase5_film.mp4
"""
import argparse
import csv
import json
import math
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import cairo
import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p5common import RESULTS, ROOT, C  # noqa: E402
import make_video as MV  # noqa: E402
from kf_tags import trial as T  # noqa: E402
from kf_tags.estimator import TagFilter  # noqa: E402

W, H, FPS = 1920, 1080, 30
F = 'Inter'


def hexc(h, a=1.0):
    h = h.lstrip('#')
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)) + (a,)


BG, PANEL, PANEL2 = hexc('#090c11'), hexc('#0f141b'), hexc('#151c25')
LINE, GRID = hexc('#243040'), hexc('#18202b')
TEXT, MUTED, FAINT = hexc('#e9eef4'), hexc('#8d9aab'), hexc('#4c5868')
TAG = {1: hexc('#3d8ff0'), 2: hexc('#f2803a'), 3: hexc('#1fbf9a')}
GOOD, WARN, BAD, TAPE = hexc('#43d99a'), hexc('#f4bd4a'), hexc('#f06a63'), hexc('#ffd84a')
ROBOT = hexc('#c7cfda')
PAIR23 = hexc('#a98bf5')


# ------------------------------------------------------------------ small tools
def clamp(v, a=0.0, b=1.0):
    return max(a, min(b, v))


def ease(t):                         # cubic in-out
    t = clamp(t)
    return 4 * t * t * t if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


def eout(t):                         # expo out
    t = clamp(t)
    return 1 if t >= 1 else 1 - 2 ** (-10 * t)


def prog(t, a, b):
    return clamp((t - a) / (b - a)) if b > a else float(t >= a)


def col(c, a=None):
    return c if a is None else c[:3] + (c[3] * a,)


def src(ctx, c, a=1.0):
    ctx.set_source_rgba(c[0], c[1], c[2], c[3] * a)


def text(ctx, s, x, y, size=24, c=TEXT, bold=False, anchor='l', a=1.0, mono=False, track=0.0):
    ctx.select_font_face('DejaVu Sans Mono' if mono else F, cairo.FONT_SLANT_NORMAL,
                         cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size)
    ext = ctx.text_extents(s)
    w = ext.x_advance + track * max(len(s) - 1, 0)
    dx = {'l': 0, 'c': -w / 2, 'r': -w}[anchor[0]]
    src(ctx, c, a)
    if track:
        cx = x + dx
        for ch in s:
            ctx.move_to(cx, y)
            ctx.show_text(ch)
            cx += ctx.text_extents(ch).x_advance + track
    else:
        ctx.move_to(x + dx, y)
        ctx.show_text(s)
    return w


def rrect(ctx, x, y, w, h, r=14):
    r = max(0.0, min(r, abs(w) / 2, abs(h) / 2))
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    ctx.close_path()


def panel(ctx, x, y, w, h, a=1.0, title=None, sub=None, fill=PANEL):
    rrect(ctx, x, y, w, h, 16)
    src(ctx, fill, a)
    ctx.fill_preserve()
    src(ctx, LINE, a)
    ctx.set_line_width(1.2)
    ctx.stroke()
    if title:
        text(ctx, ''.join(ch.upper() if ch.isascii() else ch for ch in title), x + 22, y + 34, 15, MUTED, True, a=a,
             track=1.6)
        if sub:
            text(ctx, sub, x + w - 22, y + 34, 15, FAINT, anchor='r', a=a)


def line(ctx, pts, c, w=2.0, a=1.0, dash=None, cap=cairo.LINE_CAP_ROUND):
    if len(pts) < 2:
        return
    ctx.set_dash(dash or [])
    ctx.set_line_cap(cap)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.move_to(*pts[0])
    for p in pts[1:]:
        ctx.line_to(*p)
    src(ctx, c, a)
    ctx.set_line_width(w)
    ctx.stroke()
    ctx.set_dash([])


def dot(ctx, x, y, r, c, a=1.0, ring=None):
    ctx.arc(x, y, r, 0, 2 * math.pi)
    src(ctx, c, a)
    ctx.fill()
    if ring:
        ctx.arc(x, y, r + 3, 0, 2 * math.pi)
        src(ctx, ring, a)
        ctx.set_line_width(2)
        ctx.stroke()


def glow_dot(ctx, x, y, r, c, a=1.0):
    for k, al in ((3.2, 0.10), (2.1, 0.18)):
        ctx.arc(x, y, r * k, 0, 2 * math.pi)
        src(ctx, c, a * al)
        ctx.fill()
    dot(ctx, x, y, r, c, a)


def chip(ctx, x, y, s, c, a=1.0, size=16, fill_a=0.16, anchor='l', solid=False):
    ctx.select_font_face(F, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(size)
    w = ctx.text_extents(s).x_advance + 26
    h = size + 16
    x0 = x if anchor == 'l' else x - w if anchor == 'r' else x - w / 2
    rrect(ctx, x0, y, w, h, h / 2)
    if solid:
        src(ctx, BG, a * 0.82)
        ctx.fill_preserve()
    src(ctx, c, a * fill_a)
    ctx.fill_preserve()
    src(ctx, c, a * 0.7)
    ctx.set_line_width(1.2)
    ctx.stroke()
    text(ctx, s, x0 + 13, y + h / 2 + size * 0.36, size, c, True, a=a)
    return w


_img_cache = {}


def surface_from(path, maxn=96):
    key = str(path)
    if key in _img_cache:
        return _img_cache[key]
    im = cv2.imread(key, cv2.IMREAD_COLOR)
    bgra = cv2.cvtColor(im, cv2.COLOR_BGR2BGRA)
    surf = cairo.ImageSurface.create_for_data(bytearray(bgra.tobytes()), cairo.FORMAT_ARGB32, im.shape[1],
                                              im.shape[0], im.shape[1] * 4)
    if len(_img_cache) > maxn:
        _img_cache.clear()
    _img_cache[key] = surf
    return surf


def blit(ctx, surf, x, y, w, h, a=1.0, r=14):
    ctx.save()
    rrect(ctx, x, y, w, h, r)
    ctx.clip()
    ctx.translate(x, y)
    ctx.scale(w / surf.get_width(), h / surf.get_height())
    ctx.set_source_surface(surf, 0, 0)
    ctx.get_source().set_filter(cairo.FILTER_GOOD)
    ctx.paint_with_alpha(a)
    ctx.restore()


# ------------------------------------------------------------------ data
class Film:
    def __init__(self, a):
        self.cfg = C.load()
        self.trial = a.trial
        self.td = MV.TrialData(ROOT / 'data' / 'trials' / f'trial_{a.trial:02d}', self.cfg)
        td = self.td
        # the filter again, keeping every Step (gate d2, accepted) and P
        r = td.res
        rds = T.readings_from_frames(td.frames, td.alpha, td.u0)
        f2 = next(x.z for x in rds if x.where == 'halfway' and x.tag == 2)
        f3 = next(x.z for x in rds if x.where == 'halfway' and x.tag == 3)
        kf = TagFilter.init(r.D_r, r.s_o, r.sigma_r, r.sigma_s, r.sigma_rel, f2, f3)
        self.steps = [dict(x=kf.x.copy(), P=kf.P.copy(), st=None)]
        for rd in rds:
            st = kf.update(rd)
            self.steps.append(dict(x=kf.x.copy(), P=kf.P.copy(), st=st))
        self.phase_t = {}
        for row in td.frames:
            self.phase_t.setdefault(row['where'], row['t'])
        self.move_t = float(td.odo_t[np.argmax(td.odo_s > 0.003)])
        self.stop_t = self.phase_t.get('stop', td.t_end)
        self.half_t = self.phase_t.get('half_burst', td.t_end)
        self.D_r, self.s_o = r.D_r, r.s_o
        self.est = r.x
        # five trials
        self.rows = list(csv.DictReader(open(RESULTS / 'estimates.csv')))
        tape = yaml.safe_load(open(ROOT / 'data' / 'tape.yaml'))
        self.tape = {k: float(tape[k]) for k in ('d12', 'd13', 'd23')}
        self.calib = yaml.safe_load(open(ROOT / 'config' / 'calibration.yaml'))
        self.tof_pts = list(csv.DictReader(open(ROOT / 'data' / 'calibration' / 'tof_readings.csv')))
        self.alpha_pts = list(csv.DictReader(open(ROOT / 'data' / 'calibration' / 'alpha_points.csv')))
        # phone
        self.phone = None
        if a.phone:
            tr = json.loads(Path(a.phone).with_suffix('.track.json').read_text())
            self.phone = dict(track=tr, dir=Path(a.phone).parent / 'frames', start=a.phone_start,
                              mark_at=a.mark_at, board_at=a.board_at)

    # odometry, readings
    def s_at(self, t):
        return self.td.s_at(t)

    def row_at(self, t):
        return self.td.frame_at(t)


# ------------------------------------------------------------------ the map (world metres -> pixels)
class Map:
    def __init__(self, x, y, w, h, xr=(-0.55, 2.25), yr=(-0.62, 0.70)):
        self.k = min(w / (xr[1] - xr[0]), h / (yr[1] - yr[0]))
        self.ox = x + (w - (xr[1] - xr[0]) * self.k) / 2 - xr[0] * self.k
        self.oy = y + (h - (yr[1] - yr[0]) * self.k) / 2 + yr[1] * self.k
        self.xr, self.yr = xr, yr

    def p(self, x, y):
        return (self.ox + x * self.k, self.oy - y * self.k)

    def grid(self, ctx, a=1.0):
        for gx in np.arange(0, self.xr[1] + 1e-6, 0.25):
            line(ctx, [self.p(gx, self.yr[0]), self.p(gx, self.yr[1])], GRID, 1, a)
        for gy in np.arange(-0.5, self.yr[1], 0.25):
            line(ctx, [self.p(self.xr[0], gy), self.p(self.xr[1], gy)], GRID, 1, a)
        line(ctx, [self.p(self.xr[0], 0), self.p(self.xr[1], 0)], LINE, 1, a, dash=[4, 6])

    def ruler(self, ctx, a=1.0, upto=None):
        y0 = self.yr[0] + 0.06
        x1 = self.xr[1] - 0.1 if upto is None else upto
        line(ctx, [self.p(0, y0), self.p(x1, y0)], MUTED, 1.5, a)
        for i in range(0, int(x1 * 20) + 1):
            gx = i * 0.05
            big = i % 10 == 0
            mid = i % 2 == 0
            hgt = 0.045 if big else 0.028 if mid else 0.015
            line(ctx, [self.p(gx, y0), self.p(gx, y0 + hgt)], MUTED, 1.4 if big else 1, a * (1 if big else 0.6))
            if big:
                text(ctx, f'{gx:.1f} m', *self.p(gx, y0 - 0.055), 13, MUTED, anchor='c', a=a)

    def robot(self, ctx, s, a=1.0, c=ROBOT, ghost=False):
        # camera at x = s; front bumper 0.12 m ahead, body 0.32 m long, 0.24 m wide
        fx = s + 0.12
        pts = [self.p(fx - 0.32, -0.12), self.p(fx - 0.02, -0.12), self.p(fx, -0.10), self.p(fx, 0.10),
               self.p(fx - 0.02, 0.12), self.p(fx - 0.32, 0.12)]
        ctx.move_to(*pts[0])
        for q in pts[1:]:
            ctx.line_to(*q)
        ctx.close_path()
        src(ctx, c, a * (0.10 if ghost else 0.22))
        ctx.fill_preserve()
        src(ctx, c, a * (0.45 if ghost else 0.9))
        ctx.set_line_width(1.6)
        ctx.set_dash([5, 5] if ghost else [])
        ctx.stroke()
        ctx.set_dash([])
        for wx in (fx - 0.28, fx - 0.07):                       # mecanum wheels
            for wy in (-0.135, 0.135):
                x0, y0 = self.p(wx, wy + 0.025)
                x1, y1 = self.p(wx + 0.06, wy - 0.025)
                rrect(ctx, x0, y0, x1 - x0, y1 - y0, 3)
                src(ctx, c, a * (0.25 if ghost else 0.55))
                ctx.fill()
        cx, cy = self.p(s, 0)
        dot(ctx, cx, cy, 4.5, TEXT if not ghost else MUTED, a)

    def ellipse(self, ctx, centre, P2, c, a=1.0, fill=True, scale=1.0):
        vals, vecs = np.linalg.eigh(P2)
        semi = 2.448 * np.sqrt(np.clip(vals, 1e-12, None)) * scale
        th = np.linspace(0, 2 * math.pi, 72)
        pts = [self.p(*(centre + vecs @ np.array([semi[0] * math.cos(q), semi[1] * math.sin(q)]))) for q in th]
        ctx.move_to(*pts[0])
        for q in pts[1:]:
            ctx.line_to(*q)
        ctx.close_path()
        if fill:
            src(ctx, c, a * 0.18)
            ctx.fill_preserve()
        src(ctx, c, a)
        ctx.set_line_width(1.8)
        ctx.stroke()


def tag_marker(ctx, x, y, k, a=1.0, size=16, label=True):
    rrect(ctx, x - size / 2, y - size / 2, size, size, 3)
    src(ctx, TAG[k], a)
    ctx.fill()
    rrect(ctx, x - size / 4, y - size / 4, size / 2, size / 2, 1.5)
    src(ctx, BG, a)
    ctx.fill()
    if label:
        text(ctx, f'Tag {k}', x + size, y + 6, 17, TAG[k], True, a=a)


# ------------------------------------------------------------------ scenes
def sc_title(ctx, f, t, d):
    a_in = eout(t / 1.2)
    # a slow drawing of the geometry behind the title
    m = Map(160, 220, 1600, 700, xr=(-0.4, 2.3), yr=(-0.62, 0.62))
    ys = {1: 0.0, 2: f.est[2], 3: f.est[3]}
    D = f.est[0]
    pr = ease(prog(t, 0.3, 3.2))
    for k in (1, 2, 3):
        x1, y1 = m.p(0, 0)
        x2, y2 = m.p(D, ys[k])
        line(ctx, [(x1, y1), (x1 + (x2 - x1) * pr, y1 + (y2 - y1) * pr)], TAG[k], 1.5, 0.35)
        if pr > 0.98:
            glow_dot(ctx, x2, y2, 6, TAG[k], 0.8 * eout((t - 3.2) / 0.6))
    text(ctx, 'SCE-672  ·  ADVANCED ROBOTICS  ·  PROJECT PHASE 5', W / 2, 400, 20, MUTED, True, 'c', a_in, track=3)
    ty = 500 + 30 * (1 - eout(t / 1.4))
    text(ctx, 'Mapping three tags from one range', W / 2, ty, 78, TEXT, True, 'c', eout((t - 0.2) / 1.2))
    text(ctx, 'One ToF range  ·  a straight half-drive on odometry  ·  relative bearings  ·  a 4-state Kalman filter',
         W / 2, 570, 26, MUTED, False, 'c', eout((t - 0.7) / 1.2))
    a2 = eout((t - 1.6) / 1.2)
    text(ctx, 'Ziad Aboelkhir', W / 2, 820, 30, TEXT, True, 'c', a2)
    text(ctx, 'KFUPM  ·  Prof. Aamer Iqbal Bhatti  ·  DJI RoboMaster EP Core  ·  ROS 2 Jazzy', W / 2, 862, 21,
         MUTED, False, 'c', a2)


def sc_setup(ctx, f, t, d):
    text(ctx, 'The experiment', 90, 108, 46, TEXT, True, a=eout(t / 0.8))
    text(ctx, 'Everything is measured from the camera at the start: +x through Tag 1, +y to the left.', 90, 150, 22,
         MUTED, a=eout((t - 0.3) / 0.8))
    panel(ctx, 70, 190, 1140, 800, eout(t / 0.6))
    m = Map(90, 230, 1100, 740, xr=(-0.45, 2.25), yr=(-0.66, 0.70))
    m.grid(ctx, eout(t / 0.8))
    m.ruler(ctx, eout((t - 0.2) / 0.8))
    D = f.est[0]
    s = f.est[1]
    ys = {1: 0.0, 2: f.est[2], 3: f.est[3]}
    pb = ease(prog(t, 0.5, 1.6))
    line(ctx, [m.p(D, -0.55), m.p(D, -0.55 + 1.15 * pb)], hexc('#6b7788'), 9, 0.9, cap=cairo.LINE_CAP_BUTT)
    text(ctx, 'board', *m.p(D + 0.05, 0.62), 16, MUTED, a=pb)
    for k in (1, 2, 3):
        tag_marker(ctx, *m.p(D, ys[k]), k, eout((t - 1.2 - 0.2 * k) / 0.5))
    m.robot(ctx, 0, eout((t - 0.6) / 0.6))
    text(ctx, 'start (0, 0)', *m.p(-0.30, 0.20), 16, MUTED, a=eout((t - 0.9) / 0.5))
    # step 1: range
    p1 = prog(t, 2.2, 3.2)
    if p1 > 0:
        x0, y0 = m.p(0.095, 0)
        x1, _ = m.p(D, 0)
        line(ctx, [(x0, y0 + 14), (x0 + (x1 - x0) * ease(p1), y0 + 14)], WARN, 3, 0.9)
        text(ctx, 'ToF range once', x0 + 10, y0 + 40, 15, WARN, True, a=p1)
    # step 2: start bearings
    p2 = ease(prog(t, 3.3, 4.3))
    for k in (1, 2, 3):
        x0, y0 = m.p(0, 0)
        x1, y1 = m.p(D, ys[k])
        line(ctx, [(x0, y0), (x0 + (x1 - x0) * p2, y0 + (y1 - y0) * p2)], TAG[k], 1.6, 0.75)
    # step 3: drive
    p3 = ease(prog(t, 4.6, 6.2))
    if p3 > 0:
        m.robot(ctx, 0, 0.6, ghost=True)
        m.robot(ctx, s * p3, 1.0)
    # step 4: halfway bearings
    p4 = ease(prog(t, 6.4, 7.3))
    for k in (1, 2, 3):
        x0, y0 = m.p(s, 0)
        x1, y1 = m.p(D, ys[k])
        line(ctx, [(x0, y0), (x0 + (x1 - x0) * p4, y0 + (y1 - y0) * p4)], TAG[k], 1.6, 0.75)
    if p4 > 0.5:
        text(ctx, 'halfway', *m.p(s - 0.12, 0.20), 16, MUTED, a=p4)
    # step list
    steps = [('Range once', 'ToF to the board:  D_r = r + Δx', 2.2),
             ('Start burst', '40 frames, all three tags:  z_i = β_i − β_1', 3.3),
             ('Drive straight', 'half of D_r, on odometry only', 4.6),
             ('Halfway burst', 'the same three tags, 40 frames', 6.4),
             ('Kalman filter', 'x = (D, s, y₂, y₃), one scalar reading at a time', 7.5)]
    for i, (h1, h2, t0) in enumerate(steps):
        a = eout((t - t0) / 0.6)
        on = t0 <= t < (steps[i + 1][2] if i + 1 < len(steps) else 99)
        y = 240 + i * 140
        dot(ctx, 1290, y + 20, 22, TEXT if on else PANEL2, a, ring=LINE)
        text(ctx, str(i + 1), 1290, y + 28, 22, BG if on else MUTED, True, 'c', a)
        text(ctx, h1, 1335, y + 18, 30, TEXT, True, a=a)
        text(ctx, h2, 1335, y + 54, 20, MUTED, a=a)


def mini_axes(ctx, x, y, w, h, xr, yr, a):
    line(ctx, [(x, y + h), (x + w, y + h)], LINE, 1, a)
    line(ctx, [(x, y), (x, y + h)], LINE, 1, a)

    def P(u, v):
        return (x + (u - xr[0]) / (xr[1] - xr[0]) * w, y + h - (v - yr[0]) / (yr[1] - yr[0]) * h)
    return P


def sc_calib(ctx, f, t, d):
    text(ctx, 'Calibration, before any trial', 90, 108, 46, TEXT, True, a=eout(t / 0.8))
    text(ctx, 'Noise and bias from dedicated runs only, never from the scored distances.', 90, 150, 22, MUTED,
         a=eout((t - 0.3) / 0.8))
    cal = f.calib
    cards = [(70, 'Camera  α, u₀'), (520, 'ToF bias  (N6)'), (970, 'Relative bearing  σ_rel  (N3–N5)'),
             (1420, 'Travel  σ_s  (N7)')]
    for i, (x, title) in enumerate(cards):
        a = eout((t - 0.3 - 0.35 * i) / 0.7)
        yy = 200 + 40 * (1 - a)
        panel(ctx, x, yy, 430, 790, a, title)
        cx, cy = x + 30, yy + 80
        g = eout((t - 1.0 - 0.35 * i) / 1.6)
        if i == 0:
            pts = f.alpha_pts
            P = mini_axes(ctx, cx + 20, cy + 40, 350, 300, (-0.7, 0.7), (350, 960), a)
            alpha, u0 = cal['camera']['alpha'], cal['camera']['u0']
            lens = f.cfg['robot']['lens_behind_front']
            xs = np.linspace(-0.68, 0.68, 40)
            line(ctx, [P(v, u0 - alpha * v / (1.30 + lens)) for v in xs[:max(2, int(40 * g))]], TAG[1], 2.5, a)
            for p in pts:
                dot(ctx, *P(float(p['left']), float(p['u_mean'])), 7, TEXT, a * g, ring=TAG[1])
            text(ctx, 'tag offset at 1.30 m (m)', cx + 195, cy + 380, 14, FAINT, anchor='c', a=a)
            text(ctx, 'u (px)', cx + 10, cy + 30, 14, FAINT, a=a)
            text(ctx, f'α = {alpha:.1f} px', cx, cy + 450, 40, TEXT, True, a=a * g)
            text(ctx, f'u₀ = {u0:.1f} px', cx, cy + 500, 24, MUTED, a=a * g)
            text(ctx, 'three taped positions, pinhole fit', cx, cy + 560, 18, MUTED, a=a * g)
            text(ctx, '1 % in α = 1 % in every distance', cx, cy + 590, 18, MUTED, a=a * g)
        elif i == 1:
            tc = cal['tof_correction']
            groups = {}
            for p in f.tof_pts:
                groups.setdefault(float(p['tape']), []).append(float(p['reading']))
            P = mini_axes(ctx, cx + 20, cy + 40, 350, 300, (1.1, 1.9), (0.0, 0.10), a)
            rs = np.linspace(1.15, 1.88, 30)
            line(ctx, [P(r, tc['c0'] + tc['c1'] * r) for r in rs[:max(2, int(30 * g))]], WARN, 2.5, a)
            for tp, rd in groups.items():
                for r in rd[::3]:
                    dot(ctx, *P(r, r - tp), 2.2, WARN, a * g * 0.5)
                rm = float(np.mean(rd))
                dot(ctx, *P(rm, rm - tp), 7, TEXT, a * g, ring=WARN)
            text(ctx, 'reading r (m)', cx + 195, cy + 380, 14, FAINT, anchor='c', a=a)
            text(ctx, 'bias (m)', cx + 10, cy + 30, 14, FAINT, a=a)
            text(ctx, f'+{100 * tc["c1"]:.2f} % · r', cx, cy + 450, 40, TEXT, True, a=a * g)
            text(ctx, f'{1000 * tc["c0"]:+.1f} mm offset  ·  σ_r = {1000 * cal["noise"]["sigma_r"]:.1f} mm',
                 cx, cy + 500, 22, MUTED, a=a * g)
            text(ctx, '3 distances × 50 readings', cx, cy + 560, 18, MUTED, a=a * g)
            text(ctx, 'beam tilted 12° up: off the floor', cx, cy + 590, 18, MUTED, a=a * g)
        elif i == 2:
            srel = cal['noise']['sigma_rel']
            fl = math.sqrt(2) / cal['camera']['alpha']
            P = mini_axes(ctx, cx + 20, cy + 40, 350, 300, (0, 1), (0, 2.6), a)
            bars = [('measured', 0.132, MUTED), ('floor √2/α', fl * 1000, TAG[3])]
            for j, (nm, v, c) in enumerate(bars):
                x0, y0 = P(0.18 + 0.42 * j, 0)
                _, y1 = P(0, v * g)
                rrect(ctx, x0, y1, 110, y0 - y1, 6)
                src(ctx, c, a * 0.85)
                ctx.fill()
                text(ctx, f'{v:.3f}', x0 + 55, y1 - 10, 18, TEXT, True, 'c', a * g)
                text(ctx, nm, x0 + 55, y0 + 24, 15, MUTED, anchor='c', a=a)
            text(ctx, 'mrad', cx + 10, cy + 30, 14, FAINT, a=a)
            text(ctx, f'σ_rel = {1000 * srel:.3f} mrad', cx, cy + 450, 40, TEXT, True, a=a * g)
            text(ctx, '300 frames parked at halfway', cx, cy + 500, 22, MUTED, a=a * g)
            text(ctx, 'flicker below one pixel:', cx, cy + 560, 18, MUTED, a=a * g)
            text(ctx, 'the floor applies (N5)', cx, cy + 590, 18, MUTED, a=a * g)
        else:
            rec = cal['records']['travel']
            errs = [1000 * float(dr['error']) for dr in rec['drives']]
            conf = 1000 * rec['confirmation_drive']['error']
            P = mini_axes(ctx, cx + 20, cy + 40, 350, 300, (0, 10), (-25, 10), a)
            line(ctx, [P(0, 0), P(10, 0)], LINE, 1, a, dash=[4, 5])
            for j, e in enumerate(errs):
                x0, y0 = P(j + 0.6, 0)
                _, y1 = P(0, e * g)
                rrect(ctx, x0, min(y0, y1), 26, abs(y1 - y0) + 0.01, 4)
                src(ctx, MUTED, a * 0.8)
                ctx.fill()
            x0, y0 = P(8.9, 0)
            _, y1 = P(0, conf * g)
            rrect(ctx, x0, min(y0, y1), 26, abs(y1 - y0) + 0.01, 4)
            src(ctx, TAG[2], a)
            ctx.fill()
            text(ctx, 'tape − odometry (mm)', cx + 10, cy + 30, 14, FAINT, a=a)
            text(ctx, '8 drives (Phase 4)  ·  today', cx + 195, cy + 380, 14, FAINT, anchor='c', a=a)
            text(ctx, f'σ_s = {1000 * cal["noise"]["sigma_s"]:.2f} mm', cx, cy + 450, 40, TEXT, True, a=a * g)
            text(ctx, f'check drive today: {conf:+.1f} mm', cx, cy + 500, 22, MUTED, a=a * g)
            text(ctx, 'same floor as Phase 4,', cx, cy + 560, 18, MUTED, a=a * g)
            text(ctx, 'inside 2σ: kept', cx, cy + 590, 18, MUTED, a=a * g)


# ---- the run
def phase_name(f, t):
    pt = f.phase_t
    if t < pt.get('range', 0):
        return 'Waiting', MUTED
    if t < pt.get('start_burst', 1e9):
        return 'ToF range, once', WARN
    if t < pt.get('drive', 1e9):
        return 'Start burst: all three tags', TAG[1]
    if t < f.stop_t:
        return 'Straight drive on odometry', GOOD
    if t < f.half_t:
        return 'Stop and settle', MUTED
    if t < f.td.t_end - 0.4:
        return 'Halfway burst', TAG[3]
    return 'Done', GOOD


def draw_phone(ctx, f, t, x, y, w, h):
    ph = f.phone
    tr = ph['track']
    fps = tr['fps']
    n = len(tr['frames'])
    pt = t - ph['start']
    i = int(clamp(round(pt * fps), 0, n - 1))
    pw, phh = tr['size']
    surf = surface_from(ph['dir'] / f'{i:04d}.jpg')
    blit(ctx, surf, x, y, w, h)
    k = w / pw
    o = tr['frames'][i]
    ctx.save()
    rrect(ctx, x, y, w, h, 14)
    ctx.clip()

    def P(q):
        return (x + q[0] * k, y + q[1] * k)

    # --- the tape ruler: 1-D projective map along the tape through start (0), mark, board end
    tp = o.get('tape')
    anchors = [(o.get('start'), 0.0), (o.get('mark'), ph['mark_at'])]
    if tp is not None and all(q is not None for q, _ in anchors):
        p0, dvec = np.array(tp['p']), np.array(tp['d'])
        board_img = p0 + tp['tmin'] * dvec
        lam = [float((np.array(q) - p0) @ dvec) for q, _ in anchors] + [tp['tmin']]
        wv = [v for _, v in anchors] + [ph['board_at']]
        # w = (a l + b) / (c l + 1)
        A = np.array([[l_, 1, -w_ * l_] for l_, w_ in zip(lam, wv)])
        try:
            sol = np.linalg.solve(A, np.array(wv))
        except np.linalg.LinAlgError:
            sol = None
        if sol is not None:
            aa, bb, cc = sol

            def img_of(wm):                      # inverse: l = (w - b) / (a - c w)
                den = aa - cc * wm
                lm = (wm - bb) / den
                return p0 + lm * dvec
            normal = np.array([-dvec[1], dvec[0]])
            band = []
            for wm in np.linspace(0, ph['board_at'], 60):
                band.append(img_of(wm))
            # glow band
            line(ctx, [P(q) for q in band], TAPE, 14, 0.12)
            line(ctx, [P(q) for q in band], TAPE, 2.0, 0.85)
            for j in range(0, int(ph['board_at'] * 10) + 1):
                wm = j * 0.1
                q = img_of(wm)
                big = j % 5 == 0
                ln = (11 if big else 6)
                a_ = P(q + normal * 0)
                b_ = P(q + normal * ln / k)
                line(ctx, [a_, b_], TAPE, 2 if big else 1.2, 0.95)
                if big and 0 < j:
                    text(ctx, f'{wm:.1f}', b_[0] + 6, b_[1] + 5, 14, TAPE, True, a=0.95)
            text(ctx, '0', *(np.array(P(img_of(0))) + np.array([14, 5])), 14, TAPE, True, a=0.95)
            # target D/2 and the odometry marker (front bumper = start mark + s)
            half = f.D_r / 2
            qh = img_of(half)
            xh, yh = P(qh)
            line(ctx, [P(qh - normal * 26 / k), P(qh + normal * 26 / k)], TAG[3], 3, 1)
            chip(ctx, xh - 30, yh - 16, 'D_r / 2', TAG[3], 1, 14, anchor='r', solid=True)
            s = f.s_at(t)
            if t >= f.move_t - 0.5:
                qs = img_of(max(s, 0.0))
                xs_, ys_ = P(qs)
                glow_dot(ctx, xs_, ys_, 6, GOOD, 1)
                chip(ctx, xs_ + 22, ys_ - 16, f'odometry  s = {s:.3f} m', GOOD, 1, 14, solid=True)
            xb, yb = P(board_img)
            chip(ctx, xb + 16, yb - 2, f'board  {ph["board_at"]:.2f} m', TAPE, 0.95, 13, solid=True)
    # --- tags and the line through them
    cs = []
    for kk in ('2', '1', '3'):
        if kk in o['tags']:
            tg = o['tags'][kk]
            cs.append(P(tg['c']))
            pts = [P(c) for c in tg['corners']]
            line(ctx, pts + [pts[0]], TAG[int(kk)], 2.6, 1)
    if len(cs) >= 2:
        cs.sort()
        line(ctx, [cs[0], cs[-1]], TEXT, 1.4, 0.75, dash=[6, 6])
    for kk in ('1', '2', '3'):
        if kk in o['tags']:
            cx_, cy_ = P(o['tags'][kk]['c'])
            tw = abs(o['tags'][kk]['corners'][1][0] - o['tags'][kk]['corners'][0][0]) * k
            text(ctx, kk, cx_, cy_ - tw / 2 - 10, 16, TAG[int(kk)], True, 'c')
    ctx.restore()
    # caption
    text(ctx, 'PHONE  ·  hand-held', x + 18, y + 32, 14, TEXT, True, a=0.9, track=1.5)
    if pt < 0 or pt > n / fps:
        rrect(ctx, x, y, w, h, 14)
        src(ctx, BG, 0.35)
        ctx.fill()


def chart(ctx, x, y, w, h, xr, yr, a=1.0, xlab=None, ylab=None, yticks=()):
    def P(u, v):
        return (x + (u - xr[0]) / (xr[1] - xr[0]) * w, y + h - (v - yr[0]) / (yr[1] - yr[0]) * h)
    for v in yticks:
        line(ctx, [P(xr[0], v), P(xr[1], v)], GRID, 1, a)
        text(ctx, f'{v:g}', x - 8, P(0, v)[1] + 5, 13, FAINT, anchor='r', a=a)
    line(ctx, [P(xr[0], yr[0]), P(xr[1], yr[0])], LINE, 1, a)
    if xlab:
        text(ctx, xlab, x + w, y + h + 22, 13, FAINT, anchor='r', a=a)
    if ylab:
        text(ctx, ylab, x, y - 10, 13, FAINT, a=a)
    return P


def sc_run(ctx, f, t_scene, d, lead=0.8):
    td = f.td
    t = t_scene - lead                              # log time
    fa = eout(t_scene / 0.7)
    name, pc = phase_name(f, t)
    # header
    text(ctx, f'Trial {f.trial:02d}', 60, 62, 34, TEXT, True, a=fa)
    text(ctx, 'in real time', 222, 62, 22, MUTED, a=fa)
    chip(ctx, W - 60, 34, name, pc, fa, 18, anchor='r')
    text(ctx, f't = {max(t, 0):5.1f} s', W - 60 - 330, 62, 20, MUTED, anchor='r', a=fa, mono=True)
    # phase timeline
    tx0, tx1, ty = 60, W - 60, 90
    line(ctx, [(tx0, ty), (tx1, ty)], GRID, 4, fa)
    tt = clamp(t / td.t_end)
    line(ctx, [(tx0, ty), (tx0 + (tx1 - tx0) * tt, ty)], pc, 4, fa)
    for key in ('range', 'drive', 'stop', 'half_burst'):
        if key in f.phase_t:
            xx = tx0 + (tx1 - tx0) * f.phase_t[key] / td.t_end
            line(ctx, [(xx, ty - 7), (xx, ty + 7)], MUTED, 1.5, fa)
    # phone
    px, py, pw, phh = 60, 112, 540, 960
    if f.phone:
        panel(ctx, px - 2, py - 2, pw + 4, phh + 4, fa)
        draw_phone(ctx, f, t, px, py, pw, phh)
    # robot camera
    cx, cy, cw, ch = 630, 112, 640, 360
    panel(ctx, cx - 2, cy - 2, cw + 4, ch + 4, fa)
    path = td.image_at(t)
    if path is not None:
        blit(ctx, surface_from(path), cx, cy, cw, ch, fa)
    text(ctx, 'ROBOT CAMERA  ·  720p, tags found live', cx + 18, cy + ch - 16, 14, TEXT, True, a=0.9 * fa, track=1.2)
    # numbers
    nx, ny, nw, nh = 1300, 112, 560, 360
    panel(ctx, nx, ny, nw, nh, fa, 'live numbers')
    tof = td.tof_upto(t)
    s = max(f.s_at(t), 0.0)
    row = f.row_at(t)
    items = []
    if tof:
        items.append(('ToF range r', f'{np.mean(tof):.4f} m', f'{len(tof)} readings', WARN))
    else:
        items.append(('ToF range r', '—', 'waiting', FAINT))
    items.append(('D_r = r − bias + Δx', f'{f.D_r:.4f} m' if t >= f.phase_t.get('start_burst', 1e9) else '—',
                  'once, at the start', WARN))
    items.append(('odometry s', f'{s:.4f} m', f'target D_r/2 = {f.D_r / 2:.4f}', GOOD))
    if row:
        zs = []
        for kk in (2, 3):
            b1, bk = row.get('b1'), row.get(f'b{kk}')
            zs.append(f'{math.degrees(bk - b1):+.2f}°' if (b1 is not None and bk is not None and
                                                         math.isfinite(b1) and math.isfinite(bk)) else '—')
        items.append(('relative bearings z₂, z₃', f'{zs[0]}  {zs[1]}', 'β_i − β_1, heading cancels', TAG[2]))
    for j, (lab, val, sub, c) in enumerate(items):
        yy = ny + 78 + j * 70
        text(ctx, lab, nx + 24, yy, 16, MUTED, a=fa)
        text(ctx, val, nx + nw - 24, yy + 4, 28, c, True, 'r', fa, mono=True)
        text(ctx, sub, nx + 24, yy + 24, 13, FAINT, a=fa)
    # live map
    mx, my, mw, mh = 630, 492, 1230, 400
    panel(ctx, mx, my, mw, mh, fa, 'top view, metres', 'built from the logs as they arrive')
    m = Map(mx + 20, my + 46, mw - 40, mh - 60, xr=(-0.42, 2.28), yr=(-0.60, 0.62))
    m.grid(ctx, fa)
    m.ruler(ctx, fa * 0.9)
    D_show = f.D_r
    # board appears with the range
    if tof:
        pr = eout((t - f.phase_t.get('range', 0)) / 1.2)
        line(ctx, [m.p(D_show, -0.48), m.p(D_show, -0.48 + 1.0 * pr)], hexc('#6b7788'), 7, 0.8 * fa,
             cap=cairo.LINE_CAP_BUTT)
    # ToF beam during ranging
    if f.phase_t.get('range', 1e9) <= t < f.phase_t.get('start_burst', 1e9) + 0.6:
        pulse = 0.5 + 0.5 * math.sin(t * 9)
        x0, y0 = m.p(s + 0.095, 0)
        x1, _ = m.p(D_show, 0)
        ctx.move_to(x0, y0)
        ctx.line_to(x1, y0 - 0.30 * m.k * 0.6)
        ctx.line_to(x1, y0 + 0.30 * m.k * 0.6)
        ctx.close_path()
        src(ctx, WARN, 0.10 + 0.08 * pulse)
        ctx.fill()
        line(ctx, [(x0, y0), (x1, y0)], WARN, 2, 0.8)
    # rays while a burst is running; faint rays kept afterwards
    for where, t0, t1, sx in (('start', f.phase_t.get('start_burst', 1e9), f.phase_t.get('drive', 1e9), 0.0),
                              ('half', f.half_t, td.t_end, f.s_o)):
        if t >= t0:
            live = t < t1
            for kk in (1, 2, 3):
                b = row.get(f'b{kk}') if (live and row) else None
                if live and b is not None and math.isfinite(b):
                    ang = b - (row.get('b1') or 0) * 0                 # bearing from the robot axis
                    L = (D_show - sx) / max(math.cos(ang), 0.2)
                    x1, y1 = sx + L * math.cos(ang), L * math.sin(ang)
                    line(ctx, [m.p(sx, 0), m.p(x1, y1)], TAG[kk], 2.2, 0.9 * fa)
                elif not live:
                    ys = {1: 0.0, 2: f.est[2], 3: f.est[3]}
                    line(ctx, [m.p(sx, 0), m.p(f.est[0], ys[kk])], TAG[kk], 1.2, 0.35 * fa)
    # D/2 target and robot
    hx, hy = m.p(f.D_r / 2, -0.48)
    line(ctx, [m.p(f.D_r / 2, -0.52), m.p(f.D_r / 2, 0.30)], TAG[3], 1.4, 0.7 * fa, dash=[5, 5])
    text(ctx, 'D_r / 2', *m.p(f.D_r / 2 + 0.02, 0.33), 14, TAG[3], True, a=fa)
    if t > f.move_t:
        m.robot(ctx, 0, 0.6 * fa, ghost=True)
    m.robot(ctx, s, fa)
    if t >= f.stop_t:
        a2 = eout((t - f.stop_t) / 0.8)
        xs_, ys_ = m.p(s + 0.14, 0.24)
        chip(ctx, xs_, ys_ - 18, f'stopped:  s = {f.s_o:.3f} m  =  {f.s_o / f.D_r:.3f} · D_r', GOOD, a2 * fa, 15)
    # tags: known only through their bearings during the trial -> drawn when the trial is done
    if t >= td.t_end - 0.5:
        a3 = eout((t - td.t_end + 0.5) / 0.8)
        ys = {1: 0.0, 2: f.est[2], 3: f.est[3]}
        for kk in (1, 2, 3):
            tag_marker(ctx, *m.p(f.est[0], ys[kk]), kk, a3 * fa)
    # charts
    gx, gy, gw, gh = 630, 912, 600, 160
    panel(ctx, gx, gy, gw, gh, fa, 'odometry s(t)')
    P = chart(ctx, gx + 56, gy + 52, gw - 80, gh - 82, (0, td.t_end), (0, 1.05), fa, 'log time (s)', None,
              (0, 0.5, 1.0))
    line(ctx, [P(0, f.D_r / 2), P(td.t_end, f.D_r / 2)], TAG[3], 1.2, 0.7 * fa, dash=[5, 5])
    ts = np.linspace(0, max(min(t, td.t_end), 0.01), 120)
    line(ctx, [P(u, f.s_at(u)) for u in ts], GOOD, 2.5, fa)
    if t > 0:
        glow_dot(ctx, *P(min(t, td.t_end), f.s_at(t)), 4.5, GOOD, fa)
    gx2 = 1260
    panel(ctx, gx2, gy, gw, gh, fa, 'relative bearings z₂, z₃  (deg)')
    P2 = chart(ctx, gx2 + 56, gy + 52, gw - 80, gh - 82, (0, td.t_end), (-25, 30), fa, 'log time (s)', None,
               (-20, 0, 20))
    for kk in (2, 3):
        pts = []
        for r in td.frames:
            if r['t'] > t:
                break
            b1, bk = r.get('b1'), r.get(f'b{kk}')
            if b1 is not None and bk is not None and math.isfinite(b1) and math.isfinite(bk):
                pts.append(P2(r['t'], math.degrees(bk - b1)))
        for q in pts[::2]:
            dot(ctx, q[0], q[1], 1.8, TAG[kk], 0.9 * fa)


# ---- the filter
def sc_filter(ctx, f, t, d):
    fa = eout(t / 0.7)
    text(ctx, 'The filter, one relative bearing at a time', 60, 70, 40, TEXT, True, a=fa)
    text(ctx, 'K11–K24: scalar updates only, no matrix inverse.  Gate: d² > 3.84 rejects the reading.', 60, 108,
         20, MUTED, a=fa)
    steps = f.steps
    n = len(steps) - 1
    pr = ease(prog(t, 1.0, d - 3.0))
    k = int(round(pr * n))
    cur = steps[k]
    x, P = cur['x'], cur['P']
    # one zoom per tag (equal scale), the tape value dashed (taped after the lock)
    tape_y = {1: 0.0, 2: f.tape['d12'], 3: -f.tape['d13']}
    est_y = {1: 0.0, 2: x[2], 3: x[3]}
    for j, kk in enumerate((2, 1, 3)):
        px, py, pw, ph_ = 60, 140 + j * 305, 1060, 285
        panel(ctx, px, py, pw, ph_, fa, f'Tag {kk}' + ('   (D, 0) by the frame' if kk == 1 else f'   (D, y{kk})'),
              f'reading {k} / {n}' if j == 0 else None)
        yc = tape_y[kk]
        m = Map(px + 60, py + 50, pw - 90, ph_ - 80, xr=(1.83, 1.97), yr=(yc - 0.028, yc + 0.028))
        for gx in np.arange(1.84, 1.97, 0.02):
            line(ctx, [m.p(gx, yc - 0.028), m.p(gx, yc + 0.028)], GRID, 1, fa)
            text(ctx, f'{gx:.2f}', *m.p(gx, yc - 0.0335), 12, FAINT, anchor='c', a=fa)
        for gy in (-0.02, -0.01, 0, 0.01, 0.02):
            line(ctx, [m.p(1.83, yc + gy), m.p(1.97, yc + gy)], GRID, 1, fa)
            text(ctx, f'{1000 * gy:+.0f} mm' if gy else f'{yc:+.3f} m', m.p(1.83, 0)[0] - 8,
                 m.p(0, yc + gy)[1] + 4, 12, FAINT, anchor='r', a=fa)
        if kk != 1:
            line(ctx, [m.p(1.83, yc), m.p(1.97, yc)], TEXT, 1.4, 0.6 * fa, dash=[5, 6])
            text(ctx, f'tape  {abs(yc):.3f} m', m.p(1.97, yc)[0] - 6, m.p(0, yc)[1] - 8, 13, MUTED, anchor='r', a=fa)
            c = np.array([x[0], x[kk]])
            Pb = P[np.ix_([0, kk], [0, kk])]
            m.ellipse(ctx, c, Pb, TAG[kk], fa)
            tag_marker(ctx, *m.p(*c), kk, fa, 14, False)
            err = 1000 * (abs(x[kk]) - abs(yc))
            chip(ctx, px + pw - 24, py + ph_ - 48, f'{abs(x[kk]):.4f} m   ({err:+.1f} mm vs tape)', TAG[kk], fa, 14,
                 anchor='r')
        else:
            sD = math.sqrt(P[0, 0])
            line(ctx, [m.p(x[0] - 2.448 * sD, 0), m.p(x[0] + 2.448 * sD, 0)], TAG[1], 7, 0.5 * fa)
            tag_marker(ctx, *m.p(x[0], 0), 1, fa, 14, False)
            chip(ctx, px + pw - 24, py + ph_ - 48, f'D = {x[0]:.4f} m  ± {1000 * sD:.1f} mm (1σ)', TAG[1], fa, 14,
                 anchor='r')
    # right: state, gate strip
    rx = 1150
    panel(ctx, rx, 140, 710, 380, fa, 'state x  and  1-sigma')
    names = [('D', 0), ('s', 1), ('y₂', 2), ('y₃', 3)]
    for j, (nm, ii) in enumerate(names):
        yy = 210 + j * 72
        text(ctx, nm, rx + 30, yy, 26, TEXT, True, a=fa)
        text(ctx, f'{x[ii]:+.4f} m', rx + 360, yy, 30, TEXT, True, 'r', fa, mono=True)
        text(ctx, f'± {1000 * math.sqrt(P[ii, ii]):5.1f} mm', rx + 680, yy, 24, MUTED, False, 'r', fa, mono=True)
    panel(ctx, rx, 540, 710, 500, fa, 'gate  d² per reading', 'K28')
    Pg = chart(ctx, rx + 60, 600, 610, 330, (0, n), (0, 12), fa, 'reading', None, (0, 3.84, 8, 12))
    line(ctx, [Pg(0, 3.84), Pg(n, 3.84)], BAD, 1.2, 0.8 * fa, dash=[5, 5])
    acc = rej = 0
    for j in range(1, k + 1):
        st = steps[j]['st']
        v = min(st.d2, 11.8)
        c = TAG[st.reading.tag] if st.accepted else BAD
        dot(ctx, *Pg(j, v), 3 if st.accepted else 3.5, c, fa)
        acc += st.accepted
        rej += not st.accepted
    text(ctx, f'accepted {acc}', rx + 60, 985, 22, GOOD, True, a=fa)
    text(ctx, f'rejected {rej}', rx + 300, 985, 22, BAD, True, a=fa)
    text(ctx, 'start burst  →  halfway burst', rx + 670, 985, 16, MUTED, anchor='r', a=fa)
    if k > 0 and steps[k]['st'] is not None:
        w = steps[k]['st'].reading.where
        text(ctx, f'now: {w} burst, Tag {steps[k]["st"].reading.tag}', rx + 670, 1022, 16, MUTED, anchor='r', a=fa)


# ---- five trials
def sc_trials(ctx, f, t, d):
    fa = eout(t / 0.7)
    text(ctx, 'Five trials, scored against the tape', 60, 70, 40, TEXT, True, a=fa)
    text(ctx, 'Estimates locked with a SHA-256 hash first; the tag-to-tag distances were taped afterwards.', 60, 108,
         20, MUTED, a=fa)
    rows = f.rows
    pairs = [('d12', 'Tags 1–2', TAG[2]), ('d13', 'Tags 1–3', TAG[3]), ('d23', 'Tags 2–3', PAIR23)]
    # left: per-pair error bars per trial
    panel(ctx, 60, 140, 1060, 560, fa, 'signed error per trial  (estimate − tape, mm)')
    P = chart(ctx, 130, 210, 960, 430, (0, 3), (-20, 12), fa, None, None, (-20, -10, 0, 10))
    line(ctx, [P(0, 0), P(3, 0)], MUTED, 1.2, fa)
    for pi_, (key, lab, c) in enumerate(pairs):
        text(ctx, lab, P(pi_ + 0.5, 0)[0], 675, 20, c, True, 'c', fa)
        for j, r in enumerate(rows):
            e = 1000 * (float(r[key]) - f.tape[key])
            g = eout((t - 0.6 - 0.12 * (pi_ * 5 + j)) / 0.7)
            x0 = P(pi_ + 0.12 + j * 0.155, 0)[0]
            y0 = P(0, 0)[1]
            y1 = P(0, e * g)[1]
            rrect(ctx, x0, min(y0, y1), 34, max(abs(y1 - y0), 1), 5)
            src(ctx, c, 0.9 * fa)
            ctx.fill()
            if g > 0.9:
                text(ctx, f'{e:+.1f}', x0 + 17, (y1 - 8) if e >= 0 else (y1 + 20), 13, TEXT, True, 'c', fa)
                text(ctx, f'{j + 1}', x0 + 17, y0 + (18 if e >= 0 else -8), 12, FAINT, anchor='c', a=fa)
    # right: table
    panel(ctx, 1150, 140, 710, 560, fa, 'summary  (mm)')
    hdr = ['', 'tape', 'MAE', 'range', 'mean', 'σ']
    xs = [1180, 1370, 1470, 1580, 1720, 1830]
    for j, hname in enumerate(hdr):
        text(ctx, hname, xs[j], 220, 16, MUTED, True, 'l' if j == 0 else 'r', fa)
    for i, (key, lab, c) in enumerate(pairs):
        g = eout((t - 1.5 - 0.4 * i) / 0.6)
        es = [1000 * (float(r[key]) - f.tape[key]) for r in rows]
        sg = np.mean([1000 * float(r['s' + key[1:]]) for r in rows])
        vals = [f'{1000 * f.tape[key]:.0f}', f'{np.mean(np.abs(es)):.1f}', f'{max(es) - min(es):.1f}',
                f'{np.mean(es):+.1f}', f'{sg:.1f}']
        yy = 290 + i * 110
        text(ctx, lab, xs[0], yy, 24, c, True, a=g * fa)
        for j, v in enumerate(vals):
            text(ctx, v, xs[j + 1], yy, 26, TEXT, True, 'r', g * fa, mono=True)
        text(ctx, 'all five errors one sign: systematic, not noise', xs[0], yy + 34, 14, FAINT, a=g * fa)
    # bottom: K27 and K28
    panel(ctx, 60, 720, 1060, 320, fa, 'K27  how far the bearings moved range and odometry', 'mm')
    P3 = chart(ctx, 130, 790, 960, 190, (0, 5), (-20, 20), fa, None, None, (-20, 0, 20))
    for j, r in enumerate(rows):
        g = eout((t - 3.0 - 0.15 * j) / 0.6)
        for q, (kk, c) in enumerate((('dD', WARN), ('ds', GOOD))):
            v = 1000 * float(r[kk]) * g
            x0 = P3(j + 0.25 + q * 0.28, 0)[0]
            y0, y1 = P3(0, 0)[1], P3(0, v)[1]
            rrect(ctx, x0, min(y0, y1), 30, max(abs(y1 - y0), 1.5), 4)
            src(ctx, c, 0.9 * fa)
            ctx.fill()
        text(ctx, f'trial {j + 1}', P3(j + 0.5, 0)[0], 1010, 14, FAINT, anchor='c', a=fa)
    chip(ctx, 1090, 760, 'ΔD = D − D_r', WARN, fa, 13, anchor='r')
    chip(ctx, 940, 760, 'Δs = s − s_o', GOOD, fa, 13, anchor='r')
    panel(ctx, 1150, 720, 710, 320, fa, 'K28  gate', 'mean d²  ·  rejected')
    for j, r in enumerate(rows):
        g = eout((t - 3.4 - 0.15 * j) / 0.6)
        yy = 800 + j * 46
        rej, accn = int(r['rejected']), int(r['accepted'])
        text(ctx, f'trial {j + 1}', 1180, yy, 18, MUTED, a=fa * g)
        tot = rej + accn
        bw = 380
        rrect(ctx, 1290, yy - 16, bw * accn / tot * g, 20, 4)
        src(ctx, GOOD, 0.85 * fa)
        ctx.fill()
        rrect(ctx, 1290 + bw * accn / tot * g, yy - 16, bw * rej / tot * g, 20, 4)
        src(ctx, BAD, 0.85 * fa)
        ctx.fill()
        text(ctx, f'{float(r["mean_d2"]):.2f}  ·  {rej}', 1840, yy, 18, TEXT, True, 'r', fa * g, mono=True)


def sc_findings(ctx, f, t, d):
    fa = eout(t / 0.7)
    text(ctx, 'What we ran into, and what it taught', 60, 70, 40, TEXT, True, a=fa)
    cards = [
        ('Tag 2 found in 8 of 40 frames', 'The print was wrapped round its carton: no white quiet zone. Flat on a '
         'wider white face: 121 / 121.', WARN),
        ('ToF read 0.83 m to a 1.8 m board', 'Its 19.5° cone hit the floor and a reflective tape on it. Tilted '
         '12° up, floor tape removed.', WARN),
        ('A plastic bag in the beam', 'One calibration distance came out +160 mm instead of +66 mm. Bag removed, '
         'point retaken.', WARN),
        ('α moved 633.6 → 615.9 px', 'Phase 4 fitted α with the lens 0.167 m behind the bumper; taped today: '
         '0.120 m. Re-measured, −2.8 %.', TAG[1]),
        ('Every halfway reading rejected', 'K28: the halfway bearings put the board 3–6 cm farther than ToF + '
         'odometry. The gate kept them out: D, s rest on the sensors.', BAD),
        ('Tags 1–3 short by 13 mm, every trial', 'One sign in all five: a systematic error (projection-centre '
         'depth, distortion on the right), not noise.', BAD),
    ]
    for i, (h1, h2, c) in enumerate(cards):
        a = eout((t - 0.4 - 0.45 * i) / 0.7)
        col_, row_ = i % 3, i // 3
        x, y = 60 + col_ * 610, 150 + row_ * 440 + 30 * (1 - a)
        panel(ctx, x, y, 580, 400, a)
        rrect(ctx, x, y, 6, 400, 3)
        src(ctx, c, a)
        ctx.fill()
        text(ctx, f'0{i + 1}', x + 36, y + 70, 22, c, True, a=a)
        # wrap
        words = h1.split()
        lines, cur = [], ''
        for wd in words:
            if len(cur) + len(wd) > 27:
                lines.append(cur)
                cur = wd
            else:
                cur = (cur + ' ' + wd).strip()
        lines.append(cur)
        for j, ln in enumerate(lines):
            text(ctx, ln, x + 36, y + 130 + j * 42, 34, TEXT, True, a=a)
        words = h2.split()
        lines, cur = [], ''
        for wd in words:
            if len(cur) + len(wd) > 44:
                lines.append(cur)
                cur = wd
            else:
                cur = (cur + ' ' + wd).strip()
        lines.append(cur)
        for j, ln in enumerate(lines):
            text(ctx, ln, x + 36, y + 250 + j * 30, 19, MUTED, a=a)


def sc_end(ctx, f, t, d):
    a = eout(t / 1.0)
    rows = f.rows
    maes = {k: np.mean([abs(1000 * (float(r[k]) - f.tape[k])) for r in rows]) for k in ('d12', 'd13', 'd23')}
    text(ctx, 'Three tags mapped from one range', W / 2, 400, 60, TEXT, True, 'c', a)
    text(ctx, f'MAE  {maes["d12"]:.1f} · {maes["d13"]:.1f} · {maes["d23"]:.1f} mm   over 5 trials', W / 2, 470, 30,
         MUTED, False, 'c', a)
    for i, (k, c) in enumerate(((2, TAG[2]), (1, TAG[1]), (3, TAG[3]))):
        tag_marker(ctx, W / 2 - 120 + i * 120, 580, k, eout((t - 0.4 - 0.15 * i) / 0.6), 28, False)
    text(ctx, 'github.com/Ziad-Behairy/SCE672-Phase5-Tag-Map', W / 2, 720, 24, TEXT, False, 'c', eout((t - 0.8) / 1))
    text(ctx, 'Ziad Aboelkhir  ·  KFUPM  ·  SCE-672', W / 2, 770, 20, MUTED, False, 'c', eout((t - 0.8) / 1))


# ------------------------------------------------------------------ timeline
def build_timeline(f):
    run_d = f.td.t_end + 0.8 + 2.0
    seq = [(sc_title, 5.5), (sc_setup, 9.5), (sc_calib, 9.0), (sc_run, run_d), (sc_filter, 12.0),
           (sc_trials, 13.0), (sc_findings, 12.0), (sc_end, 5.0)]
    out, t0 = [], 0.0
    for fn, d in seq:
        out.append((fn, t0, d))
        t0 += d - 0.6                         # 0.6 s cross-fade
    return out, t0 + 0.6


FILM = None
TL = None


def init(args):
    global FILM, TL
    FILM = Film(args)
    TL = build_timeline(FILM)


def render(ft):
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)
    ctx.set_antialias(cairo.ANTIALIAS_BEST)
    src(ctx, BG)
    ctx.paint()
    for fn, t0, d in TL[0]:
        if t0 <= ft < t0 + d:
            lt = ft - t0
            a_in = 1.0 if t0 == 0 else eout((lt - 0.3) / 0.35)            # the old scene leaves first,
            a_out = 1 - ease((lt - (d - 0.6)) / 0.3) if lt > d - 0.6 else 1.0  # then the new one comes in
            a = min(a_in, a_out)
            if a <= 0:
                continue
            ctx.push_group()
            fn(ctx, FILM, lt, d)
            ctx.pop_group_to_source()
            ctx.paint_with_alpha(clamp(a))
    surf.flush()
    arr = np.ndarray((H, W, 4), np.uint8, surf.get_data())
    return arr[:, :, :3].tobytes()           # BGRA -> BGR bytes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--trial', type=int, default=5)
    ap.add_argument('--phone')
    ap.add_argument('--phone-start', type=float, default=8.45)
    ap.add_argument('--mark-at', type=float, default=0.95, help='m from the start mark to the tape mark')
    ap.add_argument('--board-at', type=float, default=1.825, help='m from the start mark to the board')
    ap.add_argument('--stills', type=float, nargs='*')
    ap.add_argument('--jobs', type=int, default=14)
    ap.add_argument('--out', default=str(RESULTS / 'video' / 'phase5_film.mp4'))
    a = ap.parse_args()
    init(a)
    total = TL[1]
    if a.stills is not None:
        out = RESULTS / 'video' / 'stills'
        out.mkdir(parents=True, exist_ok=True)
        for s in a.stills:
            buf = np.frombuffer(render(s), np.uint8).reshape(H, W, 3)
            cv2.imwrite(str(out / f'still_{s:06.2f}.png'), buf)
        print(f'{len(a.stills)} stills in {out}  (film {total:.1f} s)')
        return
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    n = int(total * FPS)
    ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}',
                           '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '17',
                           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', a.out], stdin=subprocess.PIPE)
    with Pool(a.jobs, initializer=init, initargs=(a,)) as pool:
        for i, buf in enumerate(pool.imap(render, [i / FPS for i in range(n)], chunksize=4)):
            ff.stdin.write(buf)
            if i % 300 == 0:
                print(f'  {i}/{n}', flush=True)
    ff.stdin.close()
    ff.wait()
    print(f'{a.out}  ({total:.1f} s, {n} frames)')


if __name__ == '__main__':
    main()
