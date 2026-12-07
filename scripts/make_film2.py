#!/usr/bin/env python3
"""The Phase 5 film, v2 (docs/FILM_STORYBOARD.md): the real EP model in 3D, the real footage, clean titles.

    python3 scripts/make_film2.py --render-3d          # stage A (3D shots, Phase 3 video venv), then the film
    python3 scripts/make_film2.py                      # the film from the cached 3D shots
    python3 scripts/make_film2.py --stills 3 20 40     # PNG stills at those film times
Stage A: video_tools/film3d.py renders each 3D shot (RGB, robot mask, projection matrix) into results/video/cache3d.
Stage B (here, cairo): titles, callouts and every drawing on the 3D floor, composed with the phone and robot footage.
Output: results/video/phase5_film.mp4 (1920x1080, 30 fps, H.264).
"""
import argparse
import json
import math
import os
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import cairo
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_film as B  # noqa: E402   drawing helpers, the trial data, the phone overlay
from make_film import (BG, TEXT, MUTED, FAINT, TAG, GOOD, WARN, BAD, PAIR23, LINE, PANEL,  # noqa: E402
                       clamp, ease, eout, prog, src, text, rrect, line, dot, glow_dot, chip, surface_from, blit)
from p5common import RESULTS, ROOT  # noqa: E402

W, H, FPS = 1920, 1080, 30
CACHE = RESULTS / 'video' / 'cache3d'
VENV = Path('~/phase3_video_venv/bin/python').expanduser()
ACCENT = TAG[1]
TAG_Z = 0.13
CAM_Z = 0.279          # camera height of the model (URDF), used for the rays


# ------------------------------------------------------------------ shots (3D camera paths)
def lerp(a, b, t):
    return [x + (y - x) * t for x, y in zip(a, b)]


def build_shots(f):
    D = f.est[0]
    sh = {}
    n = 180                                      # hero: slow orbit
    sh['hero'] = []
    for i in range(n):
        t = ease(i / (n - 1))
        th = math.radians(-158 + 42 * t)
        r = 1.55 - 0.20 * t
        sh['hero'].append(dict(s=0.0, eye=[0.30 + r * math.cos(th), r * math.sin(th), 0.55 + 0.08 * t],
                               target=[0.45, 0.0, 0.14]))
    n = 240                                      # the task: high oblique, slow push
    sh['task'] = [dict(s=0.0, eye=lerp([-1.00, -1.60, 1.45], [-0.72, -1.32, 1.22], ease(i / (n - 1))),
                       target=[0.95, 0.0, 0.05]) for i in range(n)]
    n = 210                                      # one range: over the shoulder
    sh['range'] = [dict(s=0.0, eye=lerp([-1.30, -0.88, 0.78], [-1.10, -0.72, 0.70], ease(i / (n - 1))),
                        target=[1.0, 0.0, 0.15]) for i in range(n)]
    t0, t1 = f.drive_win                          # half the distance: chase cam on the logged odometry
    n = int(round((t1 - t0) * FPS))
    sh['drive'] = []
    for i in range(n):
        lt = t0 + i / FPS
        s = max(f.s_at(lt), 0.0)
        sh['drive'].append(dict(s=s, eye=[s - 1.05, -0.82, 0.74], target=[s + 0.70, 0.05, 0.10]))
    n = 360                                      # the map builds: top oblique, slow drift
    so = f.s_o
    sh['map'] = [dict(s=so, eye=lerp([0.90, -0.95, 2.90], [1.05, -0.75, 3.00], ease(i / (n - 1))),
                      target=[1.30, 0.05, 0.0]) for i in range(n)]
    return dict(w=W, h=H, D=D, ys={1: 0.0, 2: f.tape['d12'], 3: -f.tape['d13']}, tag_z=TAG_Z,
                shots=sh), dict(drive=(1312, H))


def render_3d(f, only=None):
    spec, sizes = build_shots(f)
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, (w, h) in sizes.items():           # shots at another size go in their own spec
        sub = dict(spec, w=w, h=h, shots={name: spec['shots'].pop(name)})
        (CACHE / f'spec_{name}.json').write_text(json.dumps(sub))
    (CACHE / 'spec_main.json').write_text(json.dumps(spec))
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    for sp in ['spec_main.json'] + [f'spec_{n}.json' for n in sizes]:
        cmd = [str(VENV), str(ROOT / 'video_tools' / 'film3d.py'), '--shots', str(CACHE / sp), '--out', str(CACHE)]
        if only:
            cmd += ['--only', only]
        subprocess.run(cmd, check=True, env=env)


class Shot:
    def __init__(self, name):
        self.dir = CACHE / name
        pj = json.loads((self.dir / 'proj.json').read_text())
        self.w, self.h, self.M = pj['w'], pj['h'], [np.array(m) for m in pj['M']]
        self.n = len(self.M)

    def idx(self, lt):
        return int(clamp(round(lt * FPS), 0, self.n - 1))

    def project(self, i, pts):
        P = np.atleast_2d(np.asarray(pts, float))
        if P.shape[1] == 2:
            P = np.hstack([P, np.zeros((len(P), 1))])
        hm = np.hstack([P, np.ones((len(P), 1))]) @ self.M[i].T
        ndc = hm[:, :3] / hm[:, 3:4]
        return np.stack([(ndc[:, 0] + 1) / 2 * self.w, (1 - ndc[:, 1]) / 2 * self.h], 1)

    def draw(self, ctx, i, x=0, y=0, a=1.0):
        blit(ctx, surface_from(self.dir / f'{i:05d}.jpg', maxn=40), x, y, self.w, self.h, a, r=0)

    def mask(self, i):
        m = cv2.imread(str(self.dir / f'{i:05d}_m.png'), cv2.IMREAD_GRAYSCALE)
        inv = 255 - m
        stride = cairo.ImageSurface.format_stride_for_width(cairo.FORMAT_A8, self.w)
        buf = np.zeros((self.h, stride), np.uint8)
        buf[:, :self.w] = inv
        return cairo.ImageSurface.create_for_data(bytearray(buf.tobytes()), cairo.FORMAT_A8, self.w, self.h, stride)


SHOTS = {}


def shot(name):
    if name not in SHOTS:
        SHOTS[name] = Shot(name)
    return SHOTS[name]


class Floor:
    """Draw on the 3D floor (or anywhere in the world) of one shot frame; floor layers go under the robot."""

    def __init__(self, ctx, sh, i, ox=0, oy=0):
        self.ctx, self.sh, self.i, self.ox, self.oy = ctx, sh, i, ox, oy

    def P(self, pts):
        q = self.sh.project(self.i, pts)
        return [(u + self.ox, v + self.oy) for u, v in q]

    def p(self, x, y, z=0.0):
        return self.P([(x, y, z)])[0]

    def begin_floor(self):
        self.ctx.push_group()

    def end_floor(self, a=1.0):
        pat = self.ctx.pop_group()
        self.ctx.save()
        self.ctx.set_source(pat)
        self.ctx.mask_surface(self.sh.mask(self.i), self.ox, self.oy)
        self.ctx.restore()

    def polyline(self, pts, c, w=2.0, a=1.0, dash=None):
        line(self.ctx, self.P(pts), c, w, a, dash)

    def fill(self, pts, c, a=0.2):
        q = self.P(pts)
        self.ctx.move_to(*q[0])
        for u in q[1:]:
            self.ctx.line_to(*u)
        self.ctx.close_path()
        src(self.ctx, c, a)
        self.ctx.fill()

    def arrow_dim(self, p0, p1, label, c, a=1.0, off=(0, 0), size=20):
        q0, q1 = self.P([p0, p1])
        line(self.ctx, [q0, q1], c, 2.0, a)
        for qa, qb in ((q0, q1), (q1, q0)):
            ang = math.atan2(qb[1] - qa[1], qb[0] - qa[0])
            for d in (0.45, -0.45):
                line(self.ctx, [qa, (qa[0] + 13 * math.cos(ang + d), qa[1] + 13 * math.sin(ang + d))], c, 2.0, a)
        mx, my = (q0[0] + q1[0]) / 2 + off[0], (q0[1] + q1[1]) / 2 + off[1]
        chip(self.ctx, mx, my - 18, label, c, a, size, anchor='c', solid=True)


# ------------------------------------------------------------------ typographic system
def lower_third(ctx, t, num, title, sub, d=99, x=80, y=H - 150):
    a = eout((t - 0.15) / 0.6) * (1 - ease((t - (d - 0.7)) / 0.5))
    if a <= 0:
        return
    w = eout((t - 0.1) / 0.8)
    line(ctx, [(x, y - 62), (x + 70 * w, y - 62)], ACCENT, 3, a)
    text(ctx, num, x, y - 24, 22, ACCENT, True, a=a, track=2)
    text(ctx, title, x + 52, y - 24, 40, TEXT, True, a=a)
    if sub:
        text(ctx, sub, x, y + 16, 22, MUTED, a=eout((t - 0.5) / 0.6) * a)


def vignette(ctx, a=0.55):
    g = cairo.RadialGradient(W / 2, H / 2, H * 0.35, W / 2, H / 2, H * 0.95)
    g.add_color_stop_rgba(0, 0, 0, 0, 0)
    g.add_color_stop_rgba(1, 0, 0, 0, a)
    ctx.set_source(g)
    ctx.paint()


def scrim(ctx, y0, y1, a=0.75, up=False):
    g = cairo.LinearGradient(0, y0, 0, y1)
    c = BG
    g.add_color_stop_rgba(0, c[0], c[1], c[2], 0 if not up else a)
    g.add_color_stop_rgba(1, c[0], c[1], c[2], a if not up else 0)
    ctx.rectangle(0, y0, W, y1 - y0)
    ctx.set_source(g)
    ctx.fill()


def callout(ctx, anchor, at, lines_, c, a=1.0, size=20):
    ax, ay = anchor
    x, y = at
    dot(ctx, ax, ay, 4, c, a)
    line(ctx, [(ax, ay), (x, y)], c, 1.4, 0.8 * a)
    line(ctx, [(x, y), (x + (14 if x > ax else -14), y)], c, 1.4, 0.8 * a)
    xx = x + (22 if x > ax else -22)
    anc = 'l' if x > ax else 'r'
    for j, (s, big) in enumerate(lines_):
        text(ctx, s, xx, y + 7 + j * (size + 8), size if big else size - 4, TEXT if big else MUTED, big, anc, a)


def counter(ctx, x, y, label, value, unit, c, a=1.0, size=56, anchor='l'):
    text(ctx, label, x, y - size - 4, 18, MUTED, True, anchor, a, track=1.2)
    w = text(ctx, value, x, y, size, c, True, anchor, a, mono=True)
    if unit:
        text(ctx, unit, x + (w + 10 if anchor == 'l' else 10), y, 24, MUTED, False, 'l', a)


# ------------------------------------------------------------------ scenes
def sc_hero(ctx, f, t, d):
    sh = shot('hero')
    i = sh.idx(t)
    sh.draw(ctx, i)
    vignette(ctx, 0.6)
    scrim(ctx, H - 420, H, 0.85)
    a = eout((t - 0.6) / 1.0)
    text(ctx, 'SCE-672 ADVANCED ROBOTICS  ·  PROJECT PHASE 5', 80, H - 250, 20, ACCENT, True, a=a, track=2.5)
    text(ctx, 'Mapping three tags from one range', 80, H - 175, 72, TEXT, True,
         a=eout((t - 0.9) / 1.0))
    text(ctx, 'one ToF range  ·  a straight half-drive on odometry  ·  relative bearings  ·  a 4-state Kalman filter',
         80, H - 125, 24, MUTED, a=eout((t - 1.4) / 1.0))
    text(ctx, 'Ziad Aboelkhir  ·  KFUPM  ·  Prof. Aamer Iqbal Bhatti', 80, H - 70, 20, MUTED,
         a=eout((t - 1.8) / 1.0))


def sc_task(ctx, f, t, d):
    sh = shot('task')
    i = sh.idx(t)
    sh.draw(ctx, i)
    fl = Floor(ctx, sh, i)
    D = f.est[0]
    ys = {1: 0.0, 2: f.tape['d12'], 3: -f.tape['d13']}
    fl.begin_floor()
    pr = ease(prog(t, 0.6, 1.8))
    fl.polyline([(D, -0.75, 0.002), (D, -0.75 + 1.5 * pr, 0.002)], TEXT, 1.6, 0.6, dash=[8, 8])
    pp = ease(prog(t, 1.0, 2.4))
    fl.polyline([(0, 0, 0.002), (D * pp, 0, 0.002)], MUTED, 1.4, 0.7, dash=[3, 7])
    # origin axes at the camera
    pa = eout((t - 0.4) / 0.8)
    fl.polyline([(0, 0, 0.003), (0.35 * pa, 0, 0.003)], BAD, 3, pa)
    fl.polyline([(0, 0, 0.003), (0, 0.35 * pa, 0.003)], GOOD, 3, pa)
    fl.end_floor()
    ox, oy = fl.p(0.36, 0, 0.003)
    text(ctx, '+x', ox + 6, oy + 6, 18, BAD, True, a=pa)
    ox, oy = fl.p(0, 0.38, 0.003)
    text(ctx, '+y', ox - 8, oy - 6, 18, GOOD, True, 'r', a=pa)
    o = fl.p(-0.05, -0.05, 0.0)
    if pa > 0:
        callout(ctx, fl.p(0, 0, CAM_Z), (o[0] + 60, o[1] - 210), [('origin: the camera at the start', True),
                                                                  ('+x through Tag 1, +y to the left', False)],
                TEXT, pa, 18)
    # dimension lines
    ad = eout((t - 2.4) / 0.8)
    if ad > 0:
        fl.arrow_dim((0, -0.42, 0.003), (D, -0.42, 0.003), 'D', WARN, ad)
    for j, kk in enumerate((2, 3)):
        a2 = eout((t - 3.2 - 0.5 * j) / 0.7)
        if a2 > 0:
            fl.arrow_dim((D + 0.32, 0, 0.003), (D + 0.32, ys[kk], 0.003), f'y{"₂" if kk == 2 else "₃"}', TAG[kk], a2,
                         off=(46, 0))
    # tag labels
    for j, kk in enumerate((1, 2, 3)):
        a3 = eout((t - 1.6 - 0.35 * j) / 0.6)
        if a3 > 0:
            anc = fl.p(D, ys[kk], TAG_Z + 0.16)
            text(ctx, f'Tag {kk}', anc[0], anc[1] - 10, 22, TAG[kk], True, 'c', a3)
    lower_third(ctx, t, '01', 'The task', 'Where are the three tags, and how far apart, from one range, one '
                'half-drive and relative bearings?', d)


def sc_calib(ctx, f, t, d):
    cal = f.calib
    a0 = eout(t / 0.6)
    text(ctx, '02', 80, 150, 22, ACCENT, True, a=a0, track=2)
    text(ctx, 'Calibrated first', 132, 150, 40, TEXT, True, a=a0)
    text(ctx, 'Separate runs, before any trial and never from the scored distances.', 80, 196, 22, MUTED, a=a0)
    tiles = [
        ('CAMERA  α', f'{cal["camera"]["alpha"]:.1f}', 'px',
         [f'u₀ = {cal["camera"]["u0"]:.1f} px', 'three taped tag positions, pinhole fit', 'Phase 4: 633.6 px → −2.8 %'],
         TAG[1]),
        ('TOF BIAS  (N6)', f'+{100 * cal["tof_correction"]["c1"]:.2f}', '% of r',
         [f'{1000 * cal["tof_correction"]["c0"]:+.1f} mm offset', '3 taped distances × 50 readings',
          f'σ_r = {1000 * cal["noise"]["sigma_r"]:.1f} mm left after correcting'], WARN),
        ('BEARING  σ_rel  (N3–N5)', f'{1000 * cal["noise"]["sigma_rel"]:.2f}', 'mrad',
         ['300 frames parked at halfway', 'measured 0.13 mrad: sub-pixel flicker', 'so the floor √2/α applies'],
         TAG[3]),
        ('TRAVEL  σ_s  (N7)', f'{1000 * cal["noise"]["sigma_s"]:.2f}', 'mm',
         ['8 taped drives, same floor (Phase 4)',
          f'check drive today {1000 * cal["records"]["travel"]["confirmation_drive"]["error"]:+.1f} mm',
          'inside 2σ: kept'], TAG[2]),
    ]
    for j, (lab, val, unit, sub, c) in enumerate(tiles):
        a = eout((t - 0.35 - 0.3 * j) / 0.7)
        x = 80 + j * 445
        y = 330 + 30 * (1 - a)
        line(ctx, [(x, y), (x + 400, y)], LINE, 1.2, a)
        line(ctx, [(x, y), (x + 60 * eout((t - 0.6 - 0.3 * j) / 0.6), y)], c, 3, a)
        text(ctx, lab, x, y + 46, 17, MUTED, True, a=a, track=1.6)
        w = text(ctx, val, x, y + 150, 84, TEXT, True, a=a)
        text(ctx, unit, x + w + 12, y + 150, 26, MUTED, a=a)
        for k, s in enumerate(sub):
            text(ctx, s, x, y + 215 + k * 34, 20, MUTED if k else TEXT, a=a * eout((t - 0.8 - 0.3 * j) / 0.6))
    text(ctx, 'Frame and offsets:  lens 0.120 m and ToF 0.025 m behind the bumper  →  Δx = 0.095 m;'
              '  ToF tilted 12° up so its 19.5° cone clears the floor.', 80, 860, 21, MUTED,
         a=eout((t - 2.2) / 0.8))


CROP = {}


def robot_cam_frame(f, lt):
    p = f.td.image_at(lt)
    if p is None:
        return None
    key = str(p)
    if key not in CROP:
        im = cv2.imread(key)
        h, w = im.shape[:2]
        top = int(0.075 * h)
        im = cv2.resize(im[top:, int(top * w / h / 2):w - int(top * w / h / 2)], (w, h), interpolation=cv2.INTER_CUBIC)
        out = CACHE / 'robotcam' / (Path(key).stem + '.jpg')
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        CROP[key] = out
    return CROP[key]


def sc_detect(ctx, f, t, d):
    lt = f.phase_t.get('start_burst', 5.7) + 0.2 + t * 0.35       # the start burst, slowed
    p = robot_cam_frame(f, lt)
    if p is not None:
        blit(ctx, surface_from(p, 40), 0, 0, W, H, 1.0, r=0)
    vignette(ctx, 0.5)
    scrim(ctx, H - 330, H, 0.9)
    scrim(ctx, 0, 140, 0.7, up=True)
    row = f.row_at(lt)
    if row:
        zs = []
        for kk in (2, 3):
            zs.append(math.degrees(row[f'b{kk}'] - row['b1']))
        a = eout((t - 0.8) / 0.6)
        counter(ctx, W - 520, 110, 'z₂ = β₂ − β₁', f'{zs[0]:+.2f}', '°', TAG[2], a, 46)
        counter(ctx, W - 250, 110, 'z₃ = β₃ − β₁', f'{zs[1]:+.2f}', '°', TAG[3], a, 46)
    text(ctx, 'ROBOT CAMERA  ·  720p  ·  start burst, 40 frames', 80, 70, 18, TEXT, True, a=eout(t / 0.6), track=1.5)
    lower_third(ctx, t, '03', 'Three tags, one picture', 'AprilTag 36h11, centre from the diagonals.  '
                'β = atan((u₀ − u)/α).  Subtract angles: the heading error cancels.', d)


def tof_cone(fl, s, D, reach, c, a):
    apex = np.array([s + 0.095, 0.0, 0.135])
    tilt, half = math.radians(12), math.radians(9.75)
    L = (D - apex[0]) * reach
    ring = []
    for q in np.linspace(0, 2 * math.pi, 40):
        dz = math.tan(tilt) + math.tan(half) * math.sin(q)
        dy = math.tan(half) * math.cos(q)
        ring.append((apex[0] + L, dy * L, apex[2] + dz * L))
    fl.fill([tuple(apex), ring[0], ring[20]], c, 0.10 * a)
    for j in range(0, 40, 2):
        fl.fill([tuple(apex), ring[j], ring[(j + 2) % 40]], c, 0.045 * a)
    fl.polyline(ring + [ring[0]], c, 1.6, 0.8 * a)
    fl.polyline([tuple(apex), (apex[0] + L, 0, apex[2] + math.tan(tilt) * L)], c, 1.4, 0.7 * a, dash=[5, 5])
    return ring


def sc_range(ctx, f, t, d):
    sh = shot('range')
    i = sh.idx(t)
    sh.draw(ctx, i)
    fl = Floor(ctx, sh, i)
    D = f.est[0]
    reach = ease(prog(t, 0.8, 2.2))
    if reach > 0:
        tof_cone(fl, 0.0, D, reach, WARN, 1.0)
    vignette(ctx, 0.45)
    tof = f.td.tof
    k = int(clamp(prog(t, 2.2, 4.2) * len(tof), 0, len(tof)))
    if k > 0:
        r = np.mean([v for _, v in tof[:k]])
        counter(ctx, W - 640, 210, f'TOF RANGE  r   ·   {k} readings', f'{r:.4f}', 'm', WARN, eout((t - 2.2) / 0.5), 64)
    a2 = eout((t - 4.4) / 0.6)
    if a2 > 0:
        counter(ctx, W - 640, 360, 'D_r = r − bias(r) + Δx', f'{f.D_r:.4f}', 'm', TEXT, a2, 64)
        text(ctx, 'used once, as the start value of D (K7)', W - 640, 400, 20, MUTED, a=a2)
    lower_third(ctx, t, '04', 'One range', 'ToF to the tag line, plus the sensor offset: the camera is the origin.', d, y=170)


def sc_drive(ctx, f, t, d):
    t0, t1 = f.drive_win
    lt = t0 + t
    # left: phone footage with the tape ruler and the odometry marker
    pw = 608
    B.draw_phone(ctx, f.film, lt, 0, 0, pw, H)
    line(ctx, [(pw, 0), (pw, H)], BG, 4)
    # right: 3D chase cam
    sh = shot('drive')
    i = sh.idx(t)
    sh.draw(ctx, i, pw, 0)
    fl = Floor(ctx, sh, i, pw, 0)
    s = max(f.s_at(lt), 0.0)
    half = f.D_r / 2
    fl.begin_floor()
    fl.polyline([(0, -0.30, 0.002), (0, 0.30, 0.002)], MUTED, 2, 0.8)
    fl.polyline([(half, -0.42, 0.002), (half, 0.42, 0.002)], TAG[3], 3, 0.95)
    fl.polyline([(0, 0, 0.002), (f.est[0], 0, 0.002)], MUTED, 1.2, 0.5, dash=[4, 8])
    fl.polyline([(0, 0, 0.003), (s, 0, 0.003)], GOOD, 4, 0.95)
    fl.end_floor()
    q = fl.p(half, 0.44, 0.0)
    chip(ctx, q[0], q[1] - 40, 'D_r / 2', TAG[3], 1, 16, anchor='c', solid=True)
    q = fl.p(0, 0.32, 0.0)
    chip(ctx, q[0], q[1] - 40, 'start', MUTED, 1, 14, anchor='c', solid=True)
    # bursts: rays from the camera
    ys = {1: 0.0, 2: f.tape['d12'], 3: -f.tape['d13']}
    for (b0, b1) in ((f.phase_t.get('start_burst', 1e9), f.phase_t.get('drive', 1e9)), (f.half_t, f.td.t_end)):
        if b0 <= lt < b1:
            pa = 0.6 + 0.4 * math.sin(lt * 8)
            for kk in (1, 2, 3):
                fl.polyline([(s, 0, CAM_Z), (f.est[0], ys[kk], TAG_Z)], TAG[kk], 2.4, pa)
    # HUD
    hx = W - 470
    counter(ctx, hx, 150, 'ODOMETRY  s', f'{s:.3f}', 'm', GOOD, 1, 64)
    text(ctx, f'target  D_r / 2 = {half:.3f} m', hx, 195, 20, MUTED)
    bw = 380
    rrect(ctx, hx, 215, bw, 8, 4)
    src(ctx, LINE)
    ctx.fill()
    rrect(ctx, hx, 215, bw * clamp(s / half, 0, 1.1) / 1.1, 8, 4)
    src(ctx, GOOD)
    ctx.fill()
    xm = hx + bw / 1.1
    line(ctx, [(xm, 208), (xm, 230)], TAG[3], 2)
    name, pc = B.phase_name(f.film, lt)
    chip(ctx, hx, 252, name, pc, 1, 16)
    if lt >= f.stop_t:
        a2 = eout((lt - f.stop_t) / 0.6)
        sx = pw + 60
        counter(ctx, sx, 440, 'STOPPED AT', f'{f.s_o / f.D_r:.3f}', '· D_r', TEXT, a2, 52)
        text(ctx, f's_o = {f.s_o:.4f} m on odometry', sx, 482, 19, MUTED, a=a2)
        text(ctx, f'heading {f.td.summ["heading_end_odom_deg"]:+.2f}° at the stop', sx, 508, 19, MUTED, a=a2)
    text(ctx, 'REPLAY  ·  real EP model on the logged odometry', pw + 28, 44, 16, TEXT, True, a=0.9, track=1.6)
    lower_third(ctx, t, '05', 'Half the distance, on odometry', 'Drive D_r/2 straight, heading held on the '
                'odometry yaw.', d, x=pw + 60, y=250)


def sc_second(ctx, f, t, d):
    lt = f.half_t + 0.1 + t * 0.2
    p = robot_cam_frame(f, lt)
    if p is not None:
        blit(ctx, surface_from(p, 40), 0, 0, W, H, 1.0, r=0)
    vignette(ctx, 0.5)
    scrim(ctx, H - 330, H, 0.9)
    row = f.row_at(lt)
    if row:
        a = eout((t - 0.6) / 0.6)
        counter(ctx, W - 520, 110, 'z₂ at halfway', f'{math.degrees(row["b2"] - row["b1"]):+.2f}', '°', TAG[2], a, 46)
        counter(ctx, W - 250, 110, 'z₃ at halfway', f'{math.degrees(row["b3"] - row["b1"]):+.2f}', '°', TAG[3], a, 46)
    text(ctx, 'ROBOT CAMERA  ·  halfway burst, 40 frames', 80, 70, 18, TEXT, True, a=eout(t / 0.6), track=1.5)
    lower_third(ctx, t, '06', 'A second look', 'The same tags from a second viewpoint pin the ratio of D to s.', d)


def ellipse_pts(c, P2, scale):
    vals, vecs = np.linalg.eigh(P2)
    semi = 2.448 * np.sqrt(np.clip(vals, 1e-12, None)) * scale
    th = np.linspace(0, 2 * math.pi, 60)
    return [tuple(c + vecs @ np.array([semi[0] * math.cos(q), semi[1] * math.sin(q)])) for q in th]


def sc_map(ctx, f, t, d):
    sh = shot('map')
    i = sh.idx(t)
    sh.draw(ctx, i)
    fl = Floor(ctx, sh, i)
    steps = f.steps
    n = len(steps) - 1
    k = int(round(ease(prog(t, 1.2, d - 3.2)) * n))
    x, P = steps[k]['x'], steps[k]['P']
    D, so = x[0], f.s_o
    EX = 6.0
    fl.begin_floor()
    # start pose footprint
    fl.polyline([(0.12, -0.12, 0.003), (-0.20, -0.12, 0.003), (-0.20, 0.12, 0.003), (0.12, 0.12, 0.003),
                 (0.12, -0.12, 0.003)], MUTED, 1.6, 0.7, dash=[6, 6])
    fl.polyline([(0, 0, 0.003), (so, 0, 0.003)], GOOD, 3, 0.8)
    # estimates on the floor: 95 % ellipses (x6), tag line
    if k > 0:
        fl.polyline([(D, -0.55, 0.003), (D, 0.62, 0.003)], TEXT, 1.4, 0.5, dash=[8, 8])
        for kk in (2, 3):
            c = np.array([x[0], x[kk]])
            Pb = P[np.ix_([0, kk], [0, kk])]
            pts = [(u, v, 0.004) for u, v in ellipse_pts(c, Pb, EX)]
            fl.fill(pts, TAG[kk], 0.22)
            fl.polyline(pts + [pts[0]], TAG[kk], 2.2, 0.95)
        sD = math.sqrt(P[0, 0])
        fl.polyline([(D - 2.448 * sD * EX, 0, 0.004), (D + 2.448 * sD * EX, 0, 0.004)], TAG[1], 5, 0.7)
    fl.end_floor()
    # the newest few readings as rays (accepted in the tag's colour, rejected red)
    for j in range(max(1, k - 3), k + 1):
        st = steps[j]['st']
        if st is None:
            continue
        kk = st.reading.tag
        sx = 0.0 if st.reading.where == 'start' else so
        al = 0.35 + 0.65 * (j == k)
        fl.polyline([(sx, 0, CAM_Z), (x[0], x[kk], TAG_Z)], TAG[kk] if st.accepted else BAD, 2.6, al)
    for kk, yy in ((1, 0.0), (2, x[2]), (3, x[3])):
        q = fl.p(x[0], yy, TAG_Z + 0.20)
        if k > 0:
            text(ctx, f'Tag {kk}', q[0], q[1] - 6, 20, TAG[kk], True, 'c')
    vignette(ctx, 0.4)
    # side panel: the state
    px = W - 520
    acc = sum(1 for s_ in steps[1:k + 1] if s_['st'].accepted)
    rej = k - acc
    a = eout(t / 0.6)
    text(ctx, f'READING  {k} / {n}', px, 120, 18, MUTED, True, a=a, track=1.6)
    rows_ = [('D', x[0], P[0, 0]), ('s', x[1], P[1, 1]), ('y₂', x[2], P[2, 2]), ('y₃', x[3], P[3, 3])]
    for j, (nm, v, var) in enumerate(rows_):
        yy = 185 + j * 62
        text(ctx, nm, px, yy, 30, TEXT, True, a=a)
        text(ctx, f'{v:+.4f}', px + 300, yy, 34, TEXT, True, 'r', a, mono=True)
        text(ctx, f'± {1000 * math.sqrt(var):4.1f} mm', px + 470, yy, 22, MUTED, False, 'r', a, mono=True)
    text(ctx, f'accepted {acc}', px, 470, 24, GOOD, True, a=a)
    text(ctx, f'gated out {rej}', px + 220, 470, 24, BAD, True, a=a)
    text(ctx, 'd² > 3.84 rejects a reading (K20)', px, 502, 18, MUTED, a=a)
    text(ctx, f'ellipses: 95 %, drawn ×{EX:.0f}', px, 534, 18, MUTED, a=a)
    if k == n:
        a2 = eout((t - (d - 3.0)) / 0.7)
        dd = f.film.td.res.as_dict() if hasattr(f.film.td.res, 'as_dict') else {}
        y2, y3 = x[2], x[3]
        s12, s13 = math.sqrt(P[2, 2]), math.sqrt(P[3, 3])
        s23 = math.sqrt(P[2, 2] + P[3, 3] - 2 * P[2, 3])
        for j, (lab, v, sg, c) in enumerate((('d₁₂', abs(y2), s12, TAG[2]), ('d₁₃', abs(y3), s13, TAG[3]),
                                             ('d₂₃', abs(y2 - y3), s23, PAIR23))):
            yy = 640 + j * 70
            text(ctx, lab, px, yy, 30, c, True, a=a2)
            text(ctx, f'{1000 * v:.1f}', px + 300, yy, 38, TEXT, True, 'r', a2, mono=True)
            text(ctx, f'± {1000 * sg:.1f} mm', px + 470, yy, 22, MUTED, False, 'r', a2, mono=True)
    lower_third(ctx, t, '07', 'The map builds', 'Four states (D, s, y₂, y₃), one relative bearing at a time; '
                'no matrix is ever inverted.', d)


def sc_trials(ctx, f, t, d):
    a0 = eout(t / 0.6)
    text(ctx, '08', 80, 150, 22, ACCENT, True, a=a0, track=2)
    text(ctx, 'Five trials against the tape', 132, 150, 40, TEXT, True, a=a0)
    text(ctx, 'Estimates locked with a SHA-256 hash first; the tag-to-tag distances were taped afterwards.', 80, 196,
         22, MUTED, a=a0)
    rows = f.rows
    pairs = [('d12', 'Tags 1–2', TAG[2]), ('d13', 'Tags 1–3', TAG[3]), ('d23', 'Tags 2–3', PAIR23)]
    x0, x1 = 420, 1500
    lo, hi = -20.0, 10.0

    def X(v):
        return x0 + (v - lo) / (hi - lo) * (x1 - x0)
    ya = 330
    for v in range(-20, 11, 5):
        line(ctx, [(X(v), ya - 20), (X(v), ya + 3 * 150 - 40)], LINE if v else MUTED, 1 if v else 1.6, a0)
        text(ctx, f'{v:+d}' if v else '0', X(v), ya + 3 * 150 - 10, 16, FAINT, anchor='c', a=a0)
    text(ctx, 'estimate − tape  (mm)', x1, ya + 3 * 150 + 22, 16, FAINT, anchor='r', a=a0)
    for j, (key, lab, c) in enumerate(pairs):
        yy = ya + 40 + j * 150
        a = eout((t - 0.5 - 0.5 * j) / 0.7)
        text(ctx, lab, 80, yy + 8, 30, c, True, a=a)
        text(ctx, f'tape {1000 * f.tape[key]:.0f} mm', 80, yy + 40, 18, MUTED, a=a)
        es = [1000 * (float(r[key]) - f.tape[key]) for r in rows]
        sg = np.mean([1000 * float(r['s' + key[1:]]) for r in rows])
        m = float(np.mean(es))
        rrect(ctx, X(m - sg), yy - 16, X(m + sg) - X(m - sg), 32, 6)
        src(ctx, c, 0.14 * a)
        ctx.fill()
        for q, e in enumerate(es):
            g = eout((t - 0.8 - 0.5 * j - 0.1 * q) / 0.5)
            dot(ctx, X(e), yy + (q - 2) * 5, 8, c, a * g, ring=BG)
        line(ctx, [(X(m), yy - 26), (X(m), yy + 26)], TEXT, 2.5, a)
        text(ctx, f'MAE {np.mean(np.abs(es)):.1f}', x1 + 60, yy + 2, 30, TEXT, True, a=a, mono=True)
        text(ctx, f'range {max(es) - min(es):.1f} · mean {m:+.1f} · σ {sg:.1f}', x1 + 60, yy + 34, 17, MUTED, a=a)
    a4 = eout((t - 3.2) / 0.8)
    text(ctx, 'Each pair: all five errors share one sign — a systematic scale error, not noise; averaging '
              'will not remove it.', 80, 900, 22, TEXT, a=a4)
    text(ctx, 'Band: ±1σ from the filter (K26).  Bar: the mean.', 80, 936, 18, MUTED, a=a4)


def sc_findings(ctx, f, t, d):
    a0 = eout(t / 0.6)
    text(ctx, '09', 80, 150, 22, ACCENT, True, a=a0, track=2)
    text(ctx, 'What the data says', 132, 150, 40, TEXT, True, a=a0)
    items = [
        ('The halfway view disagreed with range + odometry.', 'Its bearings put the tag line 3–6 cm farther than '
         'ToF and odometry. The gate (K20) rejected all of them, so ΔD ≈ 0 and Δs ≈ 0 (K27); K28 counts 80 '
         'rejections a trial.', BAD),
        ('One sign per pair: systematic.', 'Tags 1–3 short by 13 mm in all five trials. Suspects: the projection '
         'centre’s depth (lens 0.120 m taped vs 0.167 m fitted in Phase 4), distortion at wide angles, odometry '
         'reading long.', WARN),
        ('Measured, not assumed.', 'Tag 2 needs its white quiet zone; the ToF cone met the floor until tilted 12° '
         'up and the floor tape came off. Each was found on the logs and fixed before the trials.', TAG[1]),
    ]
    for j, (h1, h2, c) in enumerate(items):
        a = eout((t - 0.5 - 0.9 * j) / 0.7)
        y = 300 + j * 210
        line(ctx, [(80, y - 34), (80, y + 120)], c, 4, a)
        text(ctx, h1, 120, y, 34, TEXT, True, a=a)
        words, cur, out = h2.split(), '', []
        for wd in words:
            if len(cur) + len(wd) > 110:
                out.append(cur)
                cur = wd
            else:
                cur = (cur + ' ' + wd).strip()
        out.append(cur)
        for q, ln in enumerate(out):
            text(ctx, ln, 120, y + 46 + q * 32, 22, MUTED, a=a)


def sc_end(ctx, f, t, d):
    sh = shot('hero')
    sh.draw(ctx, sh.n - 1, a=0.35)
    vignette(ctx, 0.7)
    rows = f.rows
    maes = [np.mean([abs(1000 * (float(r[k]) - f.tape[k])) for r in rows]) for k in ('d12', 'd13', 'd23')]
    a = eout(t / 0.8)
    text(ctx, 'Three tags, mapped from one range', W / 2, 470, 64, TEXT, True, 'c', a)
    text(ctx, f'MAE over five trials:  {maes[0]:.1f}  ·  {maes[1]:.1f}  ·  {maes[2]:.1f} mm', W / 2, 540, 28, MUTED,
         False, 'c', a)
    text(ctx, 'github.com/Ziad-Behairy/SCE672-Phase5-Tag-Map', W / 2, 640, 24, ACCENT, True, 'c',
         eout((t - 0.6) / 0.8))
    text(ctx, 'Ziad Aboelkhir  ·  SCE-672 Advanced Robotics  ·  KFUPM', W / 2, 690, 20, MUTED, False, 'c',
         eout((t - 0.6) / 0.8))


# ------------------------------------------------------------------ data + timeline
class F2:
    def __init__(self, a):
        self.film = B.Film(a)
        fm = self.film
        for k in ('td', 'est', 'steps', 'phase_t', 'stop_t', 'half_t', 'D_r', 's_o', 'rows', 'tape', 'calib'):
            setattr(self, k, getattr(fm, k))
        self.drive_win = (fm.phase_t.get('drive', 8.0) - 0.3, fm.td.t_end - 0.4)

    def s_at(self, t):
        return self.film.s_at(t)

    def row_at(self, t):
        return self.film.row_at(t)


def timeline(f):
    dr = f.drive_win[1] - f.drive_win[0]
    seq = [(sc_hero, 6.0), (sc_task, 8.0), (sc_calib, 7.5), (sc_detect, 7.0), (sc_range, 7.0), (sc_drive, dr),
           (sc_second, 5.5), (sc_map, 12.0), (sc_trials, 11.0), (sc_findings, 12.0), (sc_end, 5.0)]
    out, t0 = [], 0.0
    for fn, d in seq:
        out.append((fn, t0, d))
        t0 += d - 0.5
    return out, t0 + 0.5


FILM = TL = None


def init(a):
    global FILM, TL
    FILM = F2(a)
    TL = timeline(FILM)


def render(ft):
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)
    src(ctx, BG)
    ctx.paint()
    for fn, t0, d in TL[0]:
        if t0 <= ft < t0 + d:
            lt = ft - t0
            a_in = 1.0 if t0 == 0 else eout((lt - 0.25) / 0.3)
            a_out = 1 - ease((lt - (d - 0.5)) / 0.25) if lt > d - 0.5 else 1.0
            a = min(a_in, a_out)
            if a <= 0:
                continue
            ctx.push_group()
            fn(ctx, FILM, lt, d)
            ctx.pop_group_to_source()
            ctx.paint_with_alpha(clamp(a))
    surf.flush()
    return np.ndarray((H, W, 4), np.uint8, surf.get_data())[:, :, :3].tobytes()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--trial', type=int, default=5)
    ap.add_argument('--phone', default=str(ROOT / 'data' / 'phone' / 'phone_trial.mp4'))
    ap.add_argument('--phone-start', type=float, default=8.45)
    ap.add_argument('--mark-at', type=float, default=0.95)
    ap.add_argument('--board-at', type=float, default=1.825)
    ap.add_argument('--render-3d', action='store_true')
    ap.add_argument('--only-3d')
    ap.add_argument('--stills', type=float, nargs='*')
    ap.add_argument('--jobs', type=int, default=14)
    ap.add_argument('--out', default=str(RESULTS / 'video' / 'phase5_film.mp4'))
    a = ap.parse_args()
    init(a)
    if a.render_3d:
        render_3d(FILM, a.only_3d)
        if a.stills is None and a.only_3d:
            return
    total = TL[1]
    print('timeline: ' + '  '.join(f'{fn.__name__[3:]} {t0:.1f}' for fn, t0, _ in TL[0]) + f'  end {total:.1f} s')
    if a.stills is not None:
        out = RESULTS / 'video' / 'stills'
        out.mkdir(parents=True, exist_ok=True)
        for s in a.stills:
            cv2.imwrite(str(out / f'v2_{s:06.2f}.png'), np.frombuffer(render(s), np.uint8).reshape(H, W, 3))
        print(f'{len(a.stills)} stills in {out}')
        return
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
    print(f'{a.out}  ({total:.1f} s)')


if __name__ == '__main__':
    main()
