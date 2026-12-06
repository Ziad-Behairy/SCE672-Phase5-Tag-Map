#!/usr/bin/env python3
"""Phase 5 video, drawn entirely from one trial's own logs (1920x1080, 30 fps, H.264):

  title card -> the setup (plan view + the four steps) -> the trial in real time:
      robot camera with the three tag boxes and relative bearings | live top view (ToF beam, bearing rays, robot
      moving on odometry) | sensor numbers | phase timeline
  -> the filter at work (every reading of K11-K24: the map and its 95 % ellipses shrinking, D moving off D_r)
  -> results (the trial's map numbers, the five-trial figures and scores if they exist) -> end card

    python3 scripts/make_video.py --trial 1
    python3 scripts/make_video.py --trial 1 --phone ~/Videos/p5_trial1.mp4 --phone-offset 3.2
                    # phone footage of the straight drive as the main picture, the robot camera picture-in-picture;
                    # --phone-offset: phone time (s) at log t = 0 (clap or flash at the start helps)
    python3 scripts/make_video.py --trial 1 --stills 2 8 20   # PNG stills at those log times, no video

Camera frames: the filmed trial (launch with save_frames:=true -> data/frames/trial_NN/<time>/<stamp_ns>.jpg).
Output: results/video/phase5_trial_NN.mp4.
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from p5common import RESULTS, ROOT, C
from kf_tags import trial as T
from kf_tags.estimator import Reading, TagFilter

W, H, FPS = 1920, 1080, 30
BG, PANEL, EDGE = (11, 15, 20), (18, 24, 33), (36, 46, 60)
TEXT, MUTED, FAINT = (238, 243, 248), (140, 153, 170), (70, 82, 98)
TAGC = {1: (51, 140, 237), 2: (231, 102, 36), 3: (0, 168, 136)}     # dark-mode steps of the report's slots 1-3
ROBOT, GOOD = (190, 198, 210), (61, 220, 151)
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
BOLD = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
MONO = '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'
_fonts = {}


def font(size, kind='r'):
    key = (size, kind)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype({'r': FONT, 'b': BOLD, 'm': MONO}[kind], size)
    return _fonts[key]


PHASES = [('range', 'ToF range, once'), ('start', 'Start burst: all three tags'),
          ('drive', 'Straight drive: half of D_r on odometry'), ('halfway', 'Halfway burst'),
          ('filter', 'Kalman filter: one relative bearing at a time')]
PHASE_OF = {'wait': None, 'range': 'range', 'start_burst': 'start', 'start': 'start', 'drive': 'drive',
            'stop': 'drive', 'settle': 'drive', 'half_burst': 'halfway', 'halfway': 'halfway', 'done': 'halfway'}


# ------------------------------------------------------------------ data
class TrialData:
    def __init__(self, folder, cfg):
        self.folder = folder
        self.name = folder.name
        self.summ = T.load_summary(folder)
        self.frames = T.read_frames(folder / 'frames.csv')
        self.tof = [(float(a), float(b)) for a, b in _rows(folder / 'tof.csv')]
        odo = [(float(a), float(b)) for a, b, _ in _rows(folder / 'odom.csv')]
        self.odo_t = np.array([0.0] + [t for t, _ in odo])
        self.odo_s = np.cumsum([0.0] + [d for _, d in odo])
        self.res = T.estimate(folder, cfg)
        cam = cfg['camera']
        self.alpha, self.u0 = float(cam['alpha']), float(cam['u0'])
        self.t_end = max(r['t'] for r in self.frames) + 0.5
        self.images = self._find_images()
        self.steps = self._filter_steps(cfg)

    def _find_images(self):
        base = ROOT / 'data' / 'frames' / self.name
        runs = sorted(p for p in base.glob('*') if p.is_dir()) if base.exists() else []
        if not runs:
            return {}
        files = sorted((int(p.stem), p) for p in runs[-1].glob('*.jpg'))
        stamps = np.array([f[0] for f in files], dtype=np.int64)
        out = {}
        for r in self.frames:                                  # image stamp (logged to 1 us) -> log time
            ns = int(round(r['stamp'] * 1e9))
            i = int(np.searchsorted(stamps, ns))
            best = min((j for j in (i - 1, i) if 0 <= j < len(stamps)), key=lambda j: abs(stamps[j] - ns),
                       default=None)
            if best is not None and abs(stamps[best] - ns) < 2_000_000:          # within 2 ms
                out[r['t']] = files[best][1]
        return out

    def _filter_steps(self, cfg):
        """Rerun K6-K24 keeping x and P after every reading (the video animates them)."""
        r = self.res
        readings = T.readings_from_frames(self.frames, self.alpha, self.u0)
        first2 = next(x.z for x in readings if x.where == 'halfway' and x.tag == 2)
        first3 = next(x.z for x in readings if x.where == 'halfway' and x.tag == 3)
        kf = TagFilter.init(r.D_r, r.s_o, r.sigma_r, r.sigma_s, r.sigma_rel, first2, first3)
        steps = [(None, kf.x.copy(), kf.P.copy())]
        for rd in readings:
            kf.update(rd)
            steps.append((rd, kf.x.copy(), kf.P.copy()))
        return steps

    def s_at(self, t):
        return float(np.interp(t, self.odo_t, self.odo_s))

    def frame_at(self, t):
        best = None
        for r in self.frames:
            if r['t'] <= t:
                best = r
            else:
                break
        return best

    def image_at(self, t):
        keys = [k for k in self.images if k <= t]
        return self.images[max(keys)] if keys else None

    def tof_upto(self, t):
        return [r for tt, r in self.tof if tt <= t]


def _rows(path):
    import csv
    with open(path, newline='') as fh:
        rd = csv.reader(fh)
        next(rd)
        return [row for row in rd]


# ------------------------------------------------------------------ drawing helpers
def rounded(d, box, fill=PANEL, outline=EDGE, r=18, width=2):
    d.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=width)


def label(d, xy, text, size=26, color=TEXT, kind='r', anchor='la'):
    d.text(xy, text, font=font(size, kind), fill=color, anchor=anchor)


def pill(d, xy, text, color, size=24):
    x, y = xy
    w = d.textlength(text, font=font(size, 'b')) + 36
    d.rounded_rectangle((x - w, y, x, y + size + 20), radius=(size + 20) // 2, fill=color)
    d.text((x - w / 2, y + (size + 20) / 2), text, font=font(size, 'b'), fill=BG, anchor='mm')


class MapView:
    """World (m) -> pixels inside a box, equal scale; x to the right, +y up (left of the robot)."""

    def __init__(self, box, D):
        self.box = box
        x0, y0, x1, y1 = box
        self.xlim = (-0.45, D + 0.55)
        self.ylim = (-0.85, 0.95)
        self.k = min((x1 - x0 - 40) / (self.xlim[1] - self.xlim[0]), (y1 - y0 - 70) / (self.ylim[1] - self.ylim[0]))
        self.ox = x0 + 20 - self.xlim[0] * self.k
        self.oy = y0 + 50 + self.ylim[1] * self.k

    def p(self, x, y):
        return (self.ox + x * self.k, self.oy - y * self.k)

    def grid(self, d):
        for gx in np.arange(0, self.xlim[1], 0.5):
            d.line([self.p(gx, self.ylim[0]), self.p(gx, self.ylim[1])], fill=(28, 36, 48), width=1)
            if gx < self.xlim[1] - 0.35:
                label(d, self.p(gx, self.ylim[0] + 0.02), f'{gx:.1f}', 16, FAINT, anchor='mb')
        for gy in np.arange(-0.5, 0.75, 0.5):
            d.line([self.p(self.xlim[0], gy), self.p(self.xlim[1], gy)], fill=(28, 36, 48), width=1)
        label(d, self.p(self.xlim[1] - 0.02, self.ylim[0] + 0.02), 'x (m)', 16, FAINT, anchor='rb')

    def robot(self, d, x, color=ROBOT):
        L, Wd = 0.32, 0.24
        pts = [self.p(x - L, -Wd / 2), self.p(x, -Wd / 2), self.p(x + 0.04, 0), self.p(x, Wd / 2), self.p(x - L, Wd / 2)]
        d.polygon(pts, fill=color, outline=BG)
        cx, cy = self.p(x, 0)
        d.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), fill=BG)

    def ellipse(self, d, centre, P2, color, width=3):
        vals, vecs = np.linalg.eigh(P2)
        semi = math.sqrt(5.99) * np.sqrt(np.clip(vals, 0, None))
        th = np.linspace(0, 2 * math.pi, 90)
        pts = [self.p(*(centre + vecs @ np.array([semi[0] * math.cos(a), semi[1] * math.sin(a)]))) for a in th]
        d.line(pts + [pts[0]], fill=color, width=width, joint='curve')


# ------------------------------------------------------------------ scenes
def title_card(alpha=1.0):
    img = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(img)
    label(d, (W / 2, 330), 'SCE-672 Advanced Robotics · Project Phase 5', 34, MUTED, anchor='mm')
    label(d, (W / 2, 450), 'Mapping three tags from one range', 76, TEXT, 'b', anchor='mm')
    label(d, (W / 2, 540), 'ToF range once · a straight drive of half of it on odometry · relative bearings · '
                           '4-state Kalman filter', 30, MUTED, anchor='mm')
    for k, x in ((1, W / 2 - 160), (2, W / 2), (3, W / 2 + 160)):
        d.rounded_rectangle((x - 50, 620, x + 50, 720), radius=10, fill=TAGC[k])
        label(d, (x, 670), f'Tag {k}', 26, BG, 'b', anchor='mm')
    label(d, (W / 2, 830), 'Ziad Aboelkhir · KFUPM · Prof. Aamer Iqbal Bhatti', 30, TEXT, anchor='mm')
    label(d, (W / 2, 875), 'DJI RoboMaster EP Core · Ubuntu 24.04 · ROS 2 Jazzy', 24, MUTED, anchor='mm')
    return _fade(img, alpha)


def setup_card(td, alpha=1.0):
    img = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(img)
    label(d, (90, 80), 'The experiment', 48, TEXT, 'b')
    D = td.res.x[0]
    mv = MapView((90, 170, 1150, 900), D)
    rounded(d, (90, 170, 1150, 900))
    mv.grid(d)
    ys = {1: 0.0, 2: td.res.x[2], 3: td.res.x[3]}
    d.line([mv.p(D, min(ys.values()) - 0.2), mv.p(D, max(ys.values()) + 0.2)], fill=(120, 128, 140), width=10)
    s = td.res.x[1]
    for k in (1, 2, 3):
        for x0 in (0.0, s):
            d.line([mv.p(x0, 0), mv.p(D, ys[k])], fill=TAGC[k], width=2)
        cx, cy = mv.p(D, ys[k])
        d.rectangle((cx - 13, cy - 13, cx + 13, cy + 13), fill=TAGC[k])
        label(d, (cx + 28, cy), f'Tag {k}', 24, TEXT, anchor='lm')
    mv.robot(d, 0.0)
    mv.robot(d, s, (120, 128, 140))
    label(d, mv.p(-0.1, 0.22), 'start (0, 0)', 22, TEXT, anchor='mm')
    label(d, mv.p(s - 0.1, 0.22), 'halfway', 22, TEXT, anchor='mm')
    steps = [('1', 'Range once', 'ToF to the board: D_r = r + Δx'),
             ('2', 'Start burst', 'bearings of all three tags, z = β_i − β_1'),
             ('3', 'Drive straight', 'half of D_r, on odometry only'),
             ('4', 'Halfway burst', 'the same three tags again'),
             ('5', 'Filter', 'x = (D, s, y2, y3), scalar updates, no inverse')]
    for i, (n, a, b) in enumerate(steps):
        y = 200 + i * 140
        d.ellipse((1210, y, 1270, y + 60), fill=(36, 46, 60))
        label(d, (1240, y + 30), n, 28, TEXT, 'b', anchor='mm')
        label(d, (1295, y + 4), a, 30, TEXT, 'b')
        label(d, (1295, y + 44), b, 23, MUTED)
    return _fade(img, alpha)


def trial_frame(td, t, phone=None, filter_k=None):
    img = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(img)
    fr = td.frame_at(t)
    ph = 'filter' if filter_k is not None else PHASE_OF.get(fr['where'] if fr else 'wait')
    label(d, (60, 38), f'Trial {td.name[-2:]}', 40, TEXT, 'b')
    label(d, (275, 50), 'SCE-672 Phase 5 · three tags from one range', 26, MUTED)
    if ph:
        pill(d, (W - 60, 30), dict(PHASES)[ph], TEXT)

    # ---- left: robot camera (or phone footage + camera inset)
    cam_box = (60, 110, 1020, 650)
    rounded(d, (cam_box[0] - 4, cam_box[1] - 4, cam_box[2] + 4, cam_box[3] + 4), fill=PANEL)
    path = td.image_at(t if filter_k is None else td.t_end)
    cam = None
    if path is not None:
        cam = Image.open(path).convert('RGB').resize((960, 540), Image.LANCZOS)
    if phone is not None and phone[0] is not None:
        img.paste(phone[0].resize((960, 540), Image.LANCZOS), cam_box[:2])
        if cam is not None:
            img.paste(cam.resize((384, 216), Image.LANCZOS), (cam_box[2] - 400, cam_box[3] - 232))
            d.rectangle((cam_box[2] - 402, cam_box[3] - 234, cam_box[2] - 14, cam_box[3] - 14), outline=TEXT, width=2)
        label(d, (cam_box[0] + 16, cam_box[3] - 40), 'phone', 22, TEXT, 'b')
    elif cam is not None:
        img.paste(cam, cam_box[:2])
    else:
        label(d, ((cam_box[0] + cam_box[2]) / 2, 380), 'no saved camera frames (launch with save_frames:=true)', 24,
              MUTED, anchor='mm')
    label(d, (cam_box[0], cam_box[3] + 14), 'robot camera, 720p: tag boxes, bearings β and relative bearings z',
          20, MUTED)

    # ---- right: live top view
    D_r = td.res.D_r
    mbox = (1060, 110, 1860, 650)
    rounded(d, mbox)
    label(d, (mbox[0] + 20, mbox[1] + 14), 'top view, live', 24, TEXT, 'b')
    mv = MapView(mbox, max(D_r, td.res.x[0]))
    mv.grid(d)
    x_rob = td.s_at(t) if filter_k is None else td.res.s_o
    tofs = td.tof_upto(t)
    if tofs or filter_k is not None:
        Dline = D_r if filter_k is None else td.steps[filter_k][1][0]
        d.line([mv.p(Dline, -0.75), mv.p(Dline, 0.85)], fill=(120, 128, 140), width=8)
        label(d, mv.p(Dline, 0.88), 'board' if filter_k is not None else 'board at D_r', 18, MUTED, anchor='mb')
    if ph == 'range' and tofs:
        tx = x_rob + 0.0
        cone = [mv.p(tx, 0), mv.p(D_r, (D_r - tx) * math.tan(math.radians(10))),
                mv.p(D_r, -(D_r - tx) * math.tan(math.radians(10)))]
        d.polygon(cone, fill=(60, 52, 24))
    if fr is not None and filter_k is None:
        depth = max(D_r - x_rob, 0.3)
        for k in (1, 2, 3):
            u = fr[f'u{k}']
            if math.isfinite(u):
                b = math.atan((td.u0 - u) / td.alpha)
                d.line([mv.p(x_rob, 0), mv.p(x_rob + depth, depth * math.tan(b))], fill=TAGC[k], width=3)
    if filter_k is not None:
        _, x, P = td.steps[filter_k]
        for k, idx in ((1, None), (2, 2), (3, 3)):
            y = 0.0 if idx is None else x[idx]
            for x0 in (0.0, x[1]):
                d.line([mv.p(x0, 0), mv.p(x[0], y)], fill=TAGC[k], width=1)
            P2 = np.array([[P[0, 0], 0], [0, 1e-12]]) if idx is None else P[np.ix_([0, idx], [0, idx])]
            mv.ellipse(d, np.array([x[0], y]), P2, TAGC[k])
            cx, cy = mv.p(x[0], y)
            d.rectangle((cx - 9, cy - 9, cx + 9, cy + 9), fill=TAGC[k])
        mv.robot(d, 0.0, (90, 98, 110))
    mv.robot(d, x_rob)

    # ---- bottom left: sensor numbers
    nbox = (60, 700, 1020, 960)
    rounded(d, nbox)
    label(d, (nbox[0] + 24, nbox[1] + 18), 'sensors', 24, TEXT, 'b')
    r_now = tofs[-1] if tofs else None
    r_mean = sum(tofs) / len(tofs) if tofs else None
    n_start = sum(1 for f in td.frames if f['where'] == 'start' and f['t'] <= t and T.complete(f))
    n_half = sum(1 for f in td.frames if f['where'] == 'halfway' and f['t'] <= t and T.complete(f))
    rows = [('ToF reading r', '—' if r_now is None else f'{r_now:.3f} m',
             '' if r_mean is None else f'mean of {len(tofs)}: {r_mean:.4f} m'),
            ('D_r = r + Δx', f'{D_r:.4f} m' if len(tofs) >= len(td.tof) and tofs else '—',
             f'drive D_r / 2 = {D_r / 2:.4f} m' if len(tofs) >= len(td.tof) and tofs else ''),
            ('odometry s_o', f'{td.s_at(t):.4f} m', f'heading held on odometry yaw'),
            ('frames, all three tags', f'start {n_start}   halfway {n_half}', '')]
    if fr is not None and T.complete(fr):
        b = [math.atan((td.u0 - fr[f'u{k}']) / td.alpha) for k in (1, 2, 3)]
        rows.append(('relative bearings', f'z2 {math.degrees(b[1] - b[0]):+.2f}°   z3 {math.degrees(b[2] - b[0]):+.2f}°',
                     ''))
    for i, (a, b, c) in enumerate(rows):
        y = nbox[1] + 62 + i * 38
        label(d, (nbox[0] + 24, y), a, 22, MUTED)
        label(d, (nbox[0] + 330, y), b, 23, TEXT, 'm')
        label(d, (nbox[0] + 700, y), c, 19, MUTED)

    # ---- bottom right: the estimate
    ebox = (1060, 700, 1860, 960)
    rounded(d, ebox)
    label(d, (ebox[0] + 24, ebox[1] + 18), 'estimate (K11-K26)', 24, TEXT, 'b')
    if filter_k is None:
        label(d, ((ebox[0] + ebox[2]) / 2, (ebox[1] + ebox[3]) / 2 + 10),
              'after the halfway burst: every reading, one at a time', 22, MUTED, anchor='mm')
    else:
        rd, x, P = td.steps[filter_k]
        sd = np.sqrt(np.diag(P))
        s23 = math.sqrt(max(P[2, 2] + P[3, 3] - 2 * P[2, 3], 0))
        lines = [('D', f'{x[0]:.4f} ± {sd[0]:.4f} m', f'D_r {D_r:.4f}'),
                 ('s', f'{x[1]:.4f} ± {sd[1]:.4f} m', f's_o {td.res.s_o:.4f}'),
                 ('d12 · d13', f'{abs(x[2]):.4f} ± {sd[2]:.4f}   {abs(x[3]):.4f} ± {sd[3]:.4f}', ''),
                 ('d23', f'{abs(x[2] - x[3]):.4f} ± {s23:.4f} m', '')]
        for i, (a, b, c) in enumerate(lines):
            y = ebox[1] + 62 + i * 40
            label(d, (ebox[0] + 24, y), a, 22, MUTED)
            label(d, (ebox[0] + 170, y), b, 23, TEXT, 'm')
            label(d, (ebox[0] + 620, y), c, 19, MUTED)
        n = len(td.steps) - 1
        label(d, (ebox[0] + 24, ebox[3] - 34), f'reading {filter_k}/{n}' + (
            f'  ·  Tag {rd.tag} {rd.where}' if rd is not None else '  ·  initial guess (K6-K10)'), 19, MUTED)

    # ---- timeline
    tb = (60, 1000, 1860, 1030)
    d.rounded_rectangle(tb, radius=15, fill=PANEL)
    spans = _phase_spans(td)
    total = td.t_end
    for key, (a, b) in spans.items():
        xa = tb[0] + (tb[2] - tb[0]) * a / total
        xb = tb[0] + (tb[2] - tb[0]) * b / total
        d.rounded_rectangle((xa, tb[1] + 4, max(xb, xa + 6), tb[3] - 4), radius=11,
                            fill=(56, 68, 86) if key != ph else (120, 160, 220))
    xt = tb[0] + (tb[2] - tb[0]) * min(t, total) / total
    d.line([(xt, tb[1] - 8), (xt, tb[3] + 8)], fill=TEXT, width=3)
    label(d, (tb[0], tb[3] + 10), f't = {min(t, total):5.1f} s (log time)', 18, MUTED, 'm')
    return img


def _phase_spans(td):
    spans = {}
    for f in td.frames:
        ph = PHASE_OF.get(f['where'])
        if ph:
            a, b = spans.get(ph, (f['t'], f['t']))
            spans[ph] = (min(a, f['t']), max(b, f['t']))
    if td.tof:
        spans['range'] = (min(t for t, _ in td.tof), max(t for t, _ in td.tof))
    return spans


def image_card(path, title, subtitle='', alpha=1.0):
    img = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(img)
    label(d, (90, 70), title, 46, TEXT, 'b')
    if subtitle:
        label(d, (90, 135), subtitle, 24, MUTED)
    fig = Image.open(path).convert('RGB')
    maxw, maxh = W - 180, H - 260
    sc = min(maxw / fig.width, maxh / fig.height)
    fig = fig.resize((int(fig.width * sc), int(fig.height * sc)), Image.LANCZOS)
    x, y = (W - fig.width) // 2, 200 + (maxh - fig.height) // 2
    d.rounded_rectangle((x - 24, y - 24, x + fig.width + 24, y + fig.height + 24), radius=20, fill=(255, 255, 255))
    img.paste(fig, (x, y))
    return _fade(img, alpha)


def table_card(scores, alpha=1.0):
    img = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(img)
    label(d, (90, 70), f'{len(scores["trials"])} trials against the tape', 46, TEXT, 'b')
    label(d, (90, 135), 'taped only after the estimates were locked · error = estimate − tape', 24, MUTED)
    cols = [('pair', 90), ('tape (mm)', 430), ('MAE (mm)', 700), ('range of errors (mm)', 950),
            ('mean signed (mm)', 1390), ('RMS error/σ', 1700)]
    for name, x in cols:
        label(d, (x, 250), name, 24, MUTED, 'b')
    names = {'d12': 'Tags 1–2', 'd13': 'Tags 1–3', 'd23': 'Tags 2–3'}
    colors = {'d12': TAGC[2], 'd13': TAGC[3], 'd23': (152, 135, 239)}
    for i, p in enumerate(('d12', 'd13', 'd23')):
        s = scores['pairs'][p]
        y = 330 + i * 110
        d.rounded_rectangle((70, y - 30, W - 70, y + 60), radius=16, fill=PANEL)
        d.rectangle((70, y - 30, 82, y + 60), fill=colors[p])
        vals = [names[p], f'{1000 * float(scores["tape"][p]):.1f}', f'{1000 * s["mae"]:.1f}',
                f'{1000 * s["min"]:+.1f} … {1000 * s["max"]:+.1f}', f'{1000 * s["mean_signed"]:+.1f}', f'{s["rms_z"]:.2f}']
        for (name, x), v in zip(cols, vals):
            label(d, (x, y), v, 34, TEXT, 'b' if name == 'pair' else 'm')
    label(d, (90, 720), 'All errors with one sign = a scale error from the range or the odometry, not noise: '
                        'the filter reconciles the two, but the range bias it cannot see stays.', 24, MUTED)
    return _fade(img, alpha)


def end_card(alpha=1.0):
    img = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(img)
    label(d, (W / 2, 470), 'Code, data and report', 56, TEXT, 'b', anchor='mm')
    label(d, (W / 2, 560), 'K11-K24 as one function, the worked example reproduced as a test, every trial replayable '
                           'from its logs', 26, MUTED, anchor='mm')
    return _fade(img, alpha)


def _fade(img, alpha):
    if alpha >= 1:
        return img
    return Image.blend(Image.new('RGB', img.size, BG), img, max(alpha, 0.0))


def fades(n, fade=10):
    return [min(1.0, (i + 1) / fade, (n - i) / fade) for i in range(n)]


# ------------------------------------------------------------------ phone footage
class Phone:
    def __init__(self, path, offset):
        self.cap = cv2.VideoCapture(str(path))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.offset = offset
        self.last = None

    def at(self, t):
        pos = (t + self.offset) * self.fps
        if pos < 0:
            return None
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(pos))
        ok, fr = self.cap.read()
        if ok:
            self.last = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        return self.last


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--trial', type=int, default=1)
    ap.add_argument('--phone')
    ap.add_argument('--phone-offset', type=float, default=0.0)
    ap.add_argument('--stills', type=float, nargs='*')
    a = ap.parse_args()
    cfg = C.load()
    folder = ROOT / 'data' / 'trials' / f'trial_{a.trial:02d}'
    td = TrialData(folder, cfg)
    phone = Phone(a.phone, a.phone_offset) if a.phone else None
    out_dir = RESULTS / 'video'
    out_dir.mkdir(parents=True, exist_ok=True)

    if a.stills is not None:
        for t in a.stills:
            trial_frame(td, t, (phone.at(t),) if phone else None).save(out_dir / f'still_{td.name}_{t:05.1f}.png')
        n = len(td.steps) - 1
        trial_frame(td, td.t_end, None, n).save(out_dir / f'still_{td.name}_filter.png')
        print(f'stills in {out_dir}')
        return

    out = out_dir / f'phase5_{td.name}.mp4'
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                           '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
                           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out)], stdin=subprocess.PIPE)
    n_out = 0

    def emit(img, times=1):
        nonlocal n_out
        buf = np.asarray(img, dtype=np.uint8).tobytes()
        for _ in range(times):
            ff.stdin.write(buf)
            n_out += 1

    for al in fades(int(3.5 * FPS)):
        emit(title_card(al))
    for al in fades(int(5 * FPS)):
        emit(setup_card(td, al))
    t = 0.0
    while t <= td.t_end:                                   # the trial in real time
        emit(trial_frame(td, t, (phone.at(t),) if phone else None))
        t += 1.0 / FPS
    n = len(td.steps) - 1                                  # the filter: ~6 s whatever the number of readings
    frames_filter = int(6 * FPS)
    for i in range(frames_filter + 1):
        emit(trial_frame(td, td.t_end, None, int(round(i * n / frames_filter))))
    emit(trial_frame(td, td.t_end, None, n), int(2 * FPS))
    figs = RESULTS / 'figures'
    if (figs / 'fig_map.png').exists():
        for al in fades(int(7 * FPS)):
            emit(image_card(figs / 'fig_map.png', 'The map', 'every trial, 95 % ellipses (K29)', al))
    scores = RESULTS / 'summary.json'
    if scores.exists():
        sc = json.loads(scores.read_text())
        for al in fades(int(6 * FPS)):
            emit(table_card(sc, al))
        if (figs / 'fig_errors.png').exists():
            for al in fades(int(5 * FPS)):
                emit(image_card(figs / 'fig_errors.png', 'Signed errors', 'estimate − tape, bars ±2σ', al))
    for al in fades(int(3 * FPS)):
        emit(end_card(al))
    ff.stdin.close()
    ff.wait()
    print(f'{out}  ({n_out / FPS:.1f} s, {W}x{H} @ {FPS} fps)')


if __name__ == '__main__':
    sys.exit(main())
