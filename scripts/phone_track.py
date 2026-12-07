#!/usr/bin/env python3
"""Track what the film draws on the hand-held phone clip, frame by frame: nothing here is a measurement.

  tags     the three AprilTags (corners, centre)                     -> outlines + the line through the centres
  tape     the yellow tape measure on the floor (a fitted line)      -> the ruler drawn over it
  anchors  floor points clicked once in one frame (start mark, the tape's mark, the board end of the tape),
           carried to every other frame by the floor's frame-to-frame homography and snapped onto the tape line

    python3 scripts/phone_track.py data/phone/phone_trial.mp4 --init-frame 75 \
        --start 215,712 --mark 250,305 --board 270,155          # pixel positions in --init-frame
Output: <clip>.track.json next to the clip.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src' / 'rm_tag_map'))
from rm_tag_map.detect import TagFinder  # noqa: E402


def read_clip(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    return frames, fps


def tape_line(img):
    """Yellow tape -> (point, unit direction) of the fitted line and its extent along the line, or None."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (22, 90, 120), (38, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(m)
    if len(xs) < 60:
        return None
    pts = np.column_stack([xs, ys]).astype(np.float32)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    d = np.array([vx, vy]) * (1 if vy > 0 else -1)                # pointing down the picture (toward the phone)
    p0 = np.array([x0, y0])
    rel = pts - p0
    off = np.abs(rel @ np.array([-d[1], d[0]]))
    keep = off < 6
    if keep.sum() < 40:
        return None
    t = rel[keep] @ d
    return dict(p=p0.tolist(), d=d.tolist(), tmin=float(np.percentile(t, 1)), tmax=float(np.percentile(t, 99)))


def floor_h(a, b, robot_mask=None):
    """Homography of the floor from grey frame a to grey frame b (features below the board, RANSAC)."""
    h, w = a.shape
    mask = np.zeros_like(a)
    mask[int(0.2 * h):, :] = 255
    p = cv2.goodFeaturesToTrack(a, 600, 0.01, 7, mask=mask)
    if p is None or len(p) < 20:
        return None
    q, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(21, 21), maxLevel=3)
    good = st.ravel() == 1
    if good.sum() < 20:
        return None
    H, inl = cv2.findHomography(p[good], q[good], cv2.RANSAC, 2.0)
    return H


def apply(H, pt):
    v = H @ np.array([pt[0], pt[1], 1.0])
    return [float(v[0] / v[2]), float(v[1] / v[2])]


def snap(pt, line):
    if line is None:
        return pt
    p, d = np.array(line['p']), np.array(line['d'])
    return (p + ((np.array(pt) - p) @ d) * d).tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('clip')
    ap.add_argument('--init-frame', type=int, default=0)
    for k in ('start', 'mark', 'board'):
        ap.add_argument(f'--{k}', help='x,y in the init frame')
    a = ap.parse_args()
    frames, fps = read_clip(a.clip)
    n = len(frames)
    grey = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    finder = TagFinder([1, 2, 3], 1.0, 20.0)

    out = []
    for i, f in enumerate(frames):
        big = cv2.resize(grey[i], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        found = finder.find(big)
        tags = {str(k): dict(c=[float(v[0]) / 2, float(v[1]) / 2], corners=(np.asarray(v[3]) / 2).tolist())
                for k, v in found.items()}
        out.append(dict(i=i, t=i / fps, tags=tags, tape=tape_line(f)))

    # floor homographies between neighbours, then the anchors forward and backward from the init frame
    Hf = [floor_h(grey[i], grey[i + 1]) for i in range(n - 1)]
    for name in ('start', 'mark', 'board'):
        val = getattr(a, name)
        if not val:
            continue
        pts = [None] * n
        pts[a.init_frame] = [float(v) for v in val.split(',')]
        for i in range(a.init_frame, n - 1):
            H = Hf[i]
            pts[i + 1] = snap(apply(H, pts[i]), out[i + 1]['tape']) if H is not None else pts[i]
        for i in range(a.init_frame, 0, -1):
            H = Hf[i - 1]
            pts[i - 1] = snap(apply(np.linalg.inv(H), pts[i]), out[i - 1]['tape']) if H is not None else pts[i]
        for i in range(n):
            out[i][name] = pts[i]
    dst = Path(a.clip).with_suffix('.track.json')
    dst.write_text(json.dumps(dict(fps=fps, size=[frames[0].shape[1], frames[0].shape[0]], frames=out)))
    seen = [sum(str(k) in o['tags'] for o in out) for k in (1, 2, 3)]
    print(f'{n} frames at {fps:.1f} fps; tags seen {seen}; tape in {sum(o["tape"] is not None for o in out)}; {dst}')


if __name__ == '__main__':
    main()
