"""Stage A of the Phase 5 film: the 3D shots, rendered with the real RoboMaster EP model (DJI meshes from
robomaster_description, the same URDF and saved arm pose as Phases 3 and 4).

Every shot is a list of frames {robot s, camera eye/target}; each frame is written as <cache>/<shot>/NNNNN.jpg with
the robot-only mask (NNNNN_m.png) and its projection matrix (proj.json), so stage B (scripts/make_film.py, cairo)
can draw rays, beams, dimensions and ellipses ON the 3D floor and keep the robot in front of the floor drawings.

Runs in the Phase 3 video venv (pyrender + EGL):
    env -u PYTHONPATH ~/phase3_video_venv/bin/python video_tools/film3d.py --shots shots.json --out cache/
"""
import argparse
import json
import math
import os
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')

import cv2                 # noqa: E402
import numpy as np         # noqa: E402
import pyrender            # noqa: E402
import trimesh             # noqa: E402
import yourdfpy            # noqa: E402
from PIL import Image      # noqa: E402

HERE = Path(__file__).resolve().parent


def description_dir():
    for c in (os.environ.get('ROBOMASTER_DESCRIPTION'), '~/ros2_ws/src/robomaster_ros/robomaster_description'):
        if c and (Path(c).expanduser() / 'meshes').is_dir():
            return Path(c).expanduser()
    raise FileNotFoundError('robomaster_description meshes not found')


def look_at(eye, target, up=(0, 0, 1)):
    eye, target, up = map(np.asarray, (eye, target, up))
    z = eye - target
    z = z / np.linalg.norm(z)
    x = np.cross(up, z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, eye
    return T


def pose2d(x, y, th, z=0.0):
    T = np.eye(4)
    c, s = math.cos(th), math.sin(th)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = [x, y, z]
    return T


def textured_quad(corners, rgb):
    verts = np.asarray(corners, float)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    vis = trimesh.visual.TextureVisuals(uv=uv, image=Image.fromarray(rgb))
    return trimesh.Trimesh(vertices=verts, faces=faces, visual=vis, process=False)


def floor_texture(x0, x1, y0, y1, ppm=260):
    w, h = int((x1 - x0) * ppm), int((y1 - y0) * ppm)
    img = np.full((h, w, 3), (17, 22, 30), np.uint8)
    for gx in np.arange(math.ceil(x0 * 10) / 10, x1, 0.1):
        u = int((gx - x0) * ppm)
        major = abs(gx * 2 - round(gx * 2)) < 1e-6
        cv2.line(img, (u, 0), (u, h), (40, 52, 68) if major else (26, 33, 44), 3 if major else 1, cv2.LINE_AA)
    for gy in np.arange(math.ceil(y0 * 10) / 10, y1, 0.1):
        v = int((y1 - gy) * ppm)
        major = abs(gy * 2 - round(gy * 2)) < 1e-6
        cv2.line(img, (0, v), (w, v), (40, 52, 68) if major else (26, 33, 44), 3 if major else 1, cv2.LINE_AA)
    # soft vignette toward the edges so the floor fades into the background
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.minimum.reduce([xx / w, 1 - xx / w, yy / h, 1 - yy / h])
    fade = np.clip(d / 0.18, 0, 1)[..., None]
    bg = np.array((9, 12, 17), float)
    return (img * fade + bg * (1 - fade)).astype(np.uint8)


class P5Scene:
    """World frame of the trial: origin = the camera at the start, +x through Tag 1, +y left, z up."""

    def __init__(self, w, h, D, ys, tag_z=0.13, yfov=40.0):
        self.w, self.h = w, h
        desc = description_dir()
        urdf = yourdfpy.URDF.load(str(HERE / 'robomaster_ep.urdf'),
                                  filename_handler=lambda fname, **_: str(desc / fname.replace('package://robomaster_description/', '')),
                                  build_scene_graph=True, load_meshes=True)
        joints = json.loads((HERE / 'ep_joint_states_saved_arm_pose.json').read_text())
        urdf.update_cfg({k: v for k, v in joints.items() if k in urdf.actuated_joint_names})
        cam = urdf.get_transform('camera_optical_link', 'base_link')[:3, 3].copy()
        # the URDF's camera_optical_link sits behind base_link, but on the real EP Core the arm and the camera
        # face the direction of travel: keep the model as it is (arm forward = +x)
        self.flip = 0.0
        self.cam_dx = 0.04                      # camera ~4 cm ahead of the chassis centre: lens 0.120 m behind
                                                # the bumper, chassis 0.32 m long (taped)
        self.cam_z = float(cam[2])
        self.scene = pyrender.Scene(bg_color=[0.035, 0.047, 0.067, 1.0], ambient_light=[0.42, 0.43, 0.46])
        self.robot = pyrender.Node(name='robot', matrix=np.eye(4))
        self.scene.add_node(self.robot)
        for geom in urdf.scene.dump(concatenate=False):
            if 'collision' in str(getattr(geom, 'metadata', {}).get('name', '')):
                continue
            try:
                m = pyrender.Mesh.from_trimesh(geom, smooth=False)
            except Exception:
                geom.visual = trimesh.visual.ColorVisuals(geom, face_colors=[60, 64, 70, 255])
                m = pyrender.Mesh.from_trimesh(geom, smooth=False)
            self.scene.add(m, parent_node=self.robot)
        self.static = []
        fx0, fx1, fy0, fy1 = -1.2, D + 0.9, -1.3, 1.3
        self.static.append(self.scene.add(pyrender.Mesh.from_trimesh(textured_quad(
            [(fx0, fy0, 0), (fx1, fy0, 0), (fx1, fy1, 0), (fx0, fy1, 0)], floor_texture(fx0, fx1, fy0, fy1)),
            smooth=False)))
        # the three tags on white cartons standing on the floor, faces on the tag line x = D
        for k, y in ys.items():
            mk = cv2.imread(str(HERE / f'tag{k}.png'), cv2.IMREAD_GRAYSCALE)
            mk = cv2.resize(mk, (200, 200), interpolation=cv2.INTER_NEAREST)
            card = cv2.copyMakeBorder(mk, 22, 22, 22, 22, cv2.BORDER_CONSTANT, value=246)
            card = cv2.cvtColor(np.ascontiguousarray(card[::-1]), cv2.COLOR_GRAY2RGB)
            half = 0.20 * 244 / 200 / 2
            box = trimesh.creation.box(extents=(0.20, 2 * half + 0.03, tag_z + half + 0.02))
            box.apply_translation((D + 0.10 + 0.002, y, (tag_z + half + 0.02) / 2))
            box.visual = trimesh.visual.ColorVisuals(box, face_colors=[214, 216, 220, 255])
            self.static.append(self.scene.add(pyrender.Mesh.from_trimesh(box, smooth=False)))
            c = np.array([D, y, tag_z])
            r = np.array([0, -half, 0])        # viewer's right when looking at the tag from the robot (-y)
            u = np.array([0, 0, half])
            self.static.append(self.scene.add(pyrender.Mesh.from_trimesh(textured_quad(
                [c - r - u, c + r - u, c + r + u, c - r + u][::1], card), smooth=False)))
        camera = pyrender.PerspectiveCamera(yfov=math.radians(yfov), aspectRatio=w / h)
        self.cam_node = self.scene.add(camera, pose=np.eye(4))
        self.P = camera.get_projection_matrix(w, h)
        self.scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=3.0),
                       pose=look_at((-0.6, -1.4, 2.2), (0.9, 0, 0)))
        self.scene.add(pyrender.DirectionalLight(color=[0.85, 0.9, 1.0], intensity=1.3),
                       pose=look_at((2.6, 1.6, 1.6), (0.9, 0, 0)))
        self.renderer = pyrender.OffscreenRenderer(w, h)

    def render(self, s, eye, target):
        self.scene.set_pose(self.robot, pose2d(s - self.cam_dx, 0.0, self.flip))
        pose = look_at(eye, target)
        self.scene.set_pose(self.cam_node, pose)
        color, _ = self.renderer.render(self.scene)
        for n in self.static:
            n.mesh.is_visible = False
        depth = self.renderer.render(self.scene, flags=pyrender.RenderFlags.DEPTH_ONLY)
        for n in self.static:
            n.mesh.is_visible = True
        M = self.P @ np.linalg.inv(pose)
        return np.ascontiguousarray(color[:, :, :3]), depth > 0, M


SC = None


def _init(spec):
    global SC
    SC = P5Scene(spec['w'], spec['h'], spec['D'], {int(k): v for k, v in spec['ys'].items()}, spec.get('tag_z', 0.13))


def _render(job):
    out, i, fr = job
    img, mask, M = SC.render(fr['s'], fr['eye'], fr['target'])
    cv2.imwrite(str(out / f'{i:05d}.jpg'), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(out / f'{i:05d}_m.png'), (mask * 255).astype(np.uint8))
    return i, M.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shots', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=14)
    ap.add_argument('--only')
    a = ap.parse_args()
    spec = json.loads(Path(a.shots).read_text())
    ctx = get_context('spawn')                      # EGL contexts do not survive fork
    for name, frames in spec['shots'].items():
        if a.only and name not in a.only.split(','):
            continue
        out = Path(a.out) / name
        out.mkdir(parents=True, exist_ok=True)
        with ctx.Pool(a.jobs, initializer=_init, initargs=(spec,)) as pool:
            res = dict(pool.imap_unordered(_render, [(out, i, f) for i, f in enumerate(frames)], chunksize=2))
        (out / 'proj.json').write_text(json.dumps(dict(w=spec['w'], h=spec['h'],
                                                       M=[res[i] for i in range(len(frames))])))
        print(f'{name}: {len(frames)} frames', flush=True)


if __name__ == '__main__':
    main()
