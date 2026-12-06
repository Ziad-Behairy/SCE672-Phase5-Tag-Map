#!/usr/bin/env python3
"""Simulated RoboMaster EP for Phase 5: stands in for the robomaster_ros driver, nothing else changes.

Same topics as the driver: subscribes cmd_vel, publishes odom (nav_msgs/Odometry), camera/image_color (1280x720
bgr8) and range_0 (sensor_msgs/Range). The real tag_detector and map_node run against it unchanged.
Adapted from the Phase 4 simulator (chassis lag, odometry scale/gyro errors and glitches, camera noise, blur, latency).

The scene (numbers in sim/world.yaml; per-run randomness from --seed):
  board     one flat matt board centred on Tag 1, at depth D from the camera at the start, a little off square
  tags      tag36h11 IDs 1, 2, 3 (OpenCV's dictionary), rendered in perspective from the TRUE pose
  ToF       range to the board along the robot axis from the sensor face, with a scale error, an offset and noise
Scenes for the calibration steps:
  --start-x X           robot placed X m further forward (N3 at halfway: X = D/2; N6: board at chosen distances)
  --single-tag F L      no board: only Tag 1, F m ahead of the chassis front, L m left (check_alpha.py)
On exit (SIGINT) the TRUE state is written to --truth-out (what a perfect tape would read).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, Range

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'src' / 'rm_tag_map'))
from rm_tag_map.detect import marker_image  # noqa: E402  (the same dictionary as the detector)
FRONT = 0.160                                                  # robot centre -> chassis front edge


class Scene:
    """Planar rectangles (board, white margins, markers) in the world, rendered through the pinhole camera."""

    def __init__(self, w, rng, single_tag=None):
        cam, lay, rob = w['camera'], w['layout'], w['robot']
        self.c, self.rng = cam, rng
        self.W, self.H = int(cam['width']), int(cam['height'])
        self.cam_h = rob['cam_height']
        self.items = []                                       # (image, centre xyz, right unit, half w, half h)
        white = np.full((8, 8), 238, np.uint8)
        s = lay['tag_size']
        if single_tag is not None:
            fwd, left = single_tag
            x = FRONT + fwd
            right = np.array([0.0, -1.0, 0.0])               # facing the robot
            c = np.array([x, left, self.cam_h])
            self.items.append((white, c, right, 0.75 * s, 0.75 * s))
            self.items.append((marker_image(1, 240), c, right, s / 2, s / 2))
            self.tags = {1: c}
        else:
            yaw = math.radians(lay['board_yaw_deg'])
            right = np.array([-math.sin(yaw), -math.cos(yaw), 0.0])   # viewer's right, the board turned by yaw
            along = -right                                            # +y direction along the board
            x0 = rob['cam_offset'] + lay['D']                         # Tag 1: depth D from the camera at the start
            c1 = np.array([x0, 0.0, lay['tag_height']])
            self.board = (c1, along)
            board = np.full((32, 64), 225, np.uint8)
            self.items.append((board, c1 + along * 0.075 + np.array([0, 0, 0.0]), right, lay['board_width'] / 2,
                               lay['board_height'] / 2))
            self.tags = {}
            for k, y in ((1, 0.0), (2, lay['y2']), (3, lay['y3'])):
                c = c1 + along * y
                self.tags[k] = c
                self.items.append((marker_image(k, 240), c, right, s / 2, s / 2))
        yy = np.linspace(0, 1, self.H)[:, None]
        bg = (150 - 40 * yy) * np.ones((1, self.W))
        bg[int(self.H * 0.60):, :] = 95
        for _ in range(12):
            x0, y0 = rng.integers(0, self.W - 200), rng.integers(0, int(self.H * 0.55))
            bg[y0:y0 + rng.integers(40, 200), x0:x0 + rng.integers(40, 300)] += rng.normal(0, 18)
        self.bg = cv2.GaussianBlur(np.clip(bg, 0, 255).astype(np.uint8), (0, 0), 3)

    def project(self, pose, cam_offset, pts):
        x, y, th = pose
        c = np.array([x + cam_offset * math.cos(th), y + cam_offset * math.sin(th), self.cam_h])
        f, l = np.array([math.cos(th), math.sin(th), 0.0]), np.array([-math.sin(th), math.cos(th), 0.0])
        out = []
        for p in pts:
            r = p - c
            Z = r @ f
            if Z < 0.05:
                return None
            out.append((self.c['u0'] + self.c['alpha'] * (-(r @ l)) / Z, self.c['v0'] + self.c['alpha'] * (-r[2]) / Z))
        return np.float32(out)

    def paste(self, img, src, dst):
        h, w = src.shape
        M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), dst)
        warped = cv2.warpPerspective(src, M, (self.W, self.H), flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (self.W, self.H), flags=cv2.INTER_LINEAR)
        m = mask.astype(np.float32) / 255
        return (img * (1 - m) + warped * m).astype(np.uint8)

    def render(self, pose, cam_offset, speed):
        img = self.bg.copy()
        up = np.array([0.0, 0.0, 1.0])
        for src, c, right, hw, hh in self.items:
            a, b = right * hw, up * hh
            dst = self.project(pose, cam_offset, [c - a + b, c + a + b, c + a - b, c - a - b])
            if dst is not None and np.all(np.abs(dst) < 1e5):
                img = self.paste(img, src, dst)
        L = int(round(self.c['blur_px_per_mps'] * abs(speed)))
        if L >= 2:
            img = cv2.filter2D(img, -1, np.ones((1, L), np.float32) / L)
        img = np.clip(img + self.rng.normal(0, self.c['pixel_noise'], img.shape), 0, 255).astype(np.uint8)
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    def board_range(self, pose, sensor_offset):
        """Distance from the sensor face along the robot axis to the board plane (inf if no board)."""
        if not hasattr(self, 'board'):
            return math.inf
        c1, along = self.board
        x, y, th = pose
        p = np.array([x + sensor_offset * math.cos(th), y + sensor_offset * math.sin(th)])
        d = np.array([math.cos(th), math.sin(th)])
        n = np.array([along[1], -along[0]])                    # board normal (2D)
        den = d @ n
        if abs(den) < 1e-6:
            return math.inf
        t = ((c1[:2] - p) @ n) / den
        return t if t > 0 else math.inf


class SimRobot(Node):

    def __init__(self, a):
        super().__init__('robomaster_sim')
        w = yaml.safe_load(Path(a.world).read_text())
        rng = np.random.default_rng(a.seed)
        self.w, self.rng = w, rng
        od, ch, pl = w['odometry'], w['chassis'], w['placement']
        self.cam_offset = w['robot']['cam_offset']
        self.tof_offset = self.cam_offset + w['robot']['tof_dx']
        if a.single_tag:
            self.pose = np.zeros(3)
        else:
            self.pose = np.array([a.start_x + rng.normal(0, pl['sigma_xy']), rng.normal(0, pl['sigma_xy']),
                                  rng.normal(0, pl['sigma_theta'])])
        self.start = self.pose.copy()
        self.scene = Scene(w, rng, a.single_tag)
        self.scale = od['scale_day'] + rng.normal(0, od['scale_sigma'])
        self.gyro_bias = rng.normal(0, od['gyro_bias_sigma'])
        self.yaw_dist = rng.normal(0, ch['yaw_disturb_sigma'])
        self.glitch_at = rng.uniform(0.2, 1.0) if rng.random() < od['glitch_prob'] else None
        self.tau = ch['tau']
        self.odom = np.array(od['start_pose'], float)
        self.v = self.wz = 0.0
        self.cmd, self.cmd_time = (0.0, 0.0), -1e9
        self.travel = 0.0
        self.t = 0.0
        self.pending = None
        self.odom_pub = self.create_publisher(Odometry, 'odom', 10)
        self.img_pub = self.create_publisher(Image, 'camera/image_color', qos_profile_sensor_data)
        self.tof_pub = self.create_publisher(Range, 'range_0', qos_profile_sensor_data)
        self.create_subscription(Twist, 'cmd_vel', self.on_cmd, 10)
        self.last_phys = None
        self.last_odom_pub = -1e9
        self.create_timer(0.01, self.physics)
        self.create_timer(1.0 / od['rate'], self.publish_odom)
        self.create_timer(1.0 / w['camera']['fps'], self.publish_image)
        self.create_timer(1.0 / w['tof']['rate'], self.publish_tof)
        self.truth = dict(seed=a.seed, start=[float(v) for v in self.start], odom_scale_error=float(self.scale),
                          gyro_bias=float(self.gyro_bias), yaw_disturbance=float(self.yaw_dist),
                          glitch_at_m=self.glitch_at, tags={k: [float(v) for v in c] for k, c in self.scene.tags.items()},
                          tof_true_start=float(self.scene.board_range(self.pose, self.tof_offset)))
        self.get_logger().info(f'sim robot seed {a.seed}: start ({self.start[0]:+.3f}, {self.start[1]*1000:+.1f} mm, '
                               f'{math.degrees(self.start[2]):+.2f} deg), odometry scale {self.scale*100:+.2f} %')

    def on_cmd(self, m):
        self.cmd = (-m.linear.x, m.angular.z)                # camera-forward = driver -x (drive_sign -1)
        self.cmd_time = self.t

    def physics(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        dt = min(max(now - self.last_phys, 0.0), 0.1) if self.last_phys is not None else 0.0
        self.last_phys = now
        if dt <= 0.0:
            return
        self.t += dt
        v_cmd, w_cmd = self.cmd if self.t - self.cmd_time < 0.6 else (0.0, 0.0)
        k = dt / self.tau
        self.v += k * (v_cmd - self.v)
        self.wz += k * (w_cmd - self.wz)
        w_true = self.wz + self.yaw_dist * min(abs(self.v) / 0.15, 1.0)
        x, y, th = self.pose
        ds, dth = self.v * dt, w_true * dt
        self.pose = np.array([x + ds * math.cos(th), y + ds * math.sin(th), th + dth])
        self.travel += abs(ds)
        ds_o, dth_o = ds * (1 + self.scale), dth + self.gyro_bias * dt
        ox, oy, oyaw = self.odom
        self.odom = np.array([ox - ds_o * math.cos(oyaw), oy - ds_o * math.sin(oyaw), oyaw + dth_o])

    def publish_odom(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self.last_odom_pub < 0.7 / self.w['odometry']['rate']:
            return
        self.last_odom_pub = now
        m = Odometry()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id, m.child_frame_id = 'odom', 'base_link'
        n = self.w['odometry']['noise_m']
        x, y = self.odom[0] + self.rng.normal(0, n), self.odom[1] + self.rng.normal(0, n)
        if self.glitch_at is not None and self.travel >= self.glitch_at:
            x += self.w['odometry']['glitch_jump']
            self.glitch_at = None
            self.get_logger().warn('odometry pose glitch injected')
        m.pose.pose.position.x, m.pose.pose.position.y = float(x), float(y)
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(self.odom[2] / 2), math.cos(self.odom[2] / 2)
        m.twist.twist.linear.x = float(-self.v)
        m.twist.twist.angular.z = float(self.wz)
        self.odom_pub.publish(m)

    def publish_image(self):
        stamp = self.get_clock().now().to_msg()
        frame = self.scene.render(self.pose, self.cam_offset, self.v)
        if self.pending is not None:
            img, st = self.pending
            m = Image()
            m.header.stamp, m.header.frame_id = st, 'camera'
            m.height, m.width, m.encoding, m.step = img.shape[0], img.shape[1], 'bgr8', img.shape[1] * 3
            m.data = img.tobytes()
            self.img_pub.publish(m)
        self.pending = (frame, stamp)

    def publish_tof(self):
        t = self.w['tof']
        true = self.scene.board_range(self.pose, self.tof_offset)
        r = 0.0 if not math.isfinite(true) or true > 10 else \
            true * (1 + t['scale']) + t['offset'] + self.rng.normal(0, t['noise'])
        m = Range()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = 'tof_0'
        m.radiation_type, m.field_of_view, m.min_range, m.max_range = Range.INFRARED, math.radians(20), 0.1, 10.0
        m.range = float(r)
        self.tof_pub.publish(m)

    def write_truth(self, path):
        x, y, th = self.pose
        self.truth.update(final=dict(x=float(x), y=float(y), theta=float(th)), sim_time=self.t,
                          travelled_x=float(x - self.start[0]),
                          tof_true_now=float(self.scene.board_range(self.pose, self.tof_offset)))
        Path(path).write_text(json.dumps(self.truth, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--world', default=str(HERE / 'world.yaml'))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--truth-out', required=True)
    ap.add_argument('--start-x', type=float, default=0.0)
    ap.add_argument('--single-tag', type=float, nargs=2, metavar=('FRONT', 'LEFT'))
    a = ap.parse_args()
    rclpy.init()
    node = SimRobot(a)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.write_truth(a.truth_out)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
