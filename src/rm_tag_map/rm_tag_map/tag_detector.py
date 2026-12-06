"""Camera side of Phase 5: the bearings of Tags 1, 2, 3 in one picture, from their image columns only.

Every processed frame is published on tags/bearings (std_msgs/Float64MultiArray), found or not:

    [image_stamp_s, u1, u2, u3, beta1, beta2, beta3, margin1, margin2, margin3]      NaN for a tag not found

beta = atan((u0 - u) / alpha), + = tag LEFT of the image centre (same as +y). alpha, u0 and the tag IDs come from the
repo's config (params.yaml + calibration.yaml). The relative bearings z = beta_i - beta_1 are formed downstream,
angles subtracted, never columns (sheet N2).

Only the newest frame is processed; if the images stop for 2 s (Wi-Fi reconnect) the subscription is recreated.
save_frames_dir: every processed frame, annotated, saved as <stamp_ns>.jpg (960x540) for scripts/make_video.py.
"""
import math
import os

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Float64MultiArray

from rm_tag_map.core import find_repo_root, import_kf_tags
from rm_tag_map.detect import TagFinder, bearing

NAN = float('nan')
COLORS = {1: (224, 125, 37), 2: (48, 114, 244), 3: (148, 184, 0)}    # BGR: Tag 1 blue, Tag 2 orange, Tag 3 aqua
                                                                      # (same as the figures and the video)


class ThreeTagDetector(Node):

    def __init__(self):
        super().__init__('tag_detector')
        root = find_repo_root(self.declare_parameter('repo_root', '').value)
        kf_tags = import_kf_tags(root)
        cfg = kf_tags.config.load(root)
        det, cam = cfg['detector'], cfg['camera']
        self.ids = [int(i) for i in cfg['tags']['ids']]
        self.alpha, self.u0 = float(cam['alpha']), float(cam['u0'])
        self.image_topic = det.get('image_topic', 'camera/image_color')
        self.finder = TagFinder(self.ids, det['quad_decimate'], det['min_decision_margin'])
        self.save_dir = os.path.expanduser(self.declare_parameter('save_frames_dir', '').value)
        if self.save_dir:
            os.makedirs(self.save_dir, exist_ok=True)

        self.bridge = CvBridge()
        self.latest_image = None
        self.n_frames = self.n_all = 0
        self.n_each = {i: 0 for i in self.ids}
        self.image_sub = None
        self.subscribe_camera()
        self.last_image_time = self.get_clock().now()
        self.pub = self.create_publisher(Float64MultiArray, 'tags/bearings', 20)
        self.debug_pub = self.create_publisher(Image, 'tags/debug_image', 1)
        self.create_timer(1.0 / float(det['rate']), self.process)
        self.create_timer(1.0, self.image_watchdog)
        self.create_timer(5.0, self.report)
        self.get_logger().info(
            f'Tags {self.ids} ({self.finder.backend} detector) on {self.image_topic}: '
            f'beta = atan(({self.u0:.1f} - u)/{self.alpha:.1f})'
            + (f', saving frames to {self.save_dir}' if self.save_dir else ''))

    def subscribe_camera(self):
        if self.image_sub is not None:
            self.destroy_subscription(self.image_sub)
        self.image_sub = self.create_subscription(Image, self.image_topic, self.on_image, qos_profile_sensor_data)

    def image_watchdog(self):
        silent = (self.get_clock().now() - self.last_image_time).nanoseconds * 1e-9
        if silent > 2.0:
            self.get_logger().warn(f'No camera image for {silent:.1f} s: re-subscribing')
            self.subscribe_camera()
            self.last_image_time = self.get_clock().now()

    def on_image(self, msg):
        self.latest_image = msg
        self.last_image_time = self.get_clock().now()

    def process(self):
        msg, self.latest_image = self.latest_image, None
        if msg is None:
            return
        self.n_frames += 1
        gray = self.bridge.imgmsg_to_cv2(msg, 'mono8')
        found = self.finder.find(gray)
        u = [found[i][0] if i in found else NAN for i in self.ids]
        b = [bearing(x, self.alpha, self.u0) if math.isfinite(x) else NAN for x in u]
        m = [found[i][2] if i in found else NAN for i in self.ids]
        for i in found:
            self.n_each[i] += 1
        if len(found) == 3:
            self.n_all += 1
        stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        self.pub.publish(Float64MultiArray(data=[stamp, *u, *b, *m]))
        if self.debug_pub.get_subscription_count() > 0 or self.save_dir:
            self.annotate(msg, found, b)

    def annotate(self, msg, found, b):
        img = self.bridge.imgmsg_to_cv2(msg, 'bgr8').copy()
        h, w = img.shape[:2]
        cv2.line(img, (int(round(self.u0)), 0), (int(round(self.u0)), h), (235, 235, 235), 1, cv2.LINE_AA)
        for k, tag_id in enumerate(self.ids, start=1):
            if tag_id not in found:
                continue
            u, v, _, corners = found[tag_id]
            col = COLORS[k]
            cv2.polylines(img, [np.asarray(corners, np.int32)], True, col, 3, cv2.LINE_AA)
            cv2.line(img, (int(u), 0), (int(u), h), col, 1, cv2.LINE_AA)
            q = np.asarray(corners)
            # Tag 1 labelled below its box, Tags 2 and 3 above: at the start the tags are close in the picture
            y = int(q[:, 1].max()) + 30 if k == 1 else max(int(q[:, 1].min()) - 14, 60)
            text = f'Tag {k}  {math.degrees(b[k - 1]):+.2f} deg'
            tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)[0][0]
            x = int(u) - tw // 2 + (0 if k == 1 else (-tw // 2 if k == 2 else tw // 2))
            cv2.putText(img, text, (min(max(x, 4), w - tw - 4), y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2,
                        cv2.LINE_AA)
        if math.isfinite(b[0]):
            parts = [f'z{k} = {math.degrees(b[k - 1] - b[0]):+.2f} deg' for k in (2, 3) if math.isfinite(b[k - 1])]
            cv2.rectangle(img, (0, 0), (w, 44), (20, 20, 20), -1)
            cv2.putText(img, '   '.join(['relative bearings'] + parts), (16, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (240, 240, 240), 2, cv2.LINE_AA)
        if self.debug_pub.get_subscription_count() > 0:
            out = self.bridge.cv2_to_imgmsg(img, 'bgr8')
            out.header = msg.header
            self.debug_pub.publish(out)
        if self.save_dir:
            stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
            small = cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(self.save_dir, f'{stamp_ns}.jpg'), small, [cv2.IMWRITE_JPEG_QUALITY, 88])

    def report(self):
        each = ', '.join(f'tag {i}: {n}' for i, n in self.n_each.items())
        self.get_logger().info(f'{self.n_frames / 5.0:.1f} frames/s, all three in {self.n_all}/{self.n_frames} '
                               f'({each})')
        self.n_frames = self.n_all = 0
        self.n_each = {i: 0 for i in self.ids}


def main():
    rclpy.init()
    node = ThreeTagDetector()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):     # Ctrl+C or the launch shutting down
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
