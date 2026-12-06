#!/usr/bin/env python3
"""Sign check before trial 1 (sends NO commands: you move the robot by hand). Driver + tag_detector (rm_tag_map) running:

    python3 scripts/sign_check.py

It sums the odometry increments exactly as the drive node does (same code, same signs from params.yaml) and shows
the latest bearing. Do, one at a time:
    1. push the robot ~10 cm toward the camera side (forward)   -> sum ds must read about +0.10 m
    2. turn it by hand ~20 deg to the LEFT (counter-clockwise)  -> sum dtheta must read about +0.35 rad
    3. hold Tag 1 LEFT of the camera's view                    -> beta must be > 0 (u < u0)
Press Enter in this terminal to zero the sums between checks; Ctrl+C to finish.
Wrong sign in 1: set drive.odom_v_sign to the opposite in config/params.yaml (and re-check). Wrong sign in 2:
drive.odom_w_sign. Wrong sign in 3: something is mirrored in the image (should not happen: tell Claude).
"""
import argparse
import math
import select
import sys
import time

from p5common import ROOT, C

sys.path.insert(0, str(ROOT / 'src' / 'rm_tag_map'))
from rm_tag_map.core import OdomIncrements, stamp_to_sec, yaw_from_quaternion  # noqa: E402


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    try:
        import rclpy
        from nav_msgs.msg import Odometry
        from std_msgs.msg import Float64MultiArray
    except ImportError:
        raise SystemExit('ROS 2 not found: source /opt/ros/jazzy/setup.bash && source ~/ros2_ws/install/setup.bash')
    drive = C.load()['drive']
    odo = OdomIncrements.from_params(drive)
    sums = {'ds': 0.0, 'dth': 0.0}
    tag = {'u': None, 'beta': None, 't': 0.0}

    def on_odom(m):
        p = m.pose.pose
        inc = odo.update(stamp_to_sec(m.header.stamp), p.position.x, p.position.y, yaw_from_quaternion(p.orientation))
        if inc:
            sums['ds'] += inc[0]
            sums['dth'] += inc[1]

    def on_tag(m):                                   # tags/bearings: [stamp, u1, u2, u3, b1, b2, b3, ...]
        if math.isfinite(m.data[1]):
            tag.update(u=float(m.data[1]), beta=float(m.data[4]), t=time.time())

    rclpy.init()
    node = rclpy.create_node('phase5_sign_check')
    node.create_subscription(Odometry, 'odom', on_odom, 50)
    node.create_subscription(Float64MultiArray, 'tags/bearings', on_tag, 10)
    print(f'signs from params.yaml: odom_v_sign {drive["odom_v_sign"]:+.0f}, odom_w_sign {drive["odom_w_sign"]:+.0f}. '
          'Enter = zero the sums.\n')
    last = 0.0
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            if select.select([sys.stdin], [], [], 0)[0]:
                sys.stdin.readline()
                sums.update(ds=0.0, dth=0.0)
                print('\n-- zeroed --')
            if time.time() - last > 0.25:
                last = time.time()
                fresh = time.time() - tag['t'] < 1.0
                tg = (f"u {tag['u']:6.1f} px  beta {math.degrees(tag['beta']):+6.2f} deg "
                      f"{'(LEFT, +)' if tag['beta'] > 0 else '(RIGHT, -)'}") if fresh else 'Tag 1: not seen'
                print(f"\rsum ds {sums['ds']:+.3f} m   sum dtheta {sums['dth']:+.3f} rad "
                      f"({math.degrees(sums['dth']):+5.1f} deg)   glitches {odo.glitches}   |  {tg}      ",
                      end='', flush=True)
    except KeyboardInterrupt:
        print('\n\nNEXT:\n  python3 scripts/check_alpha.py --front 1.30 --left 0.60   (docs/RUN_ON_ROBOT.md step 3)')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
