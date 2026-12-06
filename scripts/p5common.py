"""Shared helpers for the Phase 5 scripts: paths, config, and (only when asked) ROS 2 listeners.
Importing this file does not need ROS; rclpy is imported inside the listeners."""
import csv
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kf_tags import config as C  # noqa: E402,F401

CALIB_DIR = ROOT / 'data' / 'calibration'
TRIALS_DIR = ROOT / 'data' / 'trials'
RESULTS = ROOT / 'results'
NAN = float('nan')


def now_str():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def next_step(*commands):
    print('\nNEXT:')
    for c in commands:
        print(f'  {c}')


def std(values):
    m = sum(values) / len(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / max(len(values) - 1, 1))


def append_csv(path, columns, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, 'a', newline='') as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(columns)
        w.writerows(rows)


def read_csv(path):
    with open(path, newline='') as fh:
        return list(csv.DictReader(fh))


def _ros():
    try:
        import rclpy
        return rclpy
    except ImportError:
        raise SystemExit('ROS 2 not found: run   source /opt/ros/jazzy/setup.bash && source ~/ros2_ws/install/setup.bash')


def _listen(node_name, msg_type, topic, convert, n, timeout, qos=50, done=None):
    rclpy = _ros()
    rclpy.init()
    node = rclpy.create_node(node_name)
    got = []
    node.create_subscription(msg_type, topic, lambda m: got.append(convert(m)), qos)
    t0, last = time.time(), -1
    try:
        while time.time() - t0 < timeout:
            if (done or (lambda g: len(g) >= n))(got):
                break
            rclpy.spin_once(node, timeout_sec=0.1)
            k = sum(1 for g in got if g is not None)
            if k // 25 != last:
                last = k // 25
                print(f'  {k}/{n} ({time.time() - t0:.0f} s)', flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return got


def collect_frames(n, timeout=90.0, need=(1, 2, 3)):
    """tags/bearings until n frames show every tag in `need` (1-based tag numbers). Returns all frames as
    (t, stamp, [u1,u2,u3], [b1,b2,b3]); the caller keeps the complete ones."""
    from std_msgs.msg import Float64MultiArray

    def conv(m):
        d = list(m.data)
        return (time.time(), d[0], d[1:4], d[4:7])

    def ok(f):
        return all(math.isfinite(f[2][k - 1]) for k in need)

    frames = _listen('phase5_frames', Float64MultiArray, 'tags/bearings', conv, n, timeout,
                     done=lambda g: sum(1 for f in g if ok(f)) >= n)
    good = sum(1 for f in frames if ok(f))
    if good < n:
        print(f'WARNING: {good} of {n} frames in {timeout:.0f} s. Detector running, tags in view?\n'
              f'  ros2 run rm_tag_map tag_detector      and      ros2 topic echo /tags/bearings')
    return frames, ok


def collect_ranges(n, timeout=30.0, topic='range_0', lo=0.1, hi=4.0):
    """range_0 until n valid readings (lo <= r <= hi)."""
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Range
    got = _listen('phase5_tof', Range, topic, lambda m: float(m.range), n, timeout, qos=qos_profile_sensor_data,
                  done=lambda g: sum(1 for r in g if lo <= r <= hi) >= n)
    valid = [r for r in got if lo <= r <= hi][:n]
    if len(valid) < n:
        print(f'WARNING: {len(valid)} valid readings of {n} ({len(got)} received). Driver started with tof_0:=true?')
    return valid
