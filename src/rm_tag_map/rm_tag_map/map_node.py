"""Phase 5 map node: one ToF range, a burst of three-tag frames, a straight drive of half the range on odometry,
a second burst at halfway, then the 4-state filter (kf_tags) on what was logged.

    WAIT         /odom, the camera (tags/bearings) and the ToF (range_0) are all running
    RANGE        `tof.burst` valid ToF readings -> r (their mean) -> D_r = r_corrected + dx -> path = D_r / 2
    START_BURST  `bursts.frames` frames showing all three tags (sheet 1, K4)
    DRIVE        straight, path on the ODOMETRY distance, heading held on the ODOMETRY yaw (the camera never steers)
    STOP/SETTLE  zero command until still, then settle_time s; the coast stays in s_o (every increment is logged)
    HALF_BURST   `bursts.frames` frames showing all three tags at halfway (sheet 2, K5)
    DONE         summary.json; the estimate (K6-K29) printed and stored as 'live_estimate'; the node exits

calib:=true (N7 travel calibration): no ToF, no bursts, drive calib_path_length, logs to data/calibration/drive_NN.

Subscribes: odom (nav_msgs/Odometry), tags/bearings (from tag_detector), range_0 (sensor_msgs/Range)
Publishes:  cmd_vel, map/state = [state index, r_mean, D_r, path_length, odom travelled, n_start, n_half]
"""
import math
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Range
from std_msgs.msg import Float64MultiArray

from rm_tag_map.core import (DONE, DRIVE, MISSION_STATES, Mission, MissionLog, OdomIncrements, archive_existing,
                             find_repo_root, import_kf_tags, stamp_to_sec, trial_dir, yaw_from_quaternion)


class MapNode(Node):

    def __init__(self):
        super().__init__('tag_map')
        self.trial = int(self.declare_parameter('trial', 0).value)
        self.calib = bool(self.declare_parameter('calib', False).value)
        self.root = find_repo_root(self.declare_parameter('repo_root', '').value)
        self.kf = import_kf_tags(self.root)
        self.cfg = self.kf.config.load(self.root)
        drive = self.cfg['drive']
        self.folder = trial_dir(self.root, self.trial, self.calib)
        old = archive_existing(self.folder)
        if old:
            self.get_logger().warn(f'{self.folder.name} existed: moved the old run to {old}')
        self.log = MissionLog(self.folder)

        self.mission = Mission(self.cfg, lambda r: self.kf.config.D_range(self.cfg, r), self.calib)
        self.odo = OdomIncrements.from_params(drive)
        self.have_odom = False
        self.last_odom_rx = None
        self.odom_stale = float(drive.get('odom_stale', 0.30))
        self.cmd_keepalive = float(drive.get('cmd_keepalive', 0.30))
        self.last_cmd, self.last_cmd_time = None, -1e9
        self.stall_pauses, self.in_stall = 0, False
        self.tof_now = None
        self.finished = False

        self.cmd_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.state_pub = self.create_publisher(Float64MultiArray, 'map/state', 10)
        self.create_subscription(Odometry, 'odom', self.on_odom, 50)
        self.create_subscription(Float64MultiArray, 'tags/bearings', self.on_tags, 50)
        self.create_subscription(Range, self.cfg['tof']['topic'], self.on_tof, qos_profile_sensor_data)

        self.t_start_unix = time.time()
        self.t0 = self.t_prev = self.now()
        self.next_print = 0.0
        self.create_timer(1.0 / float(drive['control_rate']), self.tick)
        cam = self.cfg['camera']
        kind = 'Travel calibration drive' if self.calib else 'Trial'
        self.get_logger().info(
            f'{kind} {self.trial}: alpha {cam["alpha"]:.1f} px, u0 {cam["u0"]:.1f} px, ToF dx '
            f'{self.cfg["robot"]["tof_dx"]:+.3f} m, bursts of {self.cfg["bursts"]["frames"]} frames. '
            f'Calibrated: {", ".join(self.cfg["_calibrated"]) or "nothing yet"}. Logging to {self.folder}')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def t(self):
        return self.now() - self.t0

    # ------------------------------------------------------------ sensors
    def on_odom(self, msg):
        if self.finished:
            return
        self.have_odom = True
        self.last_odom_rx = self.now()
        p = msg.pose.pose
        inc = self.odo.update(stamp_to_sec(msg.header.stamp), p.position.x, p.position.y,
                              yaw_from_quaternion(p.orientation))
        if inc is not None:
            self.log.odom(self.t(), *inc)

    def on_tags(self, msg):
        if self.finished or len(msg.data) < 10:
            return
        d = list(msg.data)
        u, b, m = d[1:4], d[4:7], d[7:10]
        all_three = all(math.isfinite(x) for x in u)
        where = self.mission.on_frame(self.now(), all_three)
        if self.calib:
            return                                            # travel calibration: the camera is not needed
        self.log.frame(self.t(), where, d[0], u, b, m)

    def on_tof(self, msg):
        r = float(msg.range)
        self.tof_now = r
        if self.finished:
            return
        before = len(self.mission.tof)
        self.mission.on_tof(r)
        if len(self.mission.tof) > before:
            self.log.tof(self.t(), r)

    # ------------------------------------------------------------ loop
    def tick(self):
        if self.finished:
            return
        now = self.now()
        dt = min(max(now - self.t_prev, 1e-3), 0.2)
        self.t_prev = now
        stalled = self.last_odom_rx is not None and now - self.last_odom_rx > self.odom_stale
        if stalled and self.mission.state == DRIVE:
            self.send(0.0, 0.0)                                # never drive blind (Phase 4, 2026-12-05)
            if not self.in_stall:
                self.in_stall, self.stall_pauses = True, self.stall_pauses + 1
                self.get_logger().warn(f'/odom stalled {now - self.last_odom_rx:.2f} s: holding still')
            return
        if self.in_stall:
            self.in_stall = False
            self.get_logger().info('/odom back: driving on')
        before = self.mission.state
        speed, turn = self.mission.update(now, dt, self.odo.travelled, self.odo.heading, self.have_odom,
                                          self.tof_now, self.odo.speed)
        self.send(speed, turn)
        m = self.mission
        if m.state != before:
            extra = ''
            if before == 'RANGE' and m.r_mean is not None:
                extra = f' (r = {m.r_mean:.4f} m, D_r = {m.D_r:.4f} m, drive {m.path_length:.4f} m on odometry)'
            if m.state == DONE:
                extra = f' ({m.reason})'
            self.get_logger().info(f'{before} -> {m.state}{extra}')
        self.state_pub.publish(Float64MultiArray(data=[float(v) for v in (
            MISSION_STATES.index(m.state), m.r_mean or math.nan, m.D_r or math.nan, m.path_length or math.nan,
            self.odo.travelled, m.frames['start'], m.frames['halfway'])]))
        t = self.t()
        if t >= self.next_print:
            print(f't={t:5.1f}s {m.state:11s} ToF {len(m.tof):3d} | frames start {m.frames["start"]:3d} '
                  f'halfway {m.frames["halfway"]:3d} | odometry {self.odo.travelled:.3f} m '
                  f'heading {math.degrees(self.odo.heading):+.2f} deg | glitches {self.odo.glitches}', flush=True)
            self.next_print += 1.0
            self.log.flush()
        if m.state == DONE:
            self.finish()

    def send(self, speed, turn, force=False):
        now = self.now()
        pair = (round(speed, 3), round(turn, 3))
        stop_now = pair == (0.0, 0.0) and self.last_cmd != (0.0, 0.0)
        if not (force or stop_now) and now - self.last_cmd_time < self.cmd_keepalive:
            return
        self.last_cmd, self.last_cmd_time = pair, now
        cmd = Twist()
        cmd.linear.x = float(self.cfg['drive']['drive_sign'] * speed)
        cmd.angular.z = float(turn)
        self.cmd_pub.publish(cmd)

    # ------------------------------------------------------------ end
    def finish(self, reason=None):
        if self.finished:
            return
        self.finished = True
        for _ in range(5):
            self.send(0.0, 0.0, force=True)
        m = self.mission
        if reason:
            m.reason, m.valid = reason, False
        drv = m.drive
        summary = {
            'trial': self.trial, 'calibration_drive': self.calib, 'valid': bool(m.valid), 'reason': m.reason,
            'r_mean': m.r_mean, 'r_std': _std(m.tof), 'n_tof': len(m.tof),
            'D_r_live': m.D_r, 'path_length': m.path_length,
            's_o': float(self.odo.travelled),                       # K3: the travel as the odometry reports it
            'heading_end_odom_deg': math.degrees(self.odo.heading),
            'drive_stop_reason': None if drv is None else drv.stop_reason,
            'n_start_frames': m.frames['start'], 'n_halfway_frames': m.frames['halfway'],
            'n_odom_increments': self.odo.n, 'n_odom_glitches': self.odo.glitches,
            'stall_pauses': self.stall_pauses,
            'drive_time_s': None if drv is None or drv.drive_started is None else self.now() - drv.drive_started,
            't_start_unix': self.t_start_unix,
            'config': {k: v for k, v in self.cfg.items() if not k.startswith('_')},
        }
        path = self.log.write_summary(summary)
        if self.calib:
            self.get_logger().info(f'Drive {self.trial} done ({m.reason}): odometry {self.odo.travelled:.4f} m. {path}')
            print('NEXT: tape the travelled distance, then answer scripts/calib_travel.py.', flush=True)
            return
        if not m.valid:
            self.get_logger().error(f'Trial {self.trial} NOT VALID ({m.reason}). Put the robot back on the start '
                                    f'marks and run trial {self.trial} again.')
            return
        try:
            res = self.kf.trial.estimate(self.folder, self.cfg).as_dict()
            summary['live_estimate'] = {k: v for k, v in res.items() if k != 'P'}
            path.write_text(__import__('json').dumps(summary, indent=2))
            print(f'\nTrial {self.trial}: r = {res["r_mean"]:.4f} m  D_r = {res["D_r"]:.4f}  s_o = {res["s_o"]:.4f}\n'
                  f'  D  = {res["D"]:.4f} +- {res["sigma_D"]:.4f} m   s = {res["s"]:.4f} m   '
                  f'(bearings moved D by {res["dD"]*1000:+.1f} mm, s by {res["ds"]*1000:+.1f} mm)\n'
                  f'  y2 = {res["y2"]:+.4f} +- {res["sigma_y2"]:.4f}   y3 = {res["y3"]:+.4f} +- {res["sigma_y3"]:.4f}\n'
                  f'  d12 = {res["d12"]:.4f} +- {res["s12"]:.4f}   d13 = {res["d13"]:.4f} +- {res["s13"]:.4f}   '
                  f'd23 = {res["d23"]:.4f} +- {res["s23"]:.4f} m\n'
                  f'  mean d2 = {res["mean_d2"]:.2f} over {res["accepted"]} readings, {res["rejected"]} rejected\n'
                  f'(do NOT tape the tag distances yet: all trials first, then replay.py --lock)', flush=True)
        except Exception as exc:                                   # the log is safe; replay.py can redo this
            self.get_logger().error(f'live estimate failed ({exc}); the logs are complete, run scripts/replay.py')

    def shutdown(self):
        for _ in range(5):
            self.send(0.0, 0.0, force=True)
        if not self.finished:
            self.finish('interrupted (Ctrl+C)')


def _std(v):
    if len(v) < 2:
        return None
    m = sum(v) / len(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)     # keep rclpy alive so the stop goes out
    node = MapNode()
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
