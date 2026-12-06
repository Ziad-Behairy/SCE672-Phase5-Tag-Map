"""Everything of the Phase 5 map node that does not need ROS, so it is unit tested on any machine.

    OdomIncrements   /odom POSE messages -> signed increments (ds, dtheta), Phase 4 glitch guard   (Phase 4, unchanged)
    DriveController  straight drive of path_length on the ODOMETRY distance, heading held on odometry yaw
                     WAIT -> DRIVE -> STOP -> SETTLE -> DONE                                       (Phase 4, unchanged)
    Mission          the Phase 5 run around it:
                     WAIT -> RANGE -> START_BURST -> DRIVE -> STOP -> SETTLE -> HALF_BURST -> DONE
    MissionLog       data/trials/trial_NN/{frames,tof,odom}.csv + summary.json, the kf_tags.trial replay format

The camera never steers: the bearings stay an independent measurement for the filter.
"""
import csv
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

WAIT, DRIVE, STOP, SETTLE, DONE = 'WAIT', 'DRIVE', 'STOP', 'SETTLE', 'DONE'
RANGE, START_BURST, HALF_BURST = 'RANGE', 'START_BURST', 'HALF_BURST'
MISSION_STATES = [WAIT, RANGE, START_BURST, DRIVE, STOP, SETTLE, HALF_BURST, DONE]
FRAME_COLUMNS = ['t', 'where', 'stamp', 'u1', 'u2', 'u3', 'b1', 'b2', 'b3', 'm1', 'm2', 'm3']


# ---------------------------------------------------------------- repo and config
def find_repo_root(hint=''):
    """The Phase 5 repo (config/params.yaml and kf_tags/). Order: launch argument repo_root -> $PHASE5_ROOT ->
    the real path of this file (colcon --symlink-install links back into the repo) -> cwd and its parents."""
    candidates = [Path(os.path.expanduser(hint))] if hint else []
    if os.environ.get('PHASE5_ROOT'):
        candidates.append(Path(os.path.expanduser(os.environ['PHASE5_ROOT'])))
    candidates += list(Path(__file__).resolve().parents)
    cwd = Path.cwd().resolve()
    candidates += [cwd, *cwd.parents]
    for c in candidates:
        if (c / 'config' / 'params.yaml').is_file() and (c / 'kf_tags' / 'estimator.py').is_file():
            return c.resolve()
    raise RuntimeError('Phase 5 repo not found: pass repo_root:=/path/to/repo or export PHASE5_ROOT=/path/to/repo')


def import_kf_tags(repo_root):
    """One copy of the filter and the config rules: the repo's kf_tags package (no duplicate inside ROS)."""
    root = str(repo_root)
    if root not in sys.path:
        sys.path.insert(0, root)
    import kf_tags
    import kf_tags.config
    import kf_tags.trial
    return kf_tags


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_from_quaternion(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def stamp_to_sec(stamp):
    return stamp.sec + 1e-9 * stamp.nanosec


# ---------------------------------------------------------------- odometry increments
class OdomIncrements:
    """Signed odometry increments from consecutive /odom poses (Phase 3 odom_source: pose).

    ds     = odom_v_sign * (displacement projected on the previous odom yaw)   + = toward the camera side
    dtheta = odom_w_sign * wrap(yaw - previous yaw)                             + = CCW
    The driver's +x points away from the camera (drive_sign -1), hence odom_v_sign -1 on this robot.
    """

    def __init__(self, v_sign=-1.0, w_sign=1.0, max_jump=0.25, max_dyaw=0.50):
        # The driver stamps /odom with the PC RECEIVE time, so after a Wi-Fi stall the queued poses arrive in a
        # burst with near-equal stamps: a speed test (ds/dt) would throw real motion away (2026-12-05, trial 1).
        # The pose is integrated on the robot, so a difference over a gap is still correct: only an impossible
        # JUMP between two consecutive messages is a glitch.
        self.v_sign, self.w_sign = float(v_sign), float(w_sign)
        self.max_jump, self.max_dyaw = float(max_jump), float(max_dyaw)
        self.prev = None            # (stamp, x, y, yaw) of the last pose
        self.glitches = 0
        self.n = 0                  # accepted increments
        self.travelled = 0.0        # sum of ds (odometry alone, never corrected)
        self.heading = 0.0          # sum of dtheta = odometry heading in the trial frame (0 at the start)
        self.speed = 0.0            # last accepted ds/dt (for the STOP "standing still" check)

    @classmethod
    def from_params(cls, drive):
        return cls(drive['odom_v_sign'], drive['odom_w_sign'], drive.get('odom_max_jump', 0.25),
                   drive.get('odom_max_dyaw', 0.50))

    def update(self, stamp, x, y, yaw):
        """One /odom pose. Returns (ds, dtheta) or None (first message, duplicate stamp, or glitch skipped)."""
        prev, self.prev = self.prev, (stamp, x, y, yaw)
        if prev is None:
            return None
        dt = stamp - prev[0]
        if dt < 0:
            self.prev = prev                                 # out-of-order message: keep the older pose
            return None                                      # (dt ~ 0 is a burst after a stall: still real motion)
        forward = (x - prev[1]) * math.cos(prev[3]) + (y - prev[2]) * math.sin(prev[3])
        dyaw = wrap(yaw - prev[3])
        if abs(forward) > self.max_jump or abs(dyaw) > self.max_dyaw:
            # Impossible for this robot: a pose glitch of the driver (Phase 3 trial 0: -0.72 m/s standing still)
            # or a Wi-Fi reconnect that restarted /odom. Skip the pair; the next message continues from here.
            self.glitches += 1
            return None
        ds, dth = self.v_sign * forward, self.w_sign * dyaw
        self.n += 1
        self.travelled += ds
        self.heading = wrap(self.heading + dth)
        self.speed = ds / max(dt, 0.05)                # a burst has dt ~ 0
        return ds, dth


# ---------------------------------------------------------------- drive state machine
def clamp(v, limit):
    return max(-limit, min(limit, v))


class DriveController:
    """WAIT (N tag fixes + odometry) -> DRIVE (path_length on odometry, heading hold on odometry yaw) ->
    STOP (zero command until the wheels stand still) -> SETTLE (settle_time) -> DONE.
    update() returns (speed, turn_rate): speed + = toward the camera side, turn + = CCW."""

    def __init__(self, path_length, drive):
        self.L = float(path_length)
        self.c = dict(drive)
        self.mode = WAIT
        self.mode_started = None
        self.speed_cmd = 0.0
        self.stop_reason = ''
        self.drive_started = None
        self.still_since = None

    @property
    def valid(self):
        return self.stop_reason == 'path_length reached'

    def _switch(self, mode, now, reason=None):
        self.mode, self.mode_started = mode, now
        if reason is not None:
            self.stop_reason = reason
        if mode == DRIVE:
            self.drive_started = now

    def abort(self, now, reason):
        if self.mode in (WAIT, DRIVE):
            self._switch(STOP, now, reason)
        self.speed_cmd = 0.0

    def update(self, now, dt, travelled, heading, n_fixes, have_odom, tof=None, odom_speed=0.0):
        c = self.c
        if self.mode_started is None:
            self.mode_started = now
        elapsed = now - self.mode_started

        if self.mode == WAIT:
            if have_odom and n_fixes >= c['fixes_before_start']:
                self._switch(DRIVE, now)                 # starts moving on the next tick
            elif elapsed > c['wait_limit']:
                why = 'no /odom' if not have_odom else f'tag seen {n_fixes}/{c["fixes_before_start"]} times'
                self._switch(DONE, now, f'{why} in {c["wait_limit"]:.0f} s (safety)')
            return self._halt()

        if self.mode == DRIVE:
            reason = self._why_stop(elapsed, travelled, tof)
            if reason:
                self._switch(STOP, now, reason)
                return self._halt()
            to_go = self.L - travelled
            target = min(c['max_speed'], max(c['min_speed'], c['slowdown_gain'] * to_go))
            self.speed_cmd += clamp(target - self.speed_cmd, c['max_accel'] * dt)
            turn = clamp(-c['heading_gain'] * heading, c['max_turn_rate'])     # odometry yaw only
            return self.speed_cmd, turn

        if self.mode == STOP:
            if abs(odom_speed) < c['stop_speed']:
                self.still_since = now if self.still_since is None else self.still_since
            else:
                self.still_since = None
            if (self.still_since is not None and now - self.still_since >= 0.2) or elapsed >= c['stop_time']:
                self._switch(SETTLE, now)
            return self._halt()

        if self.mode == SETTLE and elapsed >= c['settle_time']:
            self._switch(DONE, now)
        return self._halt()

    def _why_stop(self, elapsed, travelled, tof):
        c = self.c
        if travelled >= self.L:
            return 'path_length reached'
        if tof is not None and c['tof_ignore_below'] < tof <= c['tof_stop']:
            return f'ToF {tof:.3f} m (safety)'
        if elapsed >= c['drive_limit']:
            return f'drive timeout {c["drive_limit"]:.0f} s (safety)'
        return ''

    def _halt(self):
        self.speed_cmd = 0.0
        return 0.0, 0.0


# ---------------------------------------------------------------- the Phase 5 mission
class Mission:
    """WAIT (odometry, camera and ToF all running) -> RANGE (ToF burst -> r -> D_r -> path = D_r / 2)
    -> START_BURST (N frames with all three tags) -> DRIVE/STOP/SETTLE (DriveController) -> HALF_BURST -> DONE.

    calib=True (N7 drive): WAIT (odometry only) -> DRIVE of calib_path_length -> STOP -> SETTLE -> DONE.
    d_range: r -> D_r (kf_tags.config.D_range with the current calibration).
    update() returns (speed, turn_rate) like DriveController: speed + = toward the camera side."""

    def __init__(self, cfg, d_range, calib=False):
        self.cfg, self.d_range, self.calib = cfg, d_range, calib
        self.tof_cfg, self.burst_cfg = cfg['tof'], cfg['bursts']
        self.state = WAIT
        self.state_started = None
        self.reason = ''
        self.tof = []                     # valid ToF readings of the start burst
        self.r_mean = self.D_r = None
        self.path_length = float(cfg['drive']['calib_path_length']) if calib else None
        self.frames = {'start': 0, 'halfway': 0}
        self.drive = None
        self.valid = False
        self.seen_frame = self.seen_tof = False

    # ---------------------------------------------------- inputs
    def where(self, now):
        """The label of a camera frame arriving now: start / halfway inside the bursts (after settle_before)."""
        if self.state in (START_BURST, HALF_BURST) and self.state_started is not None \
                and now - self.state_started >= float(self.burst_cfg['settle_before']):
            return 'start' if self.state == START_BURST else 'halfway'
        return self.state.lower()

    def on_frame(self, now, all_three):
        self.seen_frame = True
        label = self.where(now)
        if label in self.frames and all_three:
            self.frames[label] += 1
        return label

    def on_tof(self, r):
        self.seen_tof = True
        if self.state == RANGE and self.tof_cfg['min_valid'] <= r <= self.tof_cfg['max_valid']:
            self.tof.append(float(r))

    # ---------------------------------------------------- state machine
    def _go(self, state, now, reason=None):
        self.state, self.state_started = state, now
        if reason is not None:
            self.reason = reason

    def abort(self, now, reason):
        if self.drive is not None and self.drive.mode in (WAIT, DRIVE):
            self.drive.abort(now, reason)
        self._go(DONE, now, reason)

    def update(self, now, dt, travelled, heading, have_odom, tof_now=None, odom_speed=0.0):
        if self.state_started is None:
            self.state_started = now
        elapsed = now - self.state_started
        b = self.burst_cfg

        if self.state == WAIT:
            ready = have_odom and (self.calib or (self.seen_frame and self.seen_tof))
            if ready:
                if self.calib:
                    self._start_drive(now)
                else:
                    self._go(RANGE, now)
            elif elapsed > float(self.cfg['drive']['wait_limit']):
                missing = [n for n, ok in (('/odom', have_odom), ('camera', self.seen_frame or self.calib),
                                           ('ToF', self.seen_tof or self.calib)) if not ok]
                self._go(DONE, now, f'no {", ".join(missing)} in {self.cfg["drive"]["wait_limit"]:.0f} s')
            return 0.0, 0.0

        if self.state == RANGE:
            if len(self.tof) >= int(self.tof_cfg['burst']):
                self.r_mean = sum(self.tof) / len(self.tof)
                self.D_r = float(self.d_range(self.r_mean))                      # K2
                self.path_length = self.D_r / 2.0                                 # the sheet: half of it
                self._go(START_BURST, now)
            elif elapsed > float(self.tof_cfg['timeout']):
                self._go(DONE, now, f'ToF: {len(self.tof)}/{self.tof_cfg["burst"]} valid readings in '
                                    f'{self.tof_cfg["timeout"]:.0f} s')
            return 0.0, 0.0

        if self.state in (START_BURST, HALF_BURST):
            key = 'start' if self.state == START_BURST else 'halfway'
            if self.frames[key] >= int(b['frames']):
                if self.state == START_BURST:
                    self._start_drive(now)
                else:
                    self.valid = True
                    self._go(DONE, now, 'complete')
            elif elapsed > float(b['timeout']) + float(b['settle_before']):
                self._go(DONE, now, f'{key} burst: {self.frames[key]}/{b["frames"]} frames with all three tags')
            return 0.0, 0.0

        if self.state in (DRIVE, STOP, SETTLE):
            out = self.drive.update(now, dt, travelled, heading, 0, have_odom, tof_now, odom_speed)
            self.state = self.drive.mode if self.drive.mode != DONE else self.state
            if self.drive.mode == DONE:
                if not self.drive.valid:
                    self._go(DONE, now, self.drive.stop_reason)
                elif self.calib:
                    self.valid = True
                    self._go(DONE, now, 'complete')
                else:
                    self._go(HALF_BURST, now)
            return out

        return 0.0, 0.0

    def _start_drive(self, now):
        cfg = dict(self.cfg['drive'])
        cfg['fixes_before_start'] = 0
        self.drive = DriveController(self.path_length, cfg)
        self.drive.update(now, 0.0, 0.0, 0.0, 0, True)           # WAIT -> DRIVE at once
        self._go(DRIVE, now)


# ---------------------------------------------------------------- logs
def trial_dir(repo_root, n, calib=False):
    base = Path(repo_root) / 'data' / ('calibration' if calib else 'trials')
    return base / (f'drive_{int(n):02d}' if calib else f'trial_{int(n):02d}')


def archive_existing(folder):
    """A re-run of the same N: move the old run to data/discarded/ (kept, never mixed into the results)."""
    folder = Path(folder)
    if folder.exists() and any(folder.iterdir()):
        dest = folder.parents[1] / 'discarded' / f'{folder.parent.name}_{folder.name}_{time.strftime("%Y%m%d_%H%M%S")}'
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(folder), str(dest))
        return dest
    return None


def _f(v, fmt):
    return '' if v is None or (isinstance(v, float) and math.isnan(v)) else format(v, fmt)


class MissionLog:
    """frames.csv, tof.csv, odom.csv and summary.json: the kf_tags.trial replay format."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self._files = {}
        self._writers = {}
        for name, cols in (('frames', FRAME_COLUMNS), ('tof', ['t', 'range']), ('odom', ['t', 'ds', 'dtheta'])):
            fh = open(self.folder / f'{name}.csv', 'w', newline='')
            self._files[name] = fh
            self._writers[name] = csv.writer(fh)
            self._writers[name].writerow(cols)

    def frame(self, t, where, stamp, u, b, m):
        """u, b, m: three values each (Tag 1, 2, 3), None or NaN for a tag not found."""
        self._writers['frames'].writerow([f'{t:.4f}', where, f'{stamp:.6f}', *(_f(v, '.3f') for v in u),
                                          *(_f(v, '.8f') for v in b), *(_f(v, '.1f') for v in m)])

    def tof(self, t, r):
        self._writers['tof'].writerow([f'{t:.4f}', f'{r:.4f}'])

    def odom(self, t, ds, dth):
        self._writers['odom'].writerow([f'{t:.4f}', f'{ds:.7f}', f'{dth:.7f}'])

    def flush(self):
        for fh in self._files.values():
            fh.flush()

    def close(self):
        for fh in self._files.values():
            if not fh.closed:
                fh.close()

    def write_summary(self, summary):
        self.close()
        path = self.folder / 'summary.json'
        path.write_text(json.dumps(summary, indent=2))
        return path
