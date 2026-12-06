"""ROS-free tests of the map node's logic: the mission sequence, the half-distance drive, the log format."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

PKG = Path(__file__).resolve().parents[1]
REPO = PKG.parents[1]
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(REPO))

from kf_tags import config as C                                   # noqa: E402
from kf_tags import trial as T                                    # noqa: E402
from rm_tag_map.core import (DONE, DRIVE, HALF_BURST, RANGE, START_BURST, Mission, MissionLog,  # noqa: E402
                             find_repo_root)
from rm_tag_map.detect import diagonal_centre                     # noqa: E402


def cfg():
    c = C.load(REPO)
    c['tof']['burst'] = 5
    c['bursts']['frames'] = 3
    c['bursts']['settle_before'] = 0.5
    return c


def run_mission(c, r=2.5, calib=False):
    m = Mission(c, lambda x: C.D_range(c, x), calib)
    t, dt, travelled, v = 0.0, 0.05, 0.0, 0.0
    seen = []
    for _ in range(4000):
        m.on_tof(r)
        m.on_frame(t, True)
        speed, _ = m.update(t, dt, travelled, 0.0, True, None, v)
        v = speed
        travelled += speed * dt
        seen.append(m.state)
        t += dt
        if m.state == DONE:
            break
    return m, seen, travelled


def test_repo_root_found():
    assert find_repo_root() == REPO


def test_mission_runs_in_order_and_drives_half_the_range():
    c = cfg()
    m, seen, travelled = run_mission(c, r=2.5)
    order = [s for i, s in enumerate(seen) if i == 0 or seen[i - 1] != s]
    assert order[:4] == [RANGE, START_BURST, DRIVE, 'STOP'] or order[:4] == ['WAIT', RANGE, START_BURST, DRIVE]
    assert HALF_BURST in order and order[-1] == DONE
    assert m.valid and m.reason == 'complete'
    assert m.r_mean == pytest.approx(2.5)
    assert m.D_r == pytest.approx(C.D_range(c, 2.5))
    assert m.path_length == pytest.approx(m.D_r / 2)
    assert travelled == pytest.approx(m.path_length, abs=0.01)
    assert m.frames['start'] >= 3 and m.frames['halfway'] >= 3


def test_invalid_tof_readings_are_ignored_and_time_out():
    c = cfg()
    m = Mission(c, lambda x: x, False)
    t = 0.0
    while m.state != DONE and t < 60:
        m.on_tof(0.0)                       # 'no echo'
        m.on_frame(t, True)
        m.update(t, 0.05, 0.0, 0.0, True)
        t += 0.05
    assert not m.valid and m.reason.startswith('ToF')


def test_calibration_drive_needs_no_camera_or_tof():
    c = cfg()
    m = Mission(c, lambda x: x, calib=True)
    t, travelled = 0.0, 0.0
    while m.state != DONE and t < 60:
        speed, _ = m.update(t, 0.05, travelled, 0.0, True)
        travelled += speed * 0.05
        t += 0.05
    assert m.valid and travelled == pytest.approx(c['drive']['calib_path_length'], abs=0.01)


def test_diagonal_centre_is_perspective_correct():
    sq = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], float)
    assert diagonal_centre(sq) == pytest.approx([1, 1])
    trap = np.array([[0, 0], [4, 0], [3, 2], [1, 2]], float)       # a square seen at an angle
    c = diagonal_centre(trap)
    assert c[1] == pytest.approx(4 / 3)                             # not the corner mean (1.0)


def test_log_round_trip_through_replay(tmp_path):
    """The node's log, read back by kf_tags.trial, gives the worked example's answer."""
    c = C.load(REPO)
    alpha, u0 = c['camera']['alpha'], c['camera']['u0']
    D, y2, y3, s = 2.4, 0.6, -0.45, 1.2
    log = MissionLog(tmp_path)
    for where, depth in (('start', D), ('halfway', D - s)):
        for k in range(5):
            u = [u0 - alpha * y / depth for y in (0.0, y2, y3)]
            b = [math.atan((u0 - x) / alpha) for x in u]
            log.frame(k * 0.1, where, 1000.0 + k, u, b, [50, 50, 50])
    log.frame(9.0, 'drive', 2000.0, [600, math.nan, 700], [0, math.nan, 0], [50, math.nan, 50])
    for k in range(3):
        log.tof(k * 0.1, D)
    log.write_summary({'r_mean': D, 's_o': s, 'valid': True})
    c['robot']['tof_dx'] = 0.0
    c['tof_correction'] = {'c0': 0.0, 'c1': 0.0}
    res = T.estimate(tmp_path, c).as_dict()
    assert res['n_start_frames'] == 5 and res['n_halfway_frames'] == 5
    assert res['d12'] == pytest.approx(0.6, abs=1e-3)
    assert res['d13'] == pytest.approx(0.45, abs=1e-3)
    assert res['d23'] == pytest.approx(1.05, abs=2e-3)
