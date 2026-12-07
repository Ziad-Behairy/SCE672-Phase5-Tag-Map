"""The calibration fits, the config rules and the scoring, on numbers worked out by hand."""
import math
import sys
from pathlib import Path

import numpy as np
import yaml
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from kf_tags import config as C  # noqa: E402
import calib_tof  # noqa: E402
import check_alpha  # noqa: E402
import calib_sigma_rel  # noqa: E402
import score  # noqa: E402


def base_cfg():
    c = C.load(ROOT)
    c['noise'] = {'sigma_rel': None, 'sigma_r': None, 'sigma_s': None}
    c['tof_correction'] = {'c0': 0.0, 'c1': 0.0}
    c['robot']['tof_dx'] = 0.15
    c['camera']['alpha'] = 633.6
    return c


def test_noise_rules_N5_N6_N7_K2():
    c = base_cfg()
    assert C.sigma_rel(c) == pytest.approx(math.sqrt(2) / 633.6)          # N5 floor when not measured
    c['noise']['sigma_rel'] = 0.001
    assert C.sigma_rel(c) == pytest.approx(math.sqrt(2) / 633.6)          # never below the floor
    c['noise']['sigma_rel'] = 0.004
    assert C.sigma_rel(c) == pytest.approx(0.004)
    assert C.sigma_r(c, 2.5) == pytest.approx(0.125)                      # DJI 5 %
    assert C.sigma_s(c, 1.2) == pytest.approx(0.024)                      # sheet's assumed 2 %
    assert C.D_range(c, 2.25) == pytest.approx(2.40)                      # K2: D = r + dx
    c['tof_correction'] = {'c0': 0.01, 'c1': 0.03}
    assert C.D_range(c, 2.25) == pytest.approx(2.25 - (0.01 + 0.03 * 2.25) + 0.15)


def test_calibration_overlays_params(tmp_path):
    (tmp_path / 'config').mkdir()
    (tmp_path / 'config' / 'params.yaml').write_text((ROOT / 'config' / 'params.yaml').read_text())
    C.write_calibration({'noise': {'sigma_s': 0.011}}, 'travel', {'step': 'N7'}, root=tmp_path)
    C.write_calibration({'camera': {'alpha': 630.0}}, 'alpha', {'step': 'alpha'}, root=tmp_path)
    c = C.load(tmp_path)
    assert c['noise']['sigma_s'] == 0.011 and c['camera']['alpha'] == 630.0
    params = yaml.safe_load((ROOT / 'config' / 'params.yaml').read_text())
    assert c['camera']['u0'] == params['camera']['u0']                    # untouched keys stay
    assert 'records' not in c and set(c['_calibrated']) == {'noise', 'camera'}


def test_tof_dx_follows_the_fitted_lens_depth(tmp_path):
    (tmp_path / 'config').mkdir()
    (tmp_path / 'config' / 'params.yaml').write_text((ROOT / 'config' / 'params.yaml').read_text())
    tof = C.load(tmp_path)['robot']['tof_behind_front']
    C.write_calibration({'robot': {'lens_behind_front': 0.150}}, 'alpha', {'step': 'alpha'}, root=tmp_path)
    assert C.load(tmp_path)['robot']['tof_dx'] == pytest.approx(0.150 - tof)


def test_tof_fit_removes_a_linear_bias():
    rng = np.random.default_rng(0)
    tape, read = [], []
    for d in (1.8, 2.3, 2.8):
        for _ in range(50):
            tape.append(d)
            read.append(d * 1.03 + 0.012 + rng.normal(0, 0.004))
    c0, c1, sr, table = calib_tof.fit(tape, read)
    # bias(r) = c0 + c1 r with r = 1.03 d + 0.012  ->  c1 ~ 0.03 / 1.03
    assert c1 == pytest.approx(0.03 / 1.03, abs=0.004)
    assert sr < 0.02 and sr > 0.004                                        # largest single error left, not the std
    assert table[1]['bias'] == pytest.approx(2.3 * 0.03 + 0.012, abs=0.003)


def test_alpha_fit_recovers_the_camera():
    alpha, u0, lens = 640.0, 630.0, 0.167
    front = [1.3] * 5 + [1.8] * 5
    left = [0.6, 0.3, 0.0, -0.3, -0.6] * 2
    u = [u0 - alpha * l / (f + lens) for f, l in zip(front, left)]
    a, b, e = check_alpha.fit(front, left, u, lens, False)
    assert a == pytest.approx(alpha) and b == pytest.approx(u0)
    a, b, e = check_alpha.fit(front, left, u, 0.10, True)                # lens depth wrong at the start: fitted
    assert a == pytest.approx(alpha, rel=1e-6) and e == pytest.approx(lens, abs=1e-6)


def test_sigma_rel_floor_applies():
    us = [[632.5, 474.0, 751.0]] * 100 + [[632.5, 474.1, 751.0]] * 100     # sub-pixel flicker
    r = calib_sigma_rel.compute(us, 633.6, 632.5)
    assert r['measured'] < r['floor'] and r['sigma_rel'] == pytest.approx(math.sqrt(2) / 633.6)


def test_score_signs_mae_and_range():
    rows = [dict(trial=f'trial_0{i}', d12=0.600 + e, s12=0.01, d13=0.450 - e, s13=0.01, d23=1.05 + e2, s23=0.02)
            for i, (e, e2) in enumerate([(0.002, 0.004), (0.004, -0.002), (0.003, 0.001)], start=1)]
    per, st = score.score(rows, {'d12': 0.600, 'd13': 0.450, 'd23': 1.050})
    assert st['d12']['mae'] == pytest.approx(0.003) and st['d12']['same_sign']
    assert st['d13']['mean_signed'] == pytest.approx(-0.003) and st['d13']['same_sign']
    assert st['d23']['min'] == pytest.approx(-0.002) and st['d23']['max'] == pytest.approx(0.004)
    assert not st['d23']['same_sign'] and st['d23']['range'] == pytest.approx(0.006)
    assert per[0]['d12_z'] == pytest.approx(0.2)
