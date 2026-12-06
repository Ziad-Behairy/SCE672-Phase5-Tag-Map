"""Reproduces every number of the Phase 5 sheet's worked example (K6-K24, then K25-K26).

The sheet: "write K11-K24 as one function and run it on the worked example. It must reproduce
every number there. If it does not, the fault is in the code, not the robot."
"""
import math

import numpy as np
import pytest

from kf_tags import Reading, TagFilter, run, sigma_rel_floor, wrap

# Layout truth D = 2.400, y2 = +0.600, y3 = -0.450; the range reads 5% high.
D_R, S_O = 2.520, 1.260
SIG_R, SIG_S, SIG_REL = 0.126, 0.0252, 0.0020
READINGS = [
    Reading(2, "start", +0.244979),
    Reading(3, "start", -0.185348),
    Reading(2, "halfway", +0.484478),
    Reading(3, "halfway", -0.375961),
]


def fresh():
    return TagFilter.init(D_R, S_O, SIG_R, SIG_S, SIG_REL, READINGS[2].z, READINGS[3].z)


def test_initialise_K6_K10():
    kf = fresh()
    assert kf.R == pytest.approx(0.00000400, abs=1e-12)
    assert kf.x[0] == pytest.approx(2.520)
    assert kf.x[1] == pytest.approx(1.260)
    assert math.tan(READINGS[2].z) == pytest.approx(0.526316, abs=1e-6)
    assert math.tan(READINGS[3].z) == pytest.approx(-0.394737, abs=1e-6)
    assert kf.x[2] == pytest.approx(+0.663158, abs=1e-6)
    assert kf.x[3] == pytest.approx(-0.497368, abs=1e-6)
    assert np.diag(kf.P) == pytest.approx([0.015876, 0.000635, 0.090, 0.090], abs=1e-6)
    assert np.count_nonzero(kf.P - np.diag(np.diag(kf.P))) == 0


def test_one_update_in_full_K11_K24():
    kf = fresh()
    st = kf.update(READINGS[0])
    assert st.a == pytest.approx(2.520)                       # K13
    assert st.q == pytest.approx(6.790178, abs=2e-6)          # K14
    assert st.h == pytest.approx(+0.257324, abs=1e-6)         # K15
    assert st.e == pytest.approx(-0.012345, abs=1e-6)         # K16
    assert st.H == pytest.approx([-0.097664, 0, +0.371124, 0], abs=1e-6)  # K17
    assert st.g == pytest.approx([-0.00155052, 0, +0.03340118, 0], abs=1e-8)  # K18
    assert st.S == pytest.approx(0.01255142, abs=1e-8)        # K19
    assert st.d2 == pytest.approx(0.01, abs=0.005) and st.accepted  # K20
    assert st.K == pytest.approx([-0.1235, 0, +2.6611, 0], abs=1e-4)  # K21
    assert st.x == pytest.approx([2.5215, 1.2600, 0.6303, -0.4974], abs=1e-4)  # K22
    assert st.sigma[0] == pytest.approx(0.1252, abs=1e-4)     # K24: sqrt(P_DD) 0.1260 -> 0.1252
    assert st.sigma[2] == pytest.approx(0.0334, abs=1e-4)     # sqrt(P_y2y2) 0.3000 -> 0.0334


def test_substitute_back():
    kf = fresh()
    kf.update(READINGS[0])
    D, s, y2, y3 = kf.x
    assert wrap(READINGS[0].z - math.atan2(y2, D)) == pytest.approx(+0.000028, abs=1e-6)


@pytest.mark.parametrize(
    "passes, D, s, sD, d12, d13, d23",
    [
        (1, 2.410, 1.270, 0.051, (0.602, 0.015), (0.450, 0.012), (1.053, 0.026)),
        (10, 2.424, 1.273, 0.044, (0.606, 0.011), (0.454, 0.008), (1.060, 0.020)),
        (100, 2.424, 1.273, 0.044, (0.606, 0.011), (0.455, 0.008), (1.061, 0.019)),
    ],
)
def test_all_four_readings_again_and_again(passes, D, s, sD, d12, d13, d23):
    kf = run(D_R, S_O, SIG_R, SIG_S, SIG_REL, READINGS, passes)
    tol = 0.0005 + 1e-9  # the sheet prints three decimals
    assert kf.x[0] == pytest.approx(D, abs=tol)
    assert kf.x[1] == pytest.approx(s, abs=tol)
    assert kf.sigma()[0] == pytest.approx(sD, abs=tol)
    got = kf.distances()
    for key, want in (("d12", d12), ("d13", d13), ("d23", d23)):
        assert got[key][0] == pytest.approx(want[0], abs=tol), key
        assert got[key][1] == pytest.approx(want[1], abs=tol), key
    assert kf.rejected == 0


def test_K24_P_never_grows_and_stays_symmetric():
    kf = run(D_R, S_O, SIG_R, SIG_S, SIG_REL, READINGS, passes=20)
    for prev, cur in zip(kf.history, kf.history[1:]):
        assert np.all(cur.sigma <= prev.sigma + 1e-12)
    assert np.allclose(kf.P, kf.P.T, atol=1e-15)


def test_gate_rejects_a_wild_reading_K20():
    kf = fresh()
    st = kf.update(Reading(2, "start", 1.2))  # far outside 95% of S
    assert not st.accepted and st.d2 > 3.84 and kf.rejected == 1
    assert kf.x == pytest.approx(fresh().x)


def test_cross_term_kept_in_sigma_23_K26():
    kf = run(D_R, S_O, SIG_R, SIG_S, SIG_REL, READINGS, passes=10)
    P = kf.P
    without = math.sqrt(P[2, 2] + P[3, 3])
    # y2 > 0 and y3 < 0 share one scale error, so they move apart together: P_y2y3 < 0,
    # and dropping the cross term would understate sigma_23.
    assert P[2, 3] < 0
    assert kf.distances()["d23"][1] > without
    assert kf.distances()["d23"][1] == pytest.approx(0.020, abs=0.0005)


def test_sigma_rel_floor_N5():
    assert sigma_rel_floor(905) == pytest.approx(math.sqrt(2) / 905)
