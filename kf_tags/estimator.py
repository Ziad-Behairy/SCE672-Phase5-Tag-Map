"""SCE-672 Phase 5: map three collinear tags from one range, one odometry figure and relative bearings.

State x = (D, s, y2, y3): start-to-tag-line depth, distance travelled, Tag 2 and Tag 3 along the line
(+y left, Tag 1 at y = 0). Frame (K1): origin at the camera at the start, +x through Tag 1.

Every measurement is one number, so every division is by one number; no matrix is inverted.
Step numbers K6-K29 follow the Phase 5 sheet (revised 30 November 2026). Pure numpy, no ROS.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

GATE_1DOF = 3.84   # K20: 95% point of chi-square with one degree of freedom
CHI2_2DOF_95 = 5.99  # K29: 95% point for two numbers; sqrt = 2.448
GUESS_SIGMA = 0.300  # K9/K10: loose start for y2, y3 (m)

D, S, Y2, Y3 = 0, 1, 2, 3
TAG_INDEX = {2: Y2, 3: Y3}


def wrap(psi: float) -> float:
    """K16: wrap an angle to (-pi, pi]."""
    return math.atan2(math.sin(psi), math.cos(psi))


@dataclass(frozen=True)
class Reading:
    """One relative bearing z = beta_i - beta_1 (rad) of tag `tag` (2 or 3), taken at `where`."""

    tag: int
    where: str  # 'start' or 'halfway'
    z: float

    def __post_init__(self) -> None:
        if self.tag not in TAG_INDEX:
            raise ValueError(f"tag must be 2 or 3, got {self.tag}")
        if self.where not in ("start", "halfway"):
            raise ValueError(f"where must be 'start' or 'halfway', got {self.where!r}")


@dataclass
class Step:
    """What K24 records after one reading."""

    reading: Reading
    a: float
    q: float
    h: float
    e: float
    H: np.ndarray
    g: np.ndarray
    S: float
    d2: float
    accepted: bool
    K: np.ndarray
    x: np.ndarray
    sigma: np.ndarray


@dataclass
class TagFilter:
    """The four-state filter. Build it with `init`, feed readings to `update`."""

    x: np.ndarray
    P: np.ndarray
    R: float
    rejected: int = 0
    history: list[Step] = field(default_factory=list)

    # ---- Stage 2: initialise (K6-K10) ---------------------------------------------------------
    @classmethod
    def init(cls, D_r: float, s_o: float, sigma_r: float, sigma_s: float, sigma_rel: float,
             z2_half: float, z3_half: float) -> "TagFilter":
        """K6-K10. z2_half, z3_half: the first halfway frame's relative bearings (rad)."""
        R = sigma_rel ** 2                                    # K6
        depth = D_r - s_o
        y2 = depth * math.tan(z2_half)                        # K9
        y3 = depth * math.tan(z3_half)
        x = np.array([D_r, s_o, y2, y3], dtype=float)         # K7, K8
        P = np.diag([sigma_r ** 2, sigma_s ** 2, GUESS_SIGMA ** 2, GUESS_SIGMA ** 2])  # K10
        return cls(x=x, P=P, R=R)

    # ---- Stages 3 and 4: predict, then correct with one relative bearing (K11-K24) ------------
    def update(self, r: Reading) -> Step:
        """K11-K24 for one reading. Returns the K24 record; also appends it to `history`."""
        # K11: predict. Nothing moves: no motion model, no Q.
        xb = self.x.copy()
        Pb = self.P.copy()

        i = TAG_INDEX[r.tag]                                   # K12
        halfway = r.where == "halfway"
        a = xb[D] - xb[S] if halfway else xb[D]                # K13
        yi = xb[i]
        q = a * a + yi * yi                                    # K14
        h = math.atan2(yi, a)                                  # K15
        e = wrap(r.z - h)                                      # K16

        H = np.zeros(4)                                        # K17
        H[D] = -yi / q
        H[S] = yi / q if halfway else 0.0
        H[i] = a / q

        g = Pb @ H                                             # K18: g_j = sum_k Pb_jk H_k
        S_ = float(H @ g) + self.R                             # K19
        d2 = e * e / S_                                        # K20

        if d2 > GATE_1DOF:
            self.rejected += 1
            K = np.zeros(4)
            accepted = False
        else:
            K = g / S_                                         # K21
            self.x = xb + K * e                                # K22
            self.P = Pb - np.outer(g, g) / S_                  # K23
            accepted = True
            self._check(Pb)                                    # K24

        step = Step(r, a, q, h, e, H, g, S_, d2, accepted, K, self.x.copy(), self.sigma())
        self.history.append(step)
        return step

    def _check(self, Pb: np.ndarray) -> None:
        """K24: no diagonal entry of P has grown, and P stays symmetric."""
        grew = np.diag(self.P) > np.diag(Pb) + 1e-15
        if grew.any():
            raise AssertionError(f"K24: diagonal of P grew at {np.flatnonzero(grew).tolist()}")
        if not np.allclose(self.P, self.P.T, atol=1e-15, rtol=0):
            raise AssertionError("K24: P is not symmetric")

    def sigma(self) -> np.ndarray:
        return np.sqrt(np.diag(self.P))

    # ---- Stage 5: after the last reading (K25-K29) --------------------------------------------
    def distances(self) -> dict[str, tuple[float, float]]:
        """K25-K26: pairwise distances and their standard deviations, cross term kept in sigma_23."""
        y2, y3 = self.x[Y2], self.x[Y3]
        P = self.P
        return {
            "d12": (abs(y2), math.sqrt(P[Y2, Y2])),
            "d13": (abs(y3), math.sqrt(P[Y3, Y3])),
            "d23": (abs(y2 - y3), math.sqrt(P[Y2, Y2] + P[Y3, Y3] - 2 * P[Y2, Y3])),
        }

    def sensor_shift(self, D_r: float, s_o: float) -> dict[str, float]:
        """K27: how far the bearings moved the range and the odometry."""
        return {"dD": float(self.x[D] - D_r), "ds": float(self.x[S] - s_o)}

    def gate_report(self) -> dict[str, float]:
        """K28: mean d2 over accepted readings (should be near 1) and the rejection count."""
        acc = [st.d2 for st in self.history if st.accepted]
        return {"mean_d2": float(np.mean(acc)) if acc else float("nan"),
                "accepted": len(acc), "rejected": self.rejected}

    def ellipse(self, tag: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """K29: centre (D, y_i), 95% semi-axes (2.448 sqrt(eigenvalues)) and their directions."""
        i = 0 if tag == 1 else TAG_INDEX[tag]
        if tag == 1:
            # Tag 1 sits at (D, 0) by the frame's definition: only D is uncertain.
            centre = np.array([self.x[D], 0.0])
            block = np.array([[self.P[D, D], 0.0], [0.0, 0.0]])
        else:
            idx = [D, i]
            centre = np.array([self.x[D], self.x[i]])
            block = self.P[np.ix_(idx, idx)]
        vals, vecs = np.linalg.eigh(block)
        semi = math.sqrt(CHI2_2DOF_95) * np.sqrt(np.clip(vals, 0, None))
        return centre, semi, vecs


def run(D_r: float, s_o: float, sigma_r: float, sigma_s: float, sigma_rel: float,
        readings: list[Reading], passes: int = 1) -> TagFilter:
    """K6-K24 over one trial: initialise from the first halfway frame, then feed every reading,
    `passes` times over (the worked example's 'again and again')."""
    first2 = next(r.z for r in readings if r.where == "halfway" and r.tag == 2)
    first3 = next(r.z for r in readings if r.where == "halfway" and r.tag == 3)
    kf = TagFilter.init(D_r, s_o, sigma_r, sigma_s, sigma_rel, first2, first3)
    for _ in range(passes):
        for r in readings:
            kf.update(r)
    return kf


def bearing(u_px: float, alpha: float = 905.0, u0: float = 640.0) -> float:
    """N2: beta = atan((u0 - u) / alpha); left of centre is positive, as +y is."""
    return math.atan((u0 - u_px) / alpha)


def sigma_rel_floor(alpha: float = 905.0) -> float:
    """N5: never below sqrt(2)/alpha, one pixel's flicker in each of two markers."""
    return math.sqrt(2.0) / alpha
