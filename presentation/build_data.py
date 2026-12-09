"""Build the data for the Phase 5 class presentation (presentation/index.html).

The presentation explains the filter with a SIMULATED trial whose truth and noise come from the real set-up:
  - truth: D taped at 1.900 m, Tag 2 / Tag 3 placed from the taped pairwise distances (data/tape.yaml),
    s = 0.95 m (the real halfway drive);
  - noise: the calibrated sigma_r, sigma_s and sigma_rel (config/calibration.yaml via kf_tags.config.load()).
The filter is the project's own K6-K24 code (kf_tags.estimator), unchanged.

The seed is not hand-picked: we run N_MC seeds and keep the one whose total distance error is the median,
so the shown run is a typical one. The real trial results are copied verbatim from results/estimates.json.

Run:  python3 presentation/build_data.py   ->  presentation/data.js
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kf_tags import config as C  # noqa: E402
from kf_tags.estimator import Reading, TagFilter, GATE_1DOF  # noqa: E402

N_FRAMES = 20     # frames per pose shown in the animation (the real trials logged 40)
N_MC = 201        # seeds tried; the median-error one is shown
D_TRUE = 1.900    # m, taped camera lens -> board at the start (Ziad, 2026-12-09)
S_TRUE = 0.950    # m, halfway drive


def truth():
    tape = yaml.safe_load((ROOT / "data" / "tape.yaml").read_text())
    return {"D": D_TRUE, "s": S_TRUE, "y2": +float(tape["d12"]), "y3": -float(tape["d13"]), "tape": tape}


def simulate(seed: int, T: dict, sr: float, ss: float, srel: float):
    rng = np.random.default_rng(seed)
    D_r = T["D"] + rng.normal(0, sr)
    s_o = T["s"] + rng.normal(0, ss)
    readings = []
    for where, a in (("start", T["D"]), ("halfway", T["D"] - T["s"])):
        for _ in range(N_FRAMES):
            for tag, y in ((2, T["y2"]), (3, T["y3"])):
                readings.append(Reading(tag, where, math.atan2(y, a) + rng.normal(0, srel)))
    return D_r, s_o, readings


def run_recorded(D_r, s_o, sr, ss, srel, readings):
    """kf_tags.estimator.run, but keeping P after every step for the animation."""
    first2 = next(r.z for r in readings if r.where == "halfway" and r.tag == 2)
    first3 = next(r.z for r in readings if r.where == "halfway" and r.tag == 3)
    kf = TagFilter.init(D_r, s_o, sr, ss, srel, first2, first3)
    P_hist, x_hist = [kf.P.copy()], [kf.x.copy()]
    for r in readings:
        kf.update(r)
        P_hist.append(kf.P.copy())
        x_hist.append(kf.x.copy())
    return kf, x_hist, P_hist


def total_error(kf, T):
    d = kf.distances()
    true = {"d12": abs(T["y2"]), "d13": abs(T["y3"]), "d23": abs(T["y2"] - T["y3"])}
    return sum(abs(d[k][0] - true[k]) for k in true)


def main():
    cfg = C.load()
    sr = float(cfg["noise"]["sigma_r"])
    ss = float(cfg["noise"]["sigma_s"])
    srel = C.sigma_rel(cfg)
    T = truth()

    # Monte Carlo: consistency check and choice of the shown (median) run.
    errs, nees, rej = [], [], []
    for seed in range(N_MC):
        D_r, s_o, rd = simulate(seed, T, sr, ss, srel)
        kf, _, _ = run_recorded(D_r, s_o, sr, ss, srel, rd)
        errs.append(total_error(kf, T))
        e = kf.x - np.array([T["D"], T["s"], T["y2"], T["y3"]])
        nees.append(float(e @ np.linalg.solve(kf.P, e)))
        rej.append(kf.rejected)
    order = np.argsort(errs)
    seed = int(order[len(order) // 2])

    D_r, s_o, rd = simulate(seed, T, sr, ss, srel)
    kf, xh, Ph = run_recorded(D_r, s_o, sr, ss, srel, rd)
    steps = []
    for k, st in enumerate(kf.history):
        steps.append({
            "tag": st.reading.tag, "where": st.reading.where, "z": st.reading.z,
            "a": st.a, "q": st.q, "h": st.h, "e": st.e, "H": st.H.tolist(), "g": st.g.tolist(),
            "S": st.S, "d2": st.d2, "acc": bool(st.accepted), "K": st.K.tolist(),
            "xb": xh[k].tolist(), "Pb": Ph[k].tolist(), "x": xh[k + 1].tolist(), "P": Ph[k + 1].tolist(),
        })
    d = kf.distances()
    real = json.loads((ROOT / "results" / "estimates.json").read_text())
    out = {
        "note": "Simulated trial: truth and noise from the real set-up; filter = kf_tags.estimator (K6-K24).",
        "truth": {k: T[k] for k in ("D", "s", "y2", "y3")},
        "tape": {k: float(T["tape"][k]) for k in ("d12", "d13", "d23")},
        "noise": {"sigma_r": sr, "sigma_s": ss, "sigma_rel": srel, "R": srel ** 2, "gate": GATE_1DOF},
        "camera": {k: float(cfg["camera"][k]) for k in ("alpha", "u0")},
        "init": {"D_r": D_r, "s_o": s_o, "x0": xh[0].tolist(), "P0": Ph[0].tolist()},
        "seed": seed, "n_frames": N_FRAMES,
        "mc": {"n": N_MC, "mean_nees": float(np.mean(nees)), "rejected_mean": float(np.mean(rej)),
               "median_total_err_mm": 1000 * float(np.median(errs))},
        "steps": steps,
        "final": {"x": kf.x.tolist(), "P": kf.P.tolist(),
                  "d": {k: [v[0], v[1]] for k, v in d.items()},
                  "ellipses": {str(t): [c.tolist() for c in kf.ellipse(t)] for t in (1, 2, 3)}},
        "real": [{k: t[k] for k in ("trial", "D", "s", "y2", "y3", "d12", "s12", "d13", "s13", "d23", "s23")}
                 for t in real],
    }
    js = "window.KF = " + json.dumps(out, separators=(",", ":")) + ";\n"
    (ROOT / "presentation" / "data.js").write_text(js)
    print(f"seed {seed}: d12 {d['d12'][0]*1000:.1f}±{d['d12'][1]*1000:.1f}  d13 {d['d13'][0]*1000:.1f}"
          f"±{d['d13'][1]*1000:.1f}  d23 {d['d23'][0]*1000:.1f}±{d['d23'][1]*1000:.1f} mm; "
          f"rejected {kf.rejected}; MC mean NEES {np.mean(nees):.2f} (expect 4), mean rejected {np.mean(rej):.2f}")


if __name__ == "__main__":
    main()
