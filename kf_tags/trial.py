"""One trial's logs -> the estimator (K1-K29). The replay format written by the ROS 2 map node. No ROS here.

data/trials/trial_NN/
    frames.csv    one row per processed camera frame: t, where (start | halfway | drive), image stamp,
                  u1 u2 u3 (px, NaN if the tag was not found), b1 b2 b3 (rad, as the live node computed them),
                  m1 m2 m3 (decision margin)
    tof.csv       t, range (m): the start burst of the ToF sensor
    odom.csv      t, ds, dtheta: every accepted odometry increment (Phase 4 glitch guard)
    summary.json  r_mean, s_o, stop reason, counts, live estimate, the config used

The replay recomputes every bearing from the logged column u with the CURRENT camera calibration, and D_r from the
logged raw ToF mean with the CURRENT ToF correction, so a later alpha check or ToF calibration reaches every trial.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config as C
from .estimator import Reading, TagFilter, bearing, run

FRAME_COLUMNS = ["t", "where", "stamp", "u1", "u2", "u3", "b1", "b2", "b3", "m1", "m2", "m3"]
PLACES = ("start", "halfway")


def read_frames(path: Path | str) -> list[dict]:
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            row = {"t": float(r["t"]), "where": r["where"], "stamp": float(r["stamp"])}
            for k in FRAME_COLUMNS[3:]:
                row[k] = float(r[k]) if r[k] not in ("", "nan", "NaN") else math.nan
            rows.append(row)
    return rows


def complete(row: dict) -> bool:
    """K4/K5: only frames that show all three tags."""
    return all(math.isfinite(row[f"u{i}"]) for i in (1, 2, 3))


def readings_from_frames(frames: list[dict], alpha: float, u0: float) -> list[Reading]:
    """K4, K5: z = beta_i - beta_1 per complete frame, angles subtracted (never columns). Start frames first, then
    halfway, each frame giving Tag 2 then Tag 3 (the worked example's order)."""
    out = []
    for place in PLACES:
        for row in frames:
            if row["where"] != place or not complete(row):
                continue
            b1, b2, b3 = (bearing(row[f"u{i}"], alpha, u0) for i in (1, 2, 3))
            out.append(Reading(2, place, b2 - b1))
            out.append(Reading(3, place, b3 - b1))
    return out


@dataclass
class TrialResult:
    name: str
    r_mean: float
    D_r: float
    s_o: float
    sigma_r: float
    sigma_s: float
    sigma_rel: float
    n_start: int
    n_half: int
    kf: TagFilter

    @property
    def x(self) -> np.ndarray:
        return self.kf.x

    def as_dict(self) -> dict:
        d = self.kf.distances()
        sh = self.kf.sensor_shift(self.D_r, self.s_o)
        gate = self.kf.gate_report()
        sig = self.kf.sigma()
        return {
            "trial": self.name, "r_mean": self.r_mean, "D_r": self.D_r, "s_o": self.s_o,
            "sigma_r": self.sigma_r, "sigma_s": self.sigma_s, "sigma_rel": self.sigma_rel,
            "n_start_frames": self.n_start, "n_halfway_frames": self.n_half,
            "D": float(self.x[0]), "s": float(self.x[1]), "y2": float(self.x[2]), "y3": float(self.x[3]),
            "sigma_D": float(sig[0]), "sigma_s_post": float(sig[1]), "sigma_y2": float(sig[2]),
            "sigma_y3": float(sig[3]),
            "d12": d["d12"][0], "s12": d["d12"][1], "d13": d["d13"][0], "s13": d["d13"][1],
            "d23": d["d23"][0], "s23": d["d23"][1],
            "dD": sh["dD"], "ds": sh["ds"],
            "mean_d2": gate["mean_d2"], "accepted": gate["accepted"], "rejected": gate["rejected"],
            "P": self.kf.P.tolist(),
        }


def load_summary(folder: Path | str) -> dict:
    return json.loads((Path(folder) / "summary.json").read_text())


def estimate(folder: Path | str, cfg: dict, passes: int = 1) -> TrialResult:
    """K1-K29 for one logged trial with the current configuration."""
    folder = Path(folder)
    summ = load_summary(folder)
    frames = read_frames(folder / "frames.csv")
    cam = cfg["camera"]
    readings = readings_from_frames(frames, float(cam["alpha"]), float(cam["u0"]))
    n_start = sum(1 for r in readings if r.where == "start") // 2
    n_half = sum(1 for r in readings if r.where == "halfway") // 2
    if n_half == 0:
        raise ValueError(f"{folder.name}: no halfway frame shows all three tags")
    r_mean = float(summ["r_mean"])
    s_o = float(summ["s_o"])
    D_r = C.D_range(cfg, r_mean)                                   # K2
    sr, ss, srel = C.sigma_r(cfg, r_mean), C.sigma_s(cfg, s_o), C.sigma_rel(cfg)
    kf = run(D_r, s_o, sr, ss, srel, readings, passes=passes)     # K6-K24
    return TrialResult(folder.name, r_mean, D_r, s_o, sr, ss, srel, n_start, n_half, kf)


def trial_folders(root: Path | str) -> list[Path]:
    base = Path(root) / "data" / "trials"
    return sorted(p for p in base.glob("trial_*") if (p / "summary.json").exists() and (p / "frames.csv").exists())
