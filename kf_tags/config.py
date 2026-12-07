"""Load config/params.yaml with config/calibration.yaml laid over it, and the noise rules N5, N6, N7, K2.

params.yaml is written by hand; calibration.yaml only by the calibration scripts. Calibration wins.
No ROS here.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PARAMS = ROOT / "config" / "params.yaml"
CALIBRATION = ROOT / "config" / "calibration.yaml"

DJI_TOF_FRACTION = 0.05      # N6: without a correction, sigma_r is 5 % of the reading
SHEET_TRAVEL_FRACTION = 0.02  # the worked example's assumed sigma_s (2 %), used only until N7 has run


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load(root: Path | str | None = None) -> dict:
    root = Path(root) if root else ROOT
    cfg = yaml.safe_load((root / "config" / "params.yaml").read_text())
    cal_file = root / "config" / "calibration.yaml"
    cal = yaml.safe_load(cal_file.read_text()) if cal_file.exists() else {}
    cal = cal or {}
    # calibration.yaml holds provenance under 'records'; only the value sections are laid over params
    values = {k: v for k, v in cal.items() if k != "records"}
    cfg = _merge(cfg, values)
    cfg["_calibrated"] = sorted(values)
    rob = cfg.get("robot", {})
    if rob.get("tof_behind_front") is not None:
        # both depths taped from the same front edge, so dx = lens depth - sensor depth; the lens depth may come
        # from the alpha check's fit (calibration.yaml), the sensor depth is a tape
        rob["tof_dx"] = float(rob["lens_behind_front"]) - float(rob["tof_behind_front"])
    return cfg


def write_calibration(values: dict, key: str, record: dict, root: Path | str | None = None) -> Path:
    """Merge one calibration result into config/calibration.yaml.

    values: nested sections to lay over params.yaml, e.g. {'noise': {'sigma_rel': 0.0023}}.
    key, record: provenance kept under records[key] (step, date, inputs, every intermediate number)."""
    path = (Path(root) if root else ROOT) / "config" / "calibration.yaml"
    cal = yaml.safe_load(path.read_text()) if path.exists() else {}
    cal = _merge(cal or {}, values)
    cal.setdefault("records", {})[key] = record
    header = ("# WRITTEN BY THE CALIBRATION SCRIPTS (scripts/calib_*.py, check_alpha.py). Do not edit by hand.\n"
              "# kf_tags.config.load() lays these values over config/params.yaml.\n")
    path.write_text(header + yaml.safe_dump(cal, sort_keys=False))
    return path


# ---------------------------------------------------------------- the noise rules
def sigma_rel(cfg: dict) -> float:
    """N5: the measured sigma_rel, never below sqrt(2)/alpha."""
    floor = math.sqrt(2.0) / float(cfg["camera"]["alpha"])
    v = cfg["noise"].get("sigma_rel")
    return floor if v is None else max(float(v), floor)


def tof_corrected(cfg: dict, r: float) -> float:
    """N6: remove the calibrated bias, bias(r) = c0 + c1 r."""
    c = cfg.get("tof_correction") or {}
    return r - (float(c.get("c0", 0.0)) + float(c.get("c1", 0.0)) * r)


def D_range(cfg: dict, r: float) -> float:
    """K2: the range corrected to the camera, D_r = r_corrected + dx (sensor dx ahead of the camera)."""
    return tof_corrected(cfg, r) + float(cfg["robot"]["tof_dx"])


def sigma_r(cfg: dict, r: float) -> float:
    """N6: the calibrated sigma_r, or DJI's 5 % of the reading."""
    v = cfg["noise"].get("sigma_r")
    return DJI_TOF_FRACTION * r if v is None else float(v)


def sigma_s(cfg: dict, s: float) -> float:
    """N7: the RMS of the three taped drives, or the sheet's assumed 2 % until they exist."""
    v = cfg["noise"].get("sigma_s")
    return SHEET_TRAVEL_FRACTION * abs(s) if v is None else float(v)
