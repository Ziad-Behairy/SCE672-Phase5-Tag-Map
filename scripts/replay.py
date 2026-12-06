#!/usr/bin/env python3
"""K30: run the filter (K1-K29) on every logged trial with the current calibration, and write the estimates.

    python3 scripts/replay.py               # results/estimates.{csv,json}, printed table
    python3 scripts/replay.py --lock        # ... and FREEZE them: results/estimates_lock.json (sha256, time, config)
    python3 scripts/replay.py --passes 10   # the worked example's 'again and again' (not used for scoring)

The protocol the sheet asks for: all trials, then `--lock`, and only then tape d12, d13, d23 into data/tape.yaml
and run scripts/score.py. score.py refuses tape that is not newer than the lock, and flags any estimate that has
changed since the lock. Nothing here ever reads data/tape.yaml.
"""
import argparse
import csv
import hashlib
import json

from p5common import RESULTS, ROOT, C, now_str
from kf_tags import trial as T

EST_CSV = RESULTS / 'estimates.csv'
EST_JSON = RESULTS / 'estimates.json'
LOCK = RESULTS / 'estimates_lock.json'
TAPE = ROOT / 'data' / 'tape.yaml'
COLS = ['trial', 'sim', 'r_mean', 'D_r', 's_o', 'sigma_r', 'sigma_s', 'sigma_rel', 'n_start_frames', 'n_halfway_frames',
        'D', 'sigma_D', 's', 'y2', 'sigma_y2', 'y3', 'sigma_y3', 'd12', 's12', 'd13', 's13', 'd23', 's23', 'dD', 'ds',
        'mean_d2', 'accepted', 'rejected']


def estimate_all(cfg, passes=1, root=ROOT):
    out = []
    for folder in T.trial_folders(root):
        summ = T.load_summary(folder)
        if not summ.get('valid'):
            print(f'{folder.name}: not valid ({summ.get("reason")}), skipped')
            continue
        res = T.estimate(folder, cfg, passes=passes).as_dict()
        res['sim'] = (folder / 'SIM').exists()
        out.append(res)
    return out


def write(rows):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(EST_CSV, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(COLS)
        for r in rows:
            w.writerow([r['trial'], int(r['sim'])] + [f'{r[c]:.6f}' if isinstance(r[c], float) else r[c]
                                                      for c in COLS[2:]])
    EST_JSON.write_text(json.dumps(rows, indent=2))


def digest(path=EST_CSV):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--lock', action='store_true')
    ap.add_argument('--force', action='store_true', help='re-lock although data/tape.yaml exists')
    ap.add_argument('--passes', type=int, default=1)
    a = ap.parse_args()
    cfg = C.load()
    rows = estimate_all(cfg, a.passes)
    if not rows:
        raise SystemExit('no valid trial in data/trials/')
    if a.passes == 1:
        write(rows)
    print(f'{"trial":10} {"r":>7} {"D_r":>7} {"s_o":>7} {"D":>7} {"sD":>6} {"s":>7} {"d12":>7} {"d13":>7} {"d23":>7} '
          f'{"dD mm":>7} {"ds mm":>7} {"d2":>5} {"rej":>4}')
    for r in rows:
        print(f'{r["trial"]:10} {r["r_mean"]:7.4f} {r["D_r"]:7.4f} {r["s_o"]:7.4f} {r["D"]:7.4f} {r["sigma_D"]:6.4f} '
              f'{r["s"]:7.4f} {r["d12"]:7.4f} {r["d13"]:7.4f} {r["d23"]:7.4f} {1000 * r["dD"]:+7.1f} '
              f'{1000 * r["ds"]:+7.1f} {r["mean_d2"]:5.2f} {r["rejected"]:4d}')
    print(f'\nsigma_rel {1000 * C.sigma_rel(cfg):.3f} mrad, calibrated: {", ".join(cfg["_calibrated"]) or "nothing"}')
    if a.passes != 1:
        print('(--passes != 1: printed only, results/ not written)')
        return
    print(f'{EST_CSV}')
    if a.lock:
        if TAPE.exists() and not a.force:
            raise SystemExit(f'{TAPE} already exists: locking now would not prove the estimates came first')
        lock = dict(locked_at=now_str(), sha256=digest(), trials=[r['trial'] for r in rows],
                    camera=cfg['camera'], noise=cfg['noise'], tof_correction=cfg['tof_correction'],
                    tof_dx=cfg['robot']['tof_dx'])
        LOCK.write_text(json.dumps(lock, indent=2))
        print(f'LOCKED {len(rows)} trials at {lock["locked_at"]}: {LOCK}\n'
              f'NEXT: now tape d12, d13, d23 between the tag centres, write data/tape.yaml '
              f'(copy data/tape.example.yaml), then python3 scripts/score.py')


if __name__ == '__main__':
    main()
