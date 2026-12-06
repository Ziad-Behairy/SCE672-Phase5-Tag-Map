#!/usr/bin/env python3
"""Score the locked estimates against the tape (sheet: Experimental evaluation).

    python3 scripts/score.py        # needs results/estimates_lock.json and data/tape.yaml

Per trial and pair: signed error = estimate - tape, and error / sigma (is the reported uncertainty honest?).
Per pair: MAE, range of errors (min..max), mean signed error, and whether all errors share a sign (then the cause
is a scale error from the range or the odometry, not noise, and averaging will not remove it).
Writes results/scores.csv, results/table.md, results/summary.json.
"""
import csv
import json
import os
import time

import yaml

from p5common import RESULTS, ROOT
from replay import EST_CSV, EST_JSON, LOCK, TAPE, digest

PAIRS = ('d12', 'd13', 'd23')
SIG = {'d12': 's12', 'd13': 's13', 'd23': 's23'}
LABEL = {'d12': 'Tags 1-2', 'd13': 'Tags 1-3', 'd23': 'Tags 2-3'}


def score(rows, tape):
    per_trial = []
    for r in rows:
        t = {**{p: float(tape[p]) for p in PAIRS}, **(tape.get('per_trial') or {}).get(r['trial'], {})}
        e = {p: r[p] - t[p] for p in PAIRS}
        per_trial.append(dict(trial=r['trial'], **{f'{p}_est': r[p] for p in PAIRS}, **{f'{p}_sigma': r[SIG[p]] for p in PAIRS},
                              **{f'{p}_tape': t[p] for p in PAIRS}, **{f'{p}_err': e[p] for p in PAIRS},
                              **{f'{p}_z': e[p] / r[SIG[p]] for p in PAIRS}))
    stats = {}
    for p in PAIRS:
        errs = [x[f'{p}_err'] for x in per_trial]
        n = len(errs)
        same = all(v > 0 for v in errs) or all(v < 0 for v in errs)
        stats[p] = dict(n=n, mae=sum(abs(v) for v in errs) / n, min=min(errs), max=max(errs),
                        range=max(errs) - min(errs), mean_signed=sum(errs) / n, same_sign=same,
                        rms_z=(sum(x[f'{p}_z'] ** 2 for x in per_trial) / n) ** 0.5)
    return per_trial, stats


def markdown(per_trial, stats, rows):
    mm = 1000
    lines = ['| Trial | r (m) | s_o (m) | D (m) | y2 (m) | y3 (m) | ' + ' | '.join(
        f'{LABEL[p]} est ± σ (mm) | tape | error' for p in PAIRS) + ' |',
        '|' + '---|' * (6 + 3 * len(PAIRS))]
    by = {r['trial']: r for r in rows}
    for x in per_trial:
        r = by[x['trial']]
        lines.append(f'| {x["trial"].replace("trial_", "")} | {r["r_mean"]:.3f} | {r["s_o"]:.3f} | {r["D"]:.3f} | '
                     f'{r["y2"]:+.3f} | {r["y3"]:+.3f} | ' + ' | '.join(
                         f'{mm * x[f"{p}_est"]:.1f} ± {mm * x[f"{p}_sigma"]:.1f} | {mm * x[f"{p}_tape"]:.1f} | '
                         f'{mm * x[f"{p}_err"]:+.1f}' for p in PAIRS) + ' |')
    lines += ['', '| Pair | MAE (mm) | Range of errors (mm) | Mean signed error (mm) | All one sign? | RMS(error/σ) |',
              '|---|---|---|---|---|---|']
    for p in PAIRS:
        s = stats[p]
        lines.append(f'| {LABEL[p]} | {mm * s["mae"]:.1f} | {mm * s["min"]:+.1f} … {mm * s["max"]:+.1f} '
                     f'({mm * s["range"]:.1f}) | {mm * s["mean_signed"]:+.1f} | {"yes" if s["same_sign"] else "no"} | '
                     f'{s["rms_z"]:.2f} |')
    return '\n'.join(lines) + '\n'


def main():
    if not LOCK.exists():
        raise SystemExit('no results/estimates_lock.json: run   python3 scripts/replay.py --lock   BEFORE taping')
    if not TAPE.exists():
        raise SystemExit(f'no {TAPE}: copy data/tape.example.yaml and fill in the taped distances (m)')
    lock = json.loads(LOCK.read_text())
    locked_at = time.mktime(time.strptime(lock['locked_at'], '%Y-%m-%d %H:%M:%S'))
    if os.path.getmtime(TAPE) < locked_at:
        raise SystemExit(f'{TAPE} is older than the lock ({lock["locked_at"]}): the tape must come after the estimates')
    intact = digest(EST_CSV) == lock['sha256']
    if not intact:
        print('WARNING: results/estimates.csv has changed since the lock (calibration or code changed after it).\n'
              '         The scores below are NOT the locked ones; say so in the report.')
    rows = json.loads(EST_JSON.read_text())
    tape = yaml.safe_load(TAPE.read_text())
    per_trial, stats = score(rows, tape)
    with open(RESULTS / 'scores.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_trial[0]))
        w.writeheader()
        w.writerows(per_trial)
    md = markdown(per_trial, stats, rows)
    (RESULTS / 'table.md').write_text(md)
    (RESULTS / 'summary.json').write_text(json.dumps(dict(lock=lock, lock_intact=intact, tape=tape, pairs=stats,
                                                          trials=per_trial), indent=2))
    print(md)
    for p in PAIRS:
        if stats[p]['same_sign']:
            print(f'{LABEL[p]}: all {stats[p]["n"]} errors share a sign -> a scale error (range or odometry), not noise')
    print(f'{RESULTS / "table.md"}   (lock {"intact" if intact else "BROKEN"})')


if __name__ == '__main__':
    os.chdir(ROOT)
    main()
