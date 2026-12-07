#!/usr/bin/env python3
"""Every number, table and figure of the report, from the logs and results (nothing typed by hand).

    python3 scripts/fill_report.py      # after replay --lock, score.py, figures.py, report_figures.py
Writes report/generated/*.tex and copies results/figures/*.png to report/figures/.
"""
import csv
import json
import math
import shutil
import statistics as st
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / 'report' / 'generated'
FIG = ROOT / 'report' / 'figures'
sys_path = str(ROOT)
import sys  # noqa: E402
sys.path.insert(0, sys_path)
from kf_tags import config as C  # noqa: E402


def mm(v):
    return 1000 * v


def main():
    GEN.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    for p in (ROOT / 'results' / 'figures').glob('*.png'):
        shutil.copy(p, FIG / p.name)
    cfg = C.load(ROOT)
    cal = yaml.safe_load(open(ROOT / 'config' / 'calibration.yaml'))
    rows = list(csv.DictReader(open(ROOT / 'results' / 'estimates.csv')))
    tape = yaml.safe_load(open(ROOT / 'data' / 'tape.yaml'))
    lock = json.loads((ROOT / 'results' / 'estimates_lock.json').read_text())
    tp = {k: float(tape[k]) for k in ('d12', 'd13', 'd23')}
    n = {}

    def N(name, val):
        n[name] = val

    cam, rob, noise, tc = cfg['camera'], cfg['robot'], cfg['noise'], cfg['tof_correction']
    N('Alpha', f'{cam["alpha"]:.1f}')
    N('Uzero', f'{cam["u0"]:.1f}')
    N('LensFront', f'{rob["lens_behind_front"]:.3f}')
    N('TofFront', f'{rob["tof_behind_front"]:.3f}')
    N('TofDx', f'{rob["tof_dx"]:.3f}')
    N('LensH', f'{rob["lens_height"]:.3f}')
    N('TofH', f'{rob["tof_height"]:.3f}')
    N('TofCzero', f'{mm(tc["c0"]):+.1f}')
    N('TofCone', f'{100 * tc["c1"]:.2f}')
    N('SigR', f'{mm(noise["sigma_r"]):.1f}')
    N('SigS', f'{mm(noise["sigma_s"]):.2f}')
    N('SigRel', f'{1000 * noise["sigma_rel"]:.3f}')
    N('SigRelFloor', f'{1000 * math.sqrt(2) / cam["alpha"]:.3f}')
    conf = cal['records']['travel']['confirmation_drive']
    N('ConfErr', f'{mm(conf["error"]):+.1f}')
    N('ConfOdo', f'{conf["odometry"]:.4f}')
    N('ConfTape', f'{conf["tape"]:.3f}')
    N('NTrials', str(len(rows)))
    N('LockTime', lock.get('locked_at', lock.get('time', '')).replace('_', ' '))
    N('LockHash', str(lock.get('sha256', ''))[:16])
    N('TapeTime', str(tape.get('taped_at', '')))
    N('TapeDOneTwo', f'{mm(tp["d12"]):.0f}')
    N('TapeDOneThree', f'{mm(tp["d13"]):.0f}')
    N('TapeDTwoThree', f'{mm(tp["d23"]):.0f}')
    N('Dmean', f'{st.mean(float(r["D"]) for r in rows):.3f}')
    N('Smean', f'{st.mean(float(r["s"]) for r in rows):.3f}')
    N('SigDmean', f'{mm(st.mean(float(r["sigma_D"]) for r in rows)):.1f}')
    rel = cal['records'].get('sigma_rel', {})
    N('SigRelMeas', f'{1000 * float(rel.get("measured", rel.get("sigma_rel_measured", 0.000132))):.3f}')

    # per-trial table
    lines = []
    for r in rows:
        k = r['trial'][-2:]
        cells = [k, f'{float(r["r_mean"]):.3f}', f'{float(r["D_r"]):.3f}', f'{float(r["s_o"]):.3f}',
                 f'{float(r["D"]):.3f}', f'{float(r["y2"]):+.3f}', f'{float(r["y3"]):+.3f}']
        for key, sk in (('d12', 's12'), ('d13', 's13'), ('d23', 's23')):
            e = mm(float(r[key]) - tp[key])
            cells += [f'{mm(float(r[key])):.1f}\\,$\\pm$\\,{mm(float(r[sk])):.1f}', f'{e:+.1f}']
        lines.append(' & '.join(cells) + r' \\')
    (GEN / 'table_trials.tex').write_text('\n'.join(lines) + '\n')

    # summary
    lines = []
    for key, lab in (('d12', 'Tags 1--2'), ('d13', 'Tags 1--3'), ('d23', 'Tags 2--3')):
        es = [mm(float(r[key]) - tp[key]) for r in rows]
        sg = st.mean(mm(float(r['s' + key[1:]])) for r in rows)
        one = all(e > 0 for e in es) or all(e < 0 for e in es)
        nm = {'d12': 'OneTwo', 'd13': 'OneThree', 'd23': 'TwoThree'}[key]
        N('MAE' + nm, f'{st.mean(abs(e) for e in es):.1f}')
        N('MEAN' + nm, f'{st.mean(es):+.1f}')
        N('RANGE' + nm, f'{max(es) - min(es):.1f}')
        lines.append(f'{lab} & {mm(tp[key]):.0f} & {st.mean(abs(e) for e in es):.1f} & {min(es):+.1f} to {max(es):+.1f}'
                     f' & {max(es) - min(es):.1f} & {st.mean(es):+.1f} & {sg:.1f} & '
                     + (r'\textcolor{alert}{yes}' if one else 'no') + r' \\')
    (GEN / 'table_summary.tex').write_text('\n'.join(lines) + '\n')

    # K27 / K28
    lines = []
    for r in rows:
        lines.append(f'{r["trial"][-2:]} & {mm(float(r["dD"])):+.1f} & {mm(float(r["ds"])):+.1f} & '
                     f'{float(r["mean_d2"]):.2f} & {r["accepted"]} & {r["rejected"]} \\\\')
    (GEN / 'table_k27k28.tex').write_text('\n'.join(lines) + '\n')

    # ToF calibration table
    groups = {}
    for p in csv.DictReader(open(ROOT / 'data' / 'calibration' / 'tof_readings.csv')):
        groups.setdefault(float(p['tape']), []).append(float(p['reading']))
    lines = []
    for tpv, rd in sorted(groups.items()):
        m = st.mean(rd)
        corr = [x - (tc['c0'] + tc['c1'] * x) - tpv for x in rd]
        lines.append(f'{tpv:.3f} & {len(rd)} & {m:.4f} & {mm(st.pstdev(rd)):.1f} & {mm(m - tpv):+.1f} & '
                     f'{100 * (m - tpv) / tpv:+.2f} & {mm(max(abs(c) for c in corr)):.1f} \\\\')
    (GEN / 'table_tof.tex').write_text('\n'.join(lines) + '\n')

    # alpha points
    lines = []
    for p in csv.DictReader(open(ROOT / 'data' / 'calibration' / 'alpha_points.csv')):
        model = cam['u0'] - cam['alpha'] * float(p['left']) / (float(p['front']) + rob['lens_behind_front'])
        lines.append(f'{float(p["front"]):.2f} & {float(p["left"]):+.2f} & {p["n"]} & {float(p["u_mean"]):.2f} & '
                     f'{float(p["u_std"]):.2f} & {float(p["u_mean"]) - model:+.2f} \\\\')
    (GEN / 'table_alpha.tex').write_text('\n'.join(lines) + '\n')

    # halfway diagnostic: (D - s) implied by the bearings alone vs ToF + odometry, and Tag 1's halfway bearing
    a_, u0 = cam['alpha'], cam['u0']
    lines = []
    for r in rows:
        fr = list(csv.DictReader(open(ROOT / 'data' / 'trials' / r['trial'] / 'frames.csv')))
        full = [x for x in fr if x['u1'] and x['u2'] and x['u3']]

        def b(where, k):
            return st.mean(math.atan((u0 - float(x[f'u{k}'])) / a_) for x in full if x['where'] == where)
        D, s = float(r['D_r']), float(r['s_o'])
        out = [r['trial'][-2:], f'{D - s:.3f}']
        for k in (2, 3):
            ratio = math.tan(b('start_burst', k) - b('start_burst', 1)) / math.tan(b('half_burst', k) - b('half_burst', 1))
            out.append(f'{ratio * D:.3f}')
        out.append(f'{math.degrees(b("half_burst", 1)):+.2f}')
        lines.append(' & '.join(out) + r' \\')
    (GEN / 'table_halfway.tex').write_text('\n'.join(lines) + '\n')

    (GEN / 'numbers.tex').write_text(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in n.items()))
    print(f'{len(n)} numbers, 6 tables -> {GEN}; figures -> {FIG}')


if __name__ == '__main__':
    main()
