#!/usr/bin/env python3
"""A whole simulated Phase 5 day, following docs/RUN_ON_ROBOT.md with sim/robomaster_sim.py in place of the robot.
Every other piece is the real one: tag_detector, map_node, the launch file and all scripts.

    sim/run_sim.sh                 # wrapper: scratch copy of the repo, this script, results in sim/output/

  1  tape the ToF offset dx (true + tape error)          -> config/params.yaml robot.tof_dx
  2  alpha check: one tag 1.30 m ahead, 5 lateral offsets -> check_alpha.py, --fit --apply
  3  N3-N5: parked at halfway, 250 frames                -> calib_sigma_rel.py
  4  N6: board at 3 taped distances, 50 readings each    -> calib_tof.py, --fit
  5  N7: three drives of ~D/2, taped                     -> launch calib:=true, calib_travel.py, --fit
  6  trials 1..N (trial 1 filmed: save_frames)           -> launch trial:=N
  7  replay.py --lock, THEN the tape (true + error)       -> data/tape.yaml, score.py, figures.py, make_video.py
Every trial folder gets a SIM marker, so these results can never be mixed with real ones.
"""
import argparse
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent


def log(msg):
    print(f'\n=== {msg}', flush=True)


class Day:
    def __init__(self, work, n_trials, seed):
        self.work = work
        self.n = n_trials
        self.world = yaml.safe_load((HERE / 'world.yaml').read_text())
        self.rng = np.random.default_rng(seed)
        self.env = dict(os.environ, PHASE5_ROOT=str(work), PYTHONUNBUFFERED='1')
        self.truth = dict(world=self.world, drives={}, trials={})
        self.py = sys.executable

    def run(self, cmd, timeout=240, check=True):
        print('$ ' + ' '.join(cmd), flush=True)
        r = subprocess.run(cmd, cwd=self.work, env=self.env, timeout=timeout)
        if check and r.returncode != 0:
            raise SystemExit(f'failed ({r.returncode}): {" ".join(cmd)}')
        return r.returncode

    def start(self, cmd):
        print('$ ' + ' '.join(cmd) + ' &', flush=True)
        return subprocess.Popen(cmd, cwd=self.work, env=self.env, start_new_session=True)

    @staticmethod
    def stop(p, timeout=15):
        """SIGINT to the whole process group: `ros2 run` does not take its node down with it."""
        try:
            os.killpg(p.pid, signal.SIGINT)
            p.wait(timeout)
        except subprocess.TimeoutExpired:
            pass
        except ProcessLookupError:
            return
        time.sleep(0.5)
        try:
            os.killpg(p.pid, signal.SIGKILL)                 # anything of the group still alive
        except ProcessLookupError:
            pass

    def sim(self, seed, truth_file, extra=()):
        p = self.start([self.py, str(HERE / 'robomaster_sim.py'), '--seed', str(seed), '--truth-out', str(truth_file),
                        *extra])
        time.sleep(3)
        return p

    def detector(self):
        return self.start(['ros2', 'run', 'rm_tag_map', 'tag_detector', '--ros-args', '-p', f'repo_root:={self.work}'])

    def tape(self, v):
        return float(v + self.rng.normal(0, self.world['tape']['reading_sigma']))

    def parked(self, seed, extra, script, name):
        sim = self.sim(seed, self.work / f'sim_{name}_truth.json', extra)
        det = self.detector()
        try:
            time.sleep(3)
            self.run(script)
        finally:
            self.stop(det)
            self.stop(sim)

    # -------------------------------------------------------------- the day
    def offsets(self):
        log('1: tape the ToF sensor offset dx (sensor face ahead of the lens)')
        dx = self.world['robot']['tof_dx'] + self.rng.normal(0, self.world['tape']['layout_sigma'])
        p = self.work / 'config' / 'params.yaml'
        text = re.sub(r'(?m)^(  tof_dx:\s*)[-+0-9.]+', lambda m: f'{m.group(1)}{dx:.3f}', p.read_text())
        text = re.sub(r'(?m)^(  tof_behind_front:\s*)[-+0-9.]+', r'\1null', text)     # the sim tapes dx directly
        p.write_text(text)
        self.truth['tof_dx_taped'] = dx

    def alpha(self):
        log('2: alpha check, one tag 1.30 m ahead of the chassis front, five lateral offsets')
        for k, left in enumerate((0.60, 0.30, 0.00, -0.30, -0.60)):
            self.parked(10 + k, ['--single-tag', '1.30', f'{left:.2f}'],
                        [self.py, 'scripts/check_alpha.py', '--front', f'{self.tape(1.30):.3f}', '--left',
                         f'{self.tape(left):.3f}', '--frames', '60'], f'alpha_{k}')
        self.run([self.py, 'scripts/check_alpha.py', '--fit', '--apply'])

    def sigma_rel(self):
        log('3: N3-N5, robot parked at halfway')
        self.parked(20, ['--start-x', f'{self.world["layout"]["D"] / 2:.3f}'],
                    [self.py, 'scripts/calib_sigma_rel.py', '--frames', '250'], 'parked_halfway')

    def tof(self):
        log('4: N6, the board at three taped distances from the sensor face')
        lay, rob = self.world['layout'], self.world['robot']
        for k, d in enumerate((1.80, 2.30, 2.80)):
            x0 = lay['D'] - rob['tof_dx'] - d                      # robot centre so the sensor is d from the board
            sim = self.sim(30 + k, self.work / f'sim_tof_{k}_truth.json', ['--start-x', f'{x0:.3f}'])
            try:
                self.run([self.py, 'scripts/calib_tof.py', '--distance', f'{self.tape(d):.3f}'])
            finally:
                self.stop(sim)
        self.run([self.py, 'scripts/calib_tof.py', '--fit'])

    def travel(self):
        log('5: N7, three drives of ~D/2, taped')
        for k in (1, 2, 3):
            tf = self.work / f'sim_drive_{k}_truth.json'
            sim = self.sim(200 + k, tf)
            try:
                self.run(['ros2', 'launch', 'rm_tag_map', 'map.launch.py', f'trial:={k}', 'calib:=true',
                          f'repo_root:={self.work}'], timeout=120)
            finally:
                self.stop(sim)
            t = json.loads(tf.read_text())
            self.truth['drives'][k] = t
            self.run([self.py, 'scripts/calib_travel.py', '--drive', str(k), '--no-launch', '--tape',
                      f'{self.tape(t["travelled_x"]):.4f}'])
        self.run([self.py, 'scripts/calib_travel.py', '--fit'])

    def trials(self):
        for n in range(1, self.n + 1):
            for attempt in range(3):
                log(f'6: trial {n} (attempt {attempt + 1})')
                tf = self.work / f'sim_trial_{n:02d}_truth.json'
                sim = self.sim(100 + 10 * n + attempt, tf)
                frames = ['save_frames:=true'] if n == 1 else []
                try:
                    self.run(['ros2', 'launch', 'rm_tag_map', 'map.launch.py', f'trial:={n}',
                              f'repo_root:={self.work}', *frames], timeout=150, check=False)
                finally:
                    self.stop(sim)
                folder = self.work / 'data' / 'trials' / f'trial_{n:02d}'
                summ = folder / 'summary.json'
                if summ.exists() and json.loads(summ.read_text()).get('valid'):
                    break
                print(f'trial {n} not valid: running it again with the same N (as on the run day)')
            else:
                raise SystemExit(f'trial {n} failed three times')
            self.truth['trials'][n] = json.loads(tf.read_text())
            (folder / 'SIM').write_text('simulated trial (sim/robomaster_sim.py), not robot data\n')

    def finish(self):
        log('7: lock the estimates, THEN tape the tag distances, score, figures, video')
        self.run([self.py, 'scripts/replay.py', '--lock'])
        time.sleep(1.1)
        lay = self.world['layout']
        tape = dict(taped_at=time.strftime('%Y-%m-%d %H:%M'), d12=round(self.tape(abs(lay['y2'])), 4),
                    d13=round(self.tape(abs(lay['y3'])), 4), d23=round(self.tape(abs(lay['y2'] - lay['y3'])), 4),
                    note='SIMULATION: true distances + 2 mm tape noise')
        (self.work / 'data' / 'tape.yaml').write_text(yaml.safe_dump(tape, sort_keys=False))
        self.run([self.py, 'scripts/score.py'])
        self.run([self.py, 'scripts/figures.py'])
        self.run([self.py, 'scripts/make_video.py', '--trial', '1'], timeout=900, check=False)
        (self.work / 'sim_truth.json').write_text(json.dumps(self.truth, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--work', required=True)
    ap.add_argument('--trials', type=int, default=5)
    ap.add_argument('--seed', type=int, default=5)
    ap.add_argument('--skip-calibration', action='store_true', help='trials only (calibration.yaml already there)')
    a = ap.parse_args()
    d = Day(Path(a.work).resolve(), a.trials, a.seed)
    if not a.skip_calibration:
        d.offsets()
        d.alpha()
        d.sigma_rel()
        d.tof()
        d.travel()
    d.trials()
    d.finish()
    print('\nsimulated Phase 5 day complete', flush=True)


if __name__ == '__main__':
    main()
