"""Execute a finite committed completion manifest, one process per GPU.

Adopts an existing owned training process without interrupting it. Never retries
failed runs, changes training settings, or accesses test data.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[4]
PHASE = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / 'outputs/phase5'


def read(path):
    return json.loads(path.read_text())


def validate_manifest(manifest):
    jobs = [job for lane in manifest['lanes'] for job in lane['jobs']]
    names = [job['name'] for job in jobs]
    if len(names) != len(set(names)):
        raise ValueError('duplicate job identifiers')
    if len({lane['gpu'] for lane in manifest['lanes']}) != len(manifest['lanes']):
        raise ValueError('multiple lanes share a GPU')
    for job in jobs:
        if not set(job.get('requires', [])).issubset(names):
            raise ValueError('unknown prerequisite')
        if job['script'] not in ['train_legacy.py', 'train_modern.py']:
            raise ValueError('unexpected executable')
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol-commit')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    path = PHASE / 'PARALLEL_COMPLETION_PROTOCOL.json'
    manifest = read(path)
    jobs = validate_manifest(manifest)
    if args.dry_run:
        print(json.dumps({'jobs': len(jobs), 'unique': True, 'gpu_lanes': [l['gpu'] for l in manifest['lanes']],
                          'training_started': False}))
        return
    if not args.protocol_commit:
        raise ValueError('committed protocol required')
    for source in [path, Path(__file__)] + [PHASE / 'scripts' / s for s in manifest['runner_sha256']]:
        committed = subprocess.check_output(['git', 'show', args.protocol_commit + ':' + str(source.relative_to(ROOT))], cwd=ROOT)
        if committed != source.read_bytes():
            raise ValueError('source differs from protocol commit: ' + str(source))
    for script, expected in manifest['runner_sha256'].items():
        if hashlib.sha256((PHASE / 'scripts' / script).read_bytes()).hexdigest() != expected:
            raise ValueError('training implementation changed')
    from resources import wait_idle
    singleton = (OUTPUT / 'parallel_completion.lock').open('a')
    fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
    guard = threading.Lock()
    status = {'protocol_commit': args.protocol_commit, 'pid': os.getpid(),
              'jobs': {j['name']: {'status': 'PENDING'} for j in jobs}}
    by_name = {j['name']: j for j in jobs}

    def update(name, state, **extra):
        with guard:
            status['jobs'][name] = dict(status=state, **extra)
            status['updated_unix'] = time.time()
            target = OUTPUT / 'parallel_completion_status.json'
            tmp = target.with_suffix('.tmp')
            tmp.write_text(json.dumps(status, indent=2) + '\n')
            tmp.replace(target)
        print(json.dumps({'run': name, 'status': state, **extra}), flush=True)

    def summary_path(job):
        return OUTPUT / job['family'] / job['name'] / 'summary.json'

    def verified(job):
        path = summary_path(job)
        if not path.exists():
            return False
        result = read(path)
        if result['status'] != 'COMPLETE' or any(result['config'][k] != v for k, v in job['expected'].items()):
            raise ValueError('completed run differs from frozen specification: ' + job['name'])
        return True

    def await_process_exit(pid, name):
        process = Path('/proc') / str(pid)
        while process.exists():
            try:
                state = (process / 'stat').read_text().split(') ', 1)[1].split()[0]
                argv = (process / 'cmdline').read_bytes().split(b'\0')
                if state == 'Z' or name.encode() not in argv:
                    break
            except FileNotFoundError:
                break
            time.sleep(10)

    def lane_worker(lane):
        for job in lane['jobs']:
            name = job['name']
            try:
                if verified(job):
                    prior = read(OUTPUT / 'accounting.json')['runs'].get(name)
                    if prior and name in manifest['adopt_allowed']:
                        await_process_exit(prior['pid'], name)
                    update(name, 'COMPLETE_REUSED', gpu=lane['gpu'])
                    continue
                for dep in job.get('requires', []):
                    update(name, 'WAITING_FOR_SMOKE', prerequisite=dep, gpu=lane['gpu'])
                    while not verified(by_name[dep]):
                        if status['jobs'][dep]['status'] in ['FAILED', 'BLOCKED']:
                            raise RuntimeError('prerequisite failed: ' + dep)
                        time.sleep(15)
                ledger = read(OUTPUT / 'accounting.json')['runs'].get(name)
                if ledger:
                    if ledger['status'] != 'RUNNING' or name not in manifest['adopt_allowed']:
                        raise RuntimeError('existing incomplete run will not be overwritten: ' + name)
                    pid = ledger['pid']
                    argv = (Path('/proc') / str(pid) / 'cmdline').read_bytes().split(b'\0')
                    if name.encode() not in argv or not any(x.endswith(b'/train_legacy.py') for x in argv):
                        raise RuntimeError('adopted process identity differs')
                    update(name, 'ADOPTED_RUNNING', pid=pid, gpu=ledger['gpu'])
                    await_process_exit(pid, name)
                    if not verified(job):
                        raise RuntimeError('adopted run ended without complete matching summary')
                    update(name, 'COMPLETE_ADOPTED', gpu=ledger['gpu'])
                    continue
                if (OUTPUT / job['family'] / name).exists():
                    raise RuntimeError('incomplete directory exists; inspect instead of retrying')
                update(name, 'WAITING_FOR_IDLE_GPU', gpu=lane['gpu'])
                wait_idle(lane['gpu'])
                cmd = [sys.executable, '-u', str(PHASE / 'scripts' / job['script']), '--gpu', str(lane['gpu'])] + job['args']
                env = os.environ.copy()
                env['PYTHONPATH'] = str(OUTPUT / 'python_deps')
                env['OMP_NUM_THREADS'] = '4'
                with (OUTPUT / 'launcher_logs' / (name + '.log')).open('a') as stream:
                    child = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
                    update(name, 'RUNNING', pid=child.pid, gpu=lane['gpu'])
                    if child.wait() != 0:
                        raise RuntimeError('training exited unsuccessfully; no automatic retry')
                if not verified(job):
                    raise RuntimeError('missing completed endpoint')
                update(name, 'COMPLETE', gpu=lane['gpu'])
            except Exception as exc:
                update(name, 'FAILED', error=str(exc), gpu=lane['gpu'])
                for later in lane['jobs'][lane['jobs'].index(job)+1:]:
                    update(later['name'], 'BLOCKED', prerequisite=name, gpu=lane['gpu'])
                return

    with ThreadPoolExecutor(max_workers=len(manifest['lanes'])) as pool:
        list(pool.map(lane_worker, manifest['lanes']))
    wt2 = [j for j in jobs if j['family'] == 'runs']
    if all(verified(j) for j in wt2):
        result = read(PHASE / 'wt2_confirmation_lock.json')
        result.update(status='COMPLETE_DEV_ENDPOINTS_NO_TEST', execution='parallel completion; unchanged configurations')
        (PHASE / 'wt2_confirmation_status.json').write_text(json.dumps(result, indent=2) + '\n')
    controls = [j for j in jobs if j['name'].startswith('qwen_s42_ablation_')]
    result = dict(training_complete=all(verified(j) for j in controls),
                  test_access=False, protocol_commit=args.protocol_commit,
                  runs=[j['name'] for j in controls], evaluation_and_analysis_pending=True)
    (PHASE / 'modern_priority_controls_status.json').write_text(json.dumps(result, indent=2) + '\n')
    print('PARALLEL_COMPLETION_FINISHED; inspect all job statuses; no test accessed', flush=True)


if __name__ == '__main__':
    main()
