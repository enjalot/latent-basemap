"""Run the bounded normalization family after the existing GPU preparation queue."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from common import ROOT, disk_guard, sha256, write_json
from prepare_normalization import CAMPAIGN, STUDY


def run():
    plan = json.loads((STUDY / 'contract.json').read_text())
    execution = json.loads((STUDY / 'execution-contract.json').read_text())
    if execution['contract_sha256'] != sha256(STUDY / 'contract.json'):
        raise ValueError('Changed normalization study')
    here = Path(__file__).resolve().parent
    if execution['manifest_sha256'] != sha256(here / 'manifest.json'):
        raise ValueError('Changed frozen manifest')
    manifest = json.loads((here / 'manifest.json').read_text())
    deadline = datetime.fromisoformat(plan['deadline_utc'].replace('Z', '+00:00')).timestamp()
    children, failures, stages = {}, [], []
    stopped = False
    def stop(*args):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    def in_time(limit=deadline):
        return time.time() < min(deadline, limit) and not stopped
    def status(state, **kw):
        write_json(STUDY / 'progress.json', {'status': state, 'pid': os.getpid(),
            'updated_utc': datetime.now(timezone.utc).isoformat(), 'failures': failures,
            'stages': stages, 'children': {name: {'pid': child.pid, 'returncode': child.poll()}
                for name, child in children.items()}, **kw})
    def resource_reason():
        available = next(int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))
        if available < 16 * 2**30:
            return 'host_memory_floor'
        try:
            disk_guard(ROOT)
        except RuntimeError:
            return 'disk_floor'
        return None
    def terminate(child, urgent=False):
        if child.poll() is None:
            child.kill() if urgent else child.terminate()
            try:
                child.wait(timeout=45)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait()
    def launch(name, script, arguments=()):
        for filename, digest in manifest.items():
            if sha256(here / filename) != digest:
                raise ValueError('Changed frozen normalization code')
        if resource_reason():
            raise RuntimeError('Resource floor prevents admission')
        env = {**os.environ, 'PYTHONPATH': '/home/enjalot/code/latent-basemap',
               'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'}
        with (STUDY / f'{name}.log').open('a') as log:
            child = subprocess.Popen([sys.executable, '-u', str(here / script), *arguments], stdout=log,
                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env)
        children[name] = child
        return child
    def stage(name, arguments, expected, stage_deadline):
        if expected.exists():
            return True
        if not in_time(stage_deadline):
            return False
        start = time.monotonic()
        child = launch(name, 'campaign_normalization.py', arguments)
        reason = None
        while child.poll() is None and in_time(stage_deadline):
            reason = resource_reason()
            if reason:
                terminate(child, urgent=True); break
            status('running_gpu_stage', stage=name); time.sleep(2)
        terminate(child)
        stages.append({'stage': name, 'returncode': child.returncode, 'resource_stop_reason': reason,
            'controller_observed_seconds': time.monotonic() - start,
            'timing_note': 'Includes startup and up to2s completion observation delay'})
        if reason or child.returncode or not expected.exists():
            failures.append(stages[-1]); return False
        return True
    def terminal(reason):
        write_json(STUDY / 'gpu-queue-terminal.json', {'status': 'terminal', 'reason': reason,
            'failures': failures, 'stages': stages, 'updated_utc': datetime.now(timezone.utc).isoformat()})
    try:
        while in_time():
            large = CAMPAIGN / 'large-tsne-2m-v1'
            if (large / 'gpu-queue-complete.json').exists():
                break
            parent = json.loads((large / 'progress.json').read_text())
            if parent['status'] == 'preparation_failed':
                job = parent.get('children', {}).get('graph-and-placement')
                if job and job['returncode'] is not None:
                    write_json(STUDY / 'admission-note.json', {'reason': 'Independent normalization work follows an exited large-graph failure', 'prior': parent})
                    break
            if parent['status'] in ['dependency_failed', 'stopped_by_signal', 'deadline_reached']:
                status('dependency_incomplete', dependency=parent); return
            status('waiting_for_large_anchor_gpu_preparation'); time.sleep(15)
        if not in_time():
            status('stopped_by_signal' if stopped else 'deadline_reached'); return
        # Independent admission check: the primary user-requested runs must already have exited successfully.
        primary = json.loads((CAMPAIGN / 'progress.json').read_text())
        for dimension in [2, 3]:
            job = primary.get('children', {}).get(f'dose-{dimension}d-1000000')
            if not job or job['returncode'] != 0 or not (CAMPAIGN / f'dose/constant-{dimension}d/u1000000/complete.json').exists():
                raise ValueError('Primary1M dependency not complete')
        disk_guard(ROOT, plan['additional_storage_plan_gib'] * 2**30)
        window_path = STUDY / 'gpu-window.json'
        if not window_path.exists():
            start = time.time()
            write_json(window_path, {'start_timestamp': start,
                'deadline_timestamp': min(deadline, start + plan['gpu_program_cap_seconds']),
                'contract_sha256': sha256(STUDY / 'contract.json'),
                'policy': 'One shared4h window including all canaries, setup, failed attempts and production; never renewed'})
        window = json.loads(window_path.read_text())
        if window['contract_sha256'] != sha256(STUDY / 'contract.json'):
            raise ValueError('Program window changed')
        limit = window['deadline_timestamp']
        import torch
        import native
        rates, sampler_states, audits = [], {}, []
        for dimension in [2, 3]:
            for arm in plan['arms']:
                names = {kind: f'canary-{arm}-{dimension}d-{kind}' for kind in ['resume', 'full']}
                base = ['--dimension', str(dimension), '--arm', arm, '--target', '200128', '--no-project']
                for kind, stop_at in [('resume', 200064), ('resume', None), ('full', None)]:
                    folder = STUDY / 'fits' / names[kind]
                    arguments = [*base, '--name', names[kind]] + (['--stop-at', str(stop_at)] if stop_at else [])
                    expected = folder / ('checkpoint.pt' if stop_at else 'u0200128/complete.json')
                    if not stage(f'{names[kind]}-{stop_at or 200128}', arguments, expected, limit):
                        terminal('restart_stage_incomplete'); status('restart_incomplete'); return
                    if stop_at and not (folder / 'checkpoint64.pt').exists():
                        saved = torch.load(expected, map_location='cpu', weights_only=False)
                        if saved['completed_total'] != 200064:
                            raise ValueError('Split restart did not stop after64 updates')
                        os.link(expected, folder / 'checkpoint64.pt')
                        del saved
                states = [torch.load(STUDY / 'fits' / names[kind] / 'checkpoint.pt', map_location='cpu', weights_only=False)
                          for kind in ['resume', 'full']]
                if not native.equal_state(*states):
                    raise ValueError(f'Full-state restart mismatch: {arm}/{dimension}')
                state = states[1]
                if arm == 'learned_logit':
                    group = state['optimizer']['param_groups'][1]
                    scalar = state['optimizer']['state'][group['params'][0]]
                    if float(state['beta']) == 0 or float(scalar['step']) != 128 or float(scalar['exp_avg_sq']) <= 0 or group['weight_decay'] != 0:
                        raise ValueError('Learned normalizer was inactive or misconfigured')
                elif float(state['beta']) != 0 or len(state['optimizer']['param_groups']) != 1:
                    raise ValueError('Fixed-normalizer state changed')
                if dimension in sampler_states:
                    if not torch.equal(sampler_states[dimension], state['generator']):
                        raise ValueError('Matched arms used different sampler advancement')
                else:
                    sampler_states[dimension] = state['generator'].clone()
                full = STUDY / 'fits' / names['full'] / 'u0200128/complete.json'
                receipt = json.loads(full.read_text())
                rate = receipt['segment_successful_updates'] / receipt['fit_seconds']
                rates.append(rate)
                audits.append({'arm': arm, 'dimension': dimension, 'status': 'passed', 'exact_full_state_restart': True,
                    'beta': float(state['beta']), 'sampler_state_equal_across_arms': True,
                    'updates_per_second': rate, 'full_receipt_sha256': sha256(full),
                    'checkpoint64_sha256': sha256(STUDY / 'fits' / names['resume'] / 'checkpoint64.pt')})
                write_json(STUDY / 'restart-audits.json', {'status': 'passed_so_far', 'arms': audits})
                del state, states
        forecast = sum(100000 / rate for rate in rates) * 1.15 + 600
        available = limit - time.time()
        write_json(STUDY / 'runtime-admission.json', {'status': 'passed' if forecast <= available else 'insufficient_time',
            'required_seconds': forecast, 'available_seconds': available, 'rates': rates,
            'formula': 'Sum100K/each128-step full-canary rate, plus15percent and600s fixed overhead',
            'all_six_full_doses_required': True, 'restart_audits_sha256': sha256(STUDY / 'restart-audits.json')})
        if forecast > available:
            terminal('insufficient_time_for_all_registered_doses'); status('runtime_admission_failed'); return
        scorer = launch('score-watch', 'campaign_normalization_score.py')
        done = True
        for target in plan['milestones_total_updates']:
            for dimension in [2, 3]:
                for arm in plan['arms']:
                    expected = STUDY / f'fits/{arm}-{dimension}d/u{target:07d}/complete.json'
                    args = ['--dimension', str(dimension), '--arm', arm, '--target', str(target)]
                    if not stage(f'{arm}-{dimension}d-{target}', args, expected, limit):
                        done = False; break
                if not done:
                    break
            if not done:
                break
        terminal('all_production_stages_complete' if done else 'production_incomplete')
        while scorer.poll() is None and in_time():
            reason = resource_reason()
            if reason:
                terminate(scorer, urgent=True); failures.append({'stage': 'scoring', 'reason': reason}); break
            status('gpu_queue_terminal_cpu_scoring'); time.sleep(5)
        terminate(scorer)
        comparison = STUDY / 'comparison.json'
        score_state = json.loads((STUDY / 'scoring-progress.json').read_text()) if (STUDY / 'scoring-progress.json').exists() else {}
        complete = comparison.exists() and json.loads(comparison.read_text())['status'] == 'complete'
        status('complete' if done and complete and not failures and not score_state.get('failures') and scorer.returncode == 0 else 'incomplete')
    except BaseException as exc:
        failures.append({'stage': 'controller', 'error': repr(exc)})
        terminal('controller_failure'); status('failed')
        raise
    finally:
        for child in children.values():
            terminate(child)


if __name__ == '__main__':
    run()
