"""Inspect the now-terminal parent before admitting a separate continuation."""
import importlib.metadata
import pickle
import signal
from threadpoolctl import threadpool_limits
import sys
sys.path.insert(0, '/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-3d-completion-code-v1')
from tsne_completion_common import *


def run():
    started = time.monotonic(); plan = qualified()
    output = STUDY/'terminal-parent-review.json'
    if output.exists():
        raise FileExistsError('Preserve the existing terminal review')
    check = Guard('parent-review', min(time.time()+180, DEADLINE), rss_gib=16)
    for token in plan['baseline_processes']:
        assert not still_live(token)
    controller = read(BASELINE/'progress.json'); terminal = read(BASELINE/'fit-queue-terminal.json')
    assert controller['status'] == 'incomplete' and terminal['missing_full_fits'] == [3]
    assert all(item['returncode'] == 0 for item in controller['children'].values())
    assert all(process_token(item['pid']) is None for item in controller['children'].values())
    assert process_token(controller['pid']) is None
    progress = read(PARENT/'progress.json'); window = read(BASELINE/'fit-window.json')
    assert progress['status'] == 'checkpointed' and progress['reason'] in ['signal', 'shared_fit_time_cap_or_campaign_deadline']
    grace = datetime.fromisoformat(progress['updated_utc']).timestamp()-window['deadline_timestamp']
    assert 0 <= grace <= 45, 'Outside original controller termination grace'
    assert not (PARENT/'complete.json').exists()
    summary = read(BASELINE/'summary.json')
    assert summary['available_scored_snapshots'] == 5 and not summary['failures']
    path = PARENT/'state.pkl'; before = path.stat()
    digest = sha256(path); check(stage='loading_stable_parent')
    with path.open('rb') as stream:
        saved = pickle.load(stream)
    assert saved['binding'] == read(PARENT/'contract.json')
    assert saved['completed_iterations'] == progress['completed_iterations']
    assert saved['binding']['openTSNE_version'] == importlib.metadata.version('openTSNE')
    assert saved['binding']['numpy_version'] == np.__version__
    log = (BASELINE/'fit-3d.log').read_text()
    assert log.startswith((STUDY/'parent-log-prefix.txt').read_text())
    assert log.count('===> Calculating PCA-based initialization...') == 1
    accounting = decode_saved_count(log, saved['completed_iterations'])
    for i, call in enumerate(accounting['calls']):
        exaggeration = 12 if i < 5 else 1
        assert call['exaggeration'] == exaggeration
        assert abs(call['learning_rate_printed']-2000000/exaggeration) < .0051
    embedding = saved['embedding']; assert embedding.shape == (2000000, 3)
    for array in [np.asarray(embedding), embedding.optimizer.gains, embedding.optimizer.update]:
        assert array.shape == (2000000, 3) and np.isfinite(array).all()
    matrix = embedding.affinities.P
    assert matrix.shape == (2000000, 2000000) and matrix.nnz == 924809226
    assert abs(float(matrix.sum())-1) < 1e-10
    recent = [row['seconds']/50 for row in accounting['calls'] if row['completed50']][-5:]
    remaining = 2250-accounting['actual_completed_updates']
    forecast = remaining*max(recent)*1.35+180
    assert remaining > 0 and forecast < 7200
    check(stage='verifying_parent_unchanged')
    assert sha256(path) == digest
    after = path.stat()
    assert (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) == (
        after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
    evidence = [BASELINE/'fit-queue-terminal.json', BASELINE/'progress.json', BASELINE/'summary.json',
                BASELINE/'fit-3d.log', PARENT/'progress.json', PARENT/'state.pkl']
    write_json(output, {'status': 'passed', 'completed_utc': now(),
        'contract_sha256': sha256(STUDY/'contract.json'), 'manifest_sha256': sha256(CODE/'manifest.json'),
        'evidence_sha256': {str(p): digest if p == path else sha256(p) for p in evidence},
        'all_original_processes_exited': True, 'original_window_unchanged': True,
        'checkpoint_save_after_deadline_seconds': grace, 'original_termination_grace_seconds': 45,
        'accounting': accounting, 'remaining_actual_updates_to2250': remaining,
        'fit_forecast_with_35percent_headroom_plus180_seconds': forecast,
        'normalization_and_optimizer_states_present_and_finite': True,
        'checkpoint_unchanged_before_after_inspection': True,
        'full_state_restart_canary': 'not yet run; deferred until native-init queue exits',
        'seconds': time.monotonic()-started, 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'worker_sha256': sha256(Path(__file__)), 'final_test_queries_used': False, 'gpu_used': False})
    print({'status': 'passed', 'actual_updates': accounting['actual_completed_updates'],
           'remaining': remaining, 'forecast_seconds': forecast, 'seconds': time.monotonic()-started}, flush=True)


if __name__ == '__main__':
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Terminal inspection wall-time cap')))
    signal.setitimer(signal.ITIMER_REAL, 180)
    try:
        with threadpool_limits(limits=4):
            run()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
