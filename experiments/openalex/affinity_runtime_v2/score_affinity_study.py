"""Score declared milestones as they arrive; select only from the final dose."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
import signal
import time
import numpy as np
from threadpoolctl import threadpool_limits

from affinity_study_common import (C, ROOT, STUDY, read, now, sha256, write_json,
    qualified_code, qualified_inputs, qualified_admission, resource_check, cases, case_name)
from affinity_study_scoring import score_snapshot, compare, truth_arrays, load_metrics


def run():
    plan = qualified_code()
    window = qualified_admission(plan)
    deadline = window['deadline_timestamp']
    active_seconds = 0.
    active_start = None
    def check():
        resource_check(deadline, cpu_rss_gib=8)
        current = active_seconds + (time.monotonic()-active_start if active_start is not None else 0)
        if current >= plan['cpu_scoring_active_cap_seconds']:
            raise TimeoutError('Attraction scoring active-time budget')
    active_start = time.monotonic()
    qualified_inputs(plan, check)
    metadata = read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], np.arange(250000, 255000))
    np.testing.assert_array_equal([r['row'] for r in metadata], np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    truths = {'original250k': truth_arrays(ROOT/'validation/source-truth'),
              'density2m': truth_arrays(C/'density-2m-v1/source-truth', nested=True)}
    active_seconds += time.monotonic()-active_start
    active_start = None
    endpoints = [(d, k, w, updates) for d, k, w in cases() for updates in [250000, 300000]]
    done = []
    if (STUDY/'scores').exists():
        raise FileExistsError('Preserve previous scoring attempt; no automatic restart')
    while len(done) < len(endpoints):
        check()
        for d, k, w, updates in endpoints:
            endpoint = (d, k, w, updates)
            if endpoint in done:
                continue
            snapshot = STUDY/'fits'/case_name(d, k, w)/f'u{updates:07d}'
            if not (snapshot/'complete.json').exists():
                continue
            active_start = time.monotonic()
            score_snapshot(d, k, w, updates, plan, metadata, truths, check)
            active_seconds += time.monotonic()-active_start
            active_start = None
            done.append(endpoint)
            write_json(STUDY/'scoring-progress.json', {'status': 'scoring', 'pid': os.getpid(),
                'completed': done, 'active_seconds': active_seconds, 'updated_utc': now()})
        if len(done) == len(endpoints):
            break
        terminal = STUDY/'gpu-terminal.json'
        if terminal.exists() and read(terminal)['status'] != 'complete':
            raise RuntimeError('Training queue ended before all declared checkpoints; partial scores retained')
        write_json(STUDY/'scoring-progress.json', {'status': 'watching', 'pid': os.getpid(),
            'completed': done, 'active_seconds': active_seconds, 'updated_utc': now()})
        time.sleep(5)
    active_start = time.monotonic()
    compare(plan, check)
    active_seconds += time.monotonic()-active_start
    active_start = None
    check()
    write_json(STUDY/'scoring-complete.json', {'status': 'complete', 'completed_utc': now(),
        'comparison_sha256': sha256(STUDY/'comparison.json'), 'active_seconds': active_seconds,
        'completed_endpoints': done, 'final_test_queries_used': False})


if __name__ == '__main__':
    def stop(*unused):
        raise InterruptedError('Attraction scoring interrupted; outputs retained')
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        with threadpool_limits(limits=4):
            run()
    except BaseException as exc:
        if not (STUDY/'scoring-error.json').exists():
            write_json(STUDY/'scoring-error.json', {'status': 'incomplete', 'error': repr(exc), 'updated_utc': now()})
        raise
