"""Runtime-only continuation of qualified wider-reference hierarchy evaluation."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time

from common import H, guard, now, read, sha, write
from scaled_math import timing_gate
from scaled_wide_evaluation import one


def verify_tree(root):
    count = 0
    for path in sorted(root.rglob('complete.json')):
        receipt = read(path)
        assert receipt['status'] == 'complete'
        for filename, digest in receipt.get('files', {}).items():
            assert sha(path.parent / filename) == digest
            count += 1
        for filename, digest in receipt.get('bindings', {}).items():
            assert sha(filename) == digest
            count += 1
    return count


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    amendment = read(H / 'scaled-wide-runtime-recovery-intent-v1.json')
    old = H / amendment['original_stage']
    for path, digest in amendment['bindings'].items():
        assert sha(path) == digest
    original_launch = read(old / 'launch.json')
    absolute = amendment['absolute_deadline_timestamp']
    assert absolute == original_launch['deadline_timestamp']
    assert float(os.environ['TRANSFER_DEADLINE']) <= absolute
    os.environ['TRANSFER_DEADLINE'] = str(min(float(os.environ['TRANSFER_DEADLINE']), absolute))
    guard()
    assert read(old / 'terminal.json')['status'] == 'failed_or_interrupted'
    assert (old / 'worker.log').read_text().rstrip().endswith(
        'AssertionError: first-case estimate exceeds this stage deadline')
    for filename, digest in amendment['unchanged_numerical_modules'].items():
        assert sha(Path(__file__).parent / filename) == digest
    intent = read(H / 'scaled-wide-evaluation-intent-v1.json')
    write(out / 'intent.json', intent)
    write(out / 'runtime-amendment.json', amendment)
    jobs = [(n, d) for n in intent['panels'] for d in intent['dimensions']]
    first_key = f'{jobs[0][0]}-{jobs[0][1]}d'
    assert first_key == amendment['completed_case']
    first = read(old / first_key / 'complete.json')
    assert first['status'] == 'complete'
    assert first['seconds'] == amendment['measured_first_case_seconds']
    workers = amendment['workers']
    assert workers == 4 and int(os.environ['TRANSFER_THREADS']) == 8
    remaining = sum(1 if d == 2 else 2 for _, d in jobs[1:])
    gate = timing_gate(first['seconds'], remaining, workers, 7200)
    count = verify_tree(old / first_key)
    shutil.copytree(old / first_key, out / first_key, copy_function=os.link)
    assert sha(out / first_key / 'complete.json') == sha(old / first_key / 'complete.json')
    write(out / 'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate,
        'original_absolute_deadline_timestamp': absolute, 'original_case_reused': True,
        'verified_saved_bindings': count})
    records = [{'name': jobs[0][0], 'dimension': jobs[0][1], 'seconds': first['seconds'],
                'receipt_sha256': sha(out / first_key / 'complete.json')}]
    write(out / 'progress.json', {'status': 'scaled_wide_evaluation_cases', 'utc': now(),
                                 'complete': 1, 'total': len(jobs)})
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, n, d, str(out)) for n, d in jobs[1:]]
        for future in as_completed(futures):
            records.append(future.result())
            write(out / 'progress.json', {'status': 'scaled_wide_evaluation_cases', 'utc': now(),
                                         'complete': len(records), 'total': len(jobs)})
    assert len(records) == len(jobs) == 8
    write(out / 'summary.json', {'status': 'complete', 'utc': now(),
        'seconds': time.monotonic() - tick, 'cases': records,
        'runtime_amendment_sha256': sha(H / 'scaled-wide-runtime-recovery-intent-v1.json'),
        'original_stage_terminal_sha256': sha(old / 'terminal.json'),
        'original_absolute_deadline_timestamp': absolute,
        'numerical_recipe_and_25_contrast_inference_unchanged': True,
        'first_case_reused_without_recomputation': True})


if __name__ == '__main__':
    run()
