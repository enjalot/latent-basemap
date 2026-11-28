"""Reconstruct repeated timing reductions and verify stored numerical witnesses."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import time
import numpy as np

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
S = C / 'placement-throughput-v1'
CODE = C / 'placement-throughput-code-v1'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def exited(receipt):
    path = Path(f'/proc/{receipt["pid"]}/stat')
    if not path.exists():
        return True
    fields = path.read_text().rsplit(')', 1)[1].split()
    return fields[0] == 'Z' or fields[19] != str(receipt['start_ticks'])


def run():
    started = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    out = S / 'post-completion-review-v1.json'
    assert not out.exists()
    terminal, summary = read(S / 'terminal.json'), read(S / 'summary.json')
    plan, execution = read(S / 'contract.json'), read(S / 'execution.json')
    assert terminal['status'] == summary['status'] == 'complete'
    assert terminal['summary_sha256'] == sha(S / 'summary.json')
    assert terminal['all_workers_exited'] and exited(read(S / 'launch.json'))
    assert execution['contract_sha256'] == summary['contract_sha256'] == sha(S / 'contract.json')
    assert plan['thread_order'] == [4, 8, 8, 4]
    for directory, digest in {str(CODE): execution['manifest_sha256'], **plan['dependencies']}.items():
        directory = Path(directory)
        assert sha(directory / 'manifest.json') == digest
        for filename, expected in read(directory / 'manifest.json').items():
            assert sha(directory / filename) == expected
    for path, expected in plan['input_sha256'].items():
        assert sha(path) == expected
    assert len(terminal['workers']) == 4
    assert len({r['pid'] for r in terminal['workers']}) == 4
    records = []
    for i, threads in enumerate(plan['thread_order']):
        launch = read(S / f'run-{i}-launch.json')
        worker = terminal['workers'][i]
        assert launch['index'] == worker['index'] == i
        assert launch['CPU_threads'] == worker['CPU_threads'] == threads
        assert launch['pid'] == worker['pid'] and worker['returncode'] == 0
        assert exited(launch)
        receipt_path = S / f'run-{i}/complete.json'
        assert sha(receipt_path) == worker['complete_sha256']
        receipt = read(receipt_path)
        assert receipt['status'] == 'complete'
        assert receipt['all_benchmark_updates_discarded']
        assert not receipt['quality_selection_changed'] and not receipt['final_test_queries_used']
        assert 0 < receipt['peak_RSS_bytes'] <= 12 * 2**30
        records.append(receipt)
    all_exact = True
    reductions = {}
    for dimension in ['2', '3']:
        baseline = {}
        with np.load(S / f'baseline-{dimension}d.npz', allow_pickle=False) as saved:
            for field in ['coordinates', 'gains', 'update']:
                value = saved[field]
                assert value.shape == (2005000, int(dimension))
                assert value.dtype == np.float64 and np.isfinite(value).all()
                baseline[field] = array_sha(value)
        points = np.load(S / f'baseline-{dimension}d.f32.npy', mmap_mode='r')
        assert points.shape == (2005000, int(dimension)) and points.dtype == np.float32
        assert np.isfinite(points).all()
        baseline['FP32_map'] = array_sha(points)
        times = {'4': [], '8': []}
        exacts = []
        for i, (threads, receipt) in enumerate(zip(plan['thread_order'], records)):
            row = read(S / f'run-{i}/{dimension}d.json')
            assert row == receipt['dimensions'][dimension]
            assert row['dimension'] == int(dimension) and row['CPU_threads'] == threads
            assert row['rows'] == 2005000 and row['discarded_additional_updates'] == 5
            assert row['parent_updates'] == plan['parents'][dimension]['updates']
            assert row['parent_unchanged'] and row['fixed_reference_unchanged']
            assert not row['quality_recomputed']
            seconds = row['five_update_seconds_including_final_error_evaluation']
            assert np.isfinite(seconds) and seconds > 0
            assert row['seconds_per_update'] == seconds / 5
            times[str(threads)].append(seconds)
            hashes = {**row['output_array_sha256'], 'FP32_map': row['FP32_map_array_sha256']}
            equal = True
            for field, digest in hashes.items():
                observed = row['comparison_to_first4thread_measurement'][field]
                same = digest == baseline[field]
                assert observed['bit_exact'] == same
                error = observed['maximum_absolute_error']
                assert np.isfinite(error) and error >= 0 and (error == 0) == same
                if field == 'FP32_map':
                    assert (observed['changed_rows'] == 0) == same
                    assert 0 <= observed['changed_rows'] <= 2005000
                equal &= same
            exacts.append(equal)
        actual = summary['dimensions'][dimension]
        assert times == actual['five_update_seconds_by_thread_count']
        medians = {k: sum(v) / len(v) / 5 for k, v in times.items()}
        assert medians == actual['median_seconds_per_update']
        speedup = medians['4'] / medians['8']
        np.testing.assert_allclose(speedup, actual['median_8thread_speedup'], rtol=1e-15, atol=0)
        assert exacts == [v['all_state_and_FP32_map_bit_exact'] for v in actual['numerical_comparisons']]
        all_exact &= all(exacts)
        reductions[dimension] = {'median_seconds_per_update': medians, 'eight_thread_speedup': speedup,
                                'all_saved_state_and_map_hashes_exact': all(exacts)}
    assert summary['all_states_and_FP32_maps_bit_exact'] == all_exact
    assert summary['all_benchmark_updates_discarded']
    assert not any(summary[k] for k in ['quality_selection_changed', 'quality_recomputed',
                                      'full125M_projected', 'final_test_queries_used'])
    result = {'status': 'passed', 'utc': datetime.now(timezone.utc).isoformat(),
              'summary_sha256': sha(S / 'summary.json'), 'terminal_sha256': sha(S / 'terminal.json'),
              'all_processes_actually_exited': True, 'all_input_and_frozen_source_hashes_checked': True,
              'all_timing_reductions_reconstructed': True, 'dimensions': reductions,
              'numerical_scope': 'Baseline arrays independently hashed; other-run exactness verified by saved output hashes. Nonzero error magnitudes, if any, are recorded witnesses, not independently replayed arrays.',
              'measurement_scope': 'Five additional updates from2D100/3D10, repeated4/8/8/4. No full125M job or complete selected-dose eight-thread run measured.',
              'seconds': time.monotonic() - started, 'source_sha256': sha(Path(__file__)),
              'quality_selection_changed': False, 'final_test_queries_used': False}
    with out.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps({'review': str(out), 'dimensions': reductions, 'seconds': result['seconds']}))


if __name__ == '__main__':
    run()
