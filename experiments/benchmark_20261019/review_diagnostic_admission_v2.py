"""Run exact diagnostics metadata checks, stopping before source values."""
import argparse
from pathlib import Path
from unittest.mock import patch

from . import registered_diagnostics_v3 as producer
from .publish_first_test_gate import binding, read, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    request = read(args.request)
    assert binding(producer.__file__) == request['runner']
    assert request['runner']['sha256'] == 'a81059f69b2c9a83ae83ed1546a562630b95546bc20d1cedbe7e0acb84fe3889'
    checked = []

    class SourceBoundary(Exception):
        pass

    def stop(*args, **kwargs):
        raise SourceBoundary()

    for entry in request['entries']:
        for key in ('input_spec', 'scheduler_spec', 'coordinate_review'):
            assert binding(entry[key]['path']) == entry[key]
        spec = read(entry['input_spec']['path'])
        job = read(entry['scheduler_spec']['path'])
        assert job['argv'] == [str(Path(__file__).resolve().parents[2]/'.venv/bin/python'), '-m',
                               'experiments.benchmark_20261019.registered_diagnostics_v3',
                               '--spec', entry['input_spec']['path']]
        # MiniLM's randomly indexed full-source V16 digest sidecar alone is
        # about 6 GiB. Its failed 4 GiB run is retained; an 8 GiB job owns the
        # entire metrics memory pool while preserving the diagnostic recipe.
        expected_memory = 8 if entry['dataset_id'] == 'minilm-mix' else 4
        assert job['threads'] == 2 and job['memory_gib'] == expected_memory
        assert 0 < job['seconds'] <= 900 and 0 < job['disk_gib'] <= 1
        assert job['gpu'] is False and job['is_fit'] is False
        assert job['expected_outputs'] == entry['expected_outputs']
        assert set(job['expected_outputs']) == {spec['output'], spec['source_artifact_path']}
        assert all(not Path(p).exists() for p in job['expected_outputs'])
        assert spec['coordinate_review'] == entry['coordinate_review']
        assert spec['diagnostics_registration']['sha256'] == '1ff4c0b78de98c951959402eda7c0c8356b307d6b3e91280e62901eb20bd1f23'
        with patch.object(producer, 'open_verified_store', stop):
            try:
                producer.run(entry['input_spec']['path'])
            except SourceBoundary:
                pass
            else:
                raise AssertionError('actual producer did not reach the expected source-read boundary')
        checked.append({k: entry[k] for k in ('dataset_id', 'method', 'input_spec',
                                             'scheduler_spec', 'coordinate_review')})
    write(args.output, {'schema': 'benchmark-manager-diagnostic-admission-v1',
                       'status': 'admitted', 'failures': [], 'request': binding(args.request),
                       'runner': binding(producer.__file__), 'reviewer': binding(__file__),
                       'source_vector_values_read': False, 'cells': checked,
                       'resource_policy': 'Metrics pool totals four CPU threads and eight GiB host; MiniLM eight-GiB diagnostics run alone.'})
    print(binding(args.output))


if __name__ == '__main__':
    main()
