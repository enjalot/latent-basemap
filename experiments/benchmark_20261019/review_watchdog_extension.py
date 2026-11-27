"""Admit two unlaunched UMAP jobs with only larger measured runtime limits."""
import argparse
from copy import deepcopy
from pathlib import Path

from .publish_first_test_gate import binding, read, write


def review(root, output):
    assert not output.exists()
    previous_path = root/'reports/fw-pca-2m-ILP64-v3-manager-admission-v1.json'
    previous = read(previous_path)
    assert previous['status'] == 'admitted' and not previous['failures']
    cells = []
    for prefix, dataset in [('fineweb', 'jina-fineweb-en'), ('pca', 'monet-dino-pca768')]:
        old_path = root/'jobs/specs'/(prefix+'-rowwise-2m-U2-n60-ilp64-v3.job.json')
        new_path = root/'jobs/specs'/(prefix+'-rowwise-2m-U2-n60-ilp64-v3-6000s-v1.job.json')
        old, new = read(old_path), read(new_path)
        cell = deepcopy(next(c for c in previous['cells'] if c['scheduler_spec'] == binding(old_path)))
        assert cell['dataset'] == dataset and cell['method'] == 'U2-n60' and cell['training_rows'] == 2000000
        assert old['seconds'] == cell['watchdog_seconds'] == 3600
        expected = dict(old, id=prefix+'-rowwise-2m-U2-n60-ilp64-v3-6000s-v1', seconds=6000)
        assert new == expected
        assert (new['threads'], new['memory_gib'], new['gpu'], new['is_fit']) == (4, 24, False, True)
        assert not (root/'jobs'/new['id']).exists() and all(not Path(p).exists() for p in new['expected_outputs'])
        for name in ('fit_spec', 'role_audit', 'manifest', 'graph', 'gather', 'graph_execution', 'gather_execution'):
            assert binding(cell[name]['path']) == cell[name]
        for name in ('contract', 'wrapper', 'build_review', 'original_fit_spec'):
            value = cell['runtime_qualification'][name]
            assert binding(value['path']) == value
        evidence = root/'reports'/(prefix+'-rowwise2m-U2-d-manager-runtime-execution-review-v1.json')
        reviewed = read(evidence)
        assert reviewed['status'] == 'passed' and not reviewed['failures']
        assert reviewed['dataset'] == dataset and reviewed['training_rows'] == 2000000
        cell.update(scheduler_spec=binding(new_path), watchdog_seconds=6000,
                    previous_scheduler_spec=binding(old_path), default_fit_runtime_evidence=binding(evidence))
        cells.append(cell)
    result = {'schema': 'benchmark-manager-umap-watchdog-extension-v1', 'status': 'admitted',
              'failures': [], 'cells': cells, 'prior_admission': binding(previous_path),
              'reviewer': binding(__file__), 'source_values_read': False, 'test_values_read': False,
              'scope': 'Only unlaunched scheduler IDs and watchdogs change. Fit recipes, full update/epoch horizons, inputs, outputs and isolated native runtime stay bound to the prior admission.',
              'completed_fit_review_required': True}
    write(output, result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    a = p.parse_args(); result = review(a.root, a.output)
    print(result['status'])
