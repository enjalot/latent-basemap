"""Exercise coordinate admission on real reviewed panels and corrupted copies."""
import copy
import json
from pathlib import Path
import numpy as np
from .bootstrap import ROOT, sha, write
from .review_scores import coordinate_identity


def run():
    key = 'oa-524288-N2-common-v3'
    plan = json.loads((ROOT/'reports'/f'{key}-score-plan.json').read_text())
    folder = ROOT/'reports/coordinate-admission-validation-v1'
    assert not folder.exists()
    folder.mkdir()
    results = []
    for p in plan['jobs']:
        job = json.loads(Path(p).read_text())
        results.append(coordinate_identity(job['expected_outputs'][0], job))
    job = json.loads(Path(plan['jobs'][0]).read_text())
    original = json.loads(Path(job['expected_outputs'][0]).read_text())
    rejected = []
    for flag in ('query-ids', 'reference-map'):
        altered = copy.deepcopy(job)
        index = altered['argv'].index('--'+flag)+1
        old_path = altered['argv'][index]
        values = np.load(old_path, allow_pickle=False).copy()
        if flag == 'query-ids':
            assert values[0] != values[1]
            values[[0, 1]] = values[[1, 0]]
        else:
            values[0, 0] = np.nextafter(values[0, 0], np.float32(np.inf))
        p = folder/f'altered-{flag}.npy'
        np.save(p, values)
        altered['argv'][index] = str(p)
        summary = copy.deepcopy(original)
        del summary['identity']['input_sha256'][old_path]
        summary['identity']['input_sha256'][str(p)] = sha(p)
        sp = folder/f'altered-{flag}.summary.json'
        write(sp, summary)
        try:
            coordinate_identity(sp, altered)
        except AssertionError:
            rejected.append(flag)
        else:
            raise AssertionError(f'failed to reject altered {flag}')
    assert len(results) == 6 and len(rejected) == 2
    write(folder/'receipt.json', dict(status='passed', positive_panels=6,
        rejected_corruptions=rejected, validation='Full real accepted coordinates and two internally hash-consistent but wrong model/ID inputs.',
        producer_sha256=sha(__file__), reviewer_sha256=sha(Path(__file__).with_name('review_scores.py')),
        sealed_test_opened=False))
    print(json.dumps(dict(status='passed', positive_panels=6, rejected_corruptions=rejected)))


if __name__ == '__main__':
    run()
