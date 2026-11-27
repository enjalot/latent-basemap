"""Review a report watchdog extension without changing any numerical inputs."""
import argparse
import hashlib
import json
from pathlib import Path

from .publish_first_test_gate import binding, read, sha, write
from .review_method_comparison_report_output_v2 import _check_snapshot


def review(root, parent_path, job_path, reviewer_job_path, output):
    assert not output.exists()
    parent = read(parent_path)
    assert parent['status'] == 'admitted' and not parent['failures']
    assert len(parent['jobs']) == 1
    entry = parent['jobs'][0]
    assert binding(entry['scheduler_spec']['path']) == entry['scheduler_spec']
    assert binding(entry['bundle']['path']) == entry['bundle']
    old = read(entry['scheduler_spec']['path'])
    failed_path = root/'jobs'/old['id']/'receipt.json'
    failed = read(failed_path)
    assert failed['status'] == 'failed' and failed['returncode'] == 124
    assert failed['wall_seconds'] >= old['seconds'] == 600
    assert failed['cpu_seconds'] >= 500
    assert failed['spec_sha256'] == hashlib.sha256(json.dumps(old,sort_keys=True).encode()).hexdigest()
    assert read(failed_path.parent/'spec.json') == old
    assert all(not Path(p).exists() for p in old['expected_outputs'])
    for key in ('source_snapshot_before','source_snapshot_after'):
        _check_snapshot(failed[key],parent['qualified_source_sha256'])
    here = Path(__file__).resolve().parent
    for name,digest in parent['qualified_source_sha256'].items():
        assert sha(here/name) == digest
    job = read(job_path)
    assert job['id'] != old['id'] and not (root/'jobs'/job['id']).exists()
    assert job['argv'][:-1] == old['argv'][:-1]
    assert job['argv'][-1] != old['argv'][-1]
    assert not Path(job['argv'][-1]).exists()
    assert job == dict(old,id=job['id'],argv=job['argv'],seconds=3600,
                       expected_outputs=[job['argv'][-1]])
    reviewer = read(reviewer_job_path)
    out = Path(reviewer['expected_outputs'][0])
    assert not out.exists() and not (root/'jobs'/reviewer['id']).exists()
    assert reviewer['argv'] == [str(here.parents[1]/'.venv/bin/python'),'-m',
        'experiments.benchmark_20261019.review_method_comparison_report_output_oa512_v1',
        '--report',job['argv'][-1],'--scheduler-receipt',str(root/'jobs'/job['id']/'receipt.json'),
        '--spec',str(job_path),'--admission',str(output),'--output',str(out)]
    assert (reviewer['threads'],reviewer['memory_gib'],reviewer['seconds']) == (2,3,3600)
    assert reviewer['gpu'] is False and reviewer['is_fit'] is False
    result = dict(parent)
    result.update(reviewer=binding(__file__),parent_admission=binding(parent_path),
                  preserved_failed_attempt=binding(failed_path),
                  retry_changes=['job id','fresh output path','watchdog 600 to 3600 seconds'],
                  scientific_inputs_and_numerical_code_unchanged=True,
                  independent_review_job=binding(reviewer_job_path),
                  resource_policy='data_roles sequential2CPU; report1GiB, independent reviewer3GiB.')
    result['jobs'] = [dict(entry,scheduler_spec=binding(job_path))]
    write(output,result)
    print(binding(output))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','parent','job','reviewer-job','output'):
        p.add_argument('--'+key,type=Path,required=True)
    a = p.parse_args()
    review(a.root,a.parent,a.job,a.reviewer_job,a.output)
