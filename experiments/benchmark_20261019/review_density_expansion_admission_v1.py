"""Release the two larger registered density prefixes after the first passed."""
import argparse
from pathlib import Path

from .publish_first_test_gate import binding, read, sha, write


def review(root, prefix, output):
    assert prefix in (2000000,4000000) and not output.exists()
    first_path = root/'reports/openalex2m-density-1m-score-manager-output-review-v1.json'
    first = read(first_path)
    assert first['status'] == 'passed' and not first['failures']
    assert first['prefix_rows'] == 1000000 and first['queries'] == 4096
    assert len(first['exhaustive_scalar_witnesses']) == 4
    assert binding(first['admission']['path']) == first['admission']
    admission = read(first['admission']['path'])
    assert admission['status'] == 'admitted' and not admission['failures']
    assert binding(admission['score_spec']['path']) == admission['score_spec']
    assert binding(admission['scheduler_spec']['path']) == admission['scheduler_spec']
    base = read(admission['score_spec']['path'])
    base_job = read(admission['scheduler_spec']['path'])
    here = Path(__file__).resolve().parent
    for name,digest in admission['qualified_source_sha256'].items():
        assert sha(here/name) == digest
    plan_path = root/'jobs/specs/openalex2m-N2-density-dev-score-plan-v1.json'
    assert sha(plan_path) == 'a1f72d46efc077f01e7a9a25ff21f2cfc13d0fca2a6edef891d0bc3aa2432962'
    plan = read(plan_path)
    entry = next(x for x in plan['entries'] if x['prefix_count'] == prefix)
    stem = f'openalex2m-N2-density-dev-field-proj_4m_prefix_{prefix}-score-v1'
    sp = root/f'jobs/specs/{stem}.json'
    jp = root/f'jobs/specs/{stem}.job.json'
    spec, job = read(sp), read(jp)
    truth_review = read(base['bindings']['truth_execution_review']['path'])
    assert truth_review['status'] == 'passed' and not truth_review['failures']
    panel = next(x for x in truth_review['panels'] if x['panel'] == entry['reference_panel'])
    assert panel['references'] == prefix and panel['queries'] == 4096
    assert panel['global_scalar_witnesses_passed'] and panel['ordered_prefix_and_physical_traversal_verified']
    assert panel['truth_metadata']['path'] == entry['truth_metadata_expected']
    bindings = dict(base['bindings'])
    bindings['truth.json'] = panel['truth_metadata']
    for name,digest in panel['files_sha256'].items():
        bindings['truth_'+name] = {'path':str(Path(entry['truth_directory_expected'])/name),'sha256':digest}
    out_dir = str(Path(base['output_dir']).parent/entry['reference_panel'])
    assert spec == dict(base,id=stem,prefix_count=prefix,output_dir=out_dir,
                        expected_outputs=[out_dir+'/summary.json'],bindings=bindings,
                        truth_dir=entry['truth_directory_expected'],
                        registered_recipe=dict(base['registered_recipe'],prefix_count=prefix))
    assert not Path(out_dir).exists() and not (root/'jobs'/stem).exists()
    for rec in spec['bindings'].values():
        assert binding(rec['path']) == rec
    argv = list(base_job['argv']);argv[-1] = str(sp)
    assert job == dict(base_job,id=stem,argv=argv,expected_outputs=spec['expected_outputs'])
    for key,value in entry['resources'].items():
        assert job[key] == value
    write(output,{'schema':'benchmark-density-expansion-manager-admission-v1','status':'admitted','failures':[],
                  'reviewer':binding(__file__),'accepted_first_panel':binding(first_path),
                  'parent_admission':first['admission'],'plan':binding(plan_path),
                  'score_spec':binding(sp),'scheduler_spec':binding(jp),
                  'qualified_source_sha256':admission['qualified_source_sha256'],
                  'truth_execution_review':base['bindings']['truth_execution_review'],
                  'prefix_rows':prefix,'same_model_and_scientific_recipe':True,
                  'scope':'Registered density prefix only; independent output review required.',
                  'source_vectors_or_test_values_read':False})
    print(binding(output))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--prefix',type=int,required=True)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    review(a.root,a.prefix,a.output)
