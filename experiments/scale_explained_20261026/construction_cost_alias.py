"""Recover one proven scheduler-output alias without changing historical costs."""
from .common import *
from .jobs import enqueue, spec
import copy
import sys


REG = ROOT/'registrations/construction-cost-output-alias-v1.json'
OUT = ROOT/'reports/construction-cost-inventory-v2.json'
OLD = ROOT/'reports/construction-cost-inventory-v1.json'
FIT = RANK/'correction/oa-4000000-N2-common-v3/fit_receipt.json'
ALIAS = FIT.with_name('complete.json')
JOB = RANK/'jobs/oa-4000000-N2-common-v3/receipt.json'
EXPOSURE = PRIOR/'reports/benchmark-compute-exposure/openalex-denseon-4000000-N2.json'


def register():
    assert bind(FIT)['sha256'] == bind(ALIAS)['sha256']
    exposure = read(EXPOSURE)
    assert exposure['fit'] == bind(FIT)
    assert exposure['measured_cost']['job'] == bind(JOB)
    assert str(ALIAS) in read(JOB)['expected_outputs']
    immutable(REG, dict(status='registered', source=bind(__file__),
        original_inventory=bind(OLD), fit=bind(FIT), scheduler_output=bind(ALIAS),
        scheduler_receipt=bind(JOB), prior_compute_exposure=bind(EXPOSURE),
        correction='The scheduler names complete.json; the construction ancestor names fit_receipt.json. Their full file hashes are identical. The prior compute-exposure report independently binds this fit to this scheduler receipt.',
        scope='Add this one verified producer to each pipeline if absent, deduplicating by scheduler receipt path. Preserve every other ancestry node, cost, failed attempt and limitation. This remains a partial historical inventory, not a minimal rebuild estimate.',
        registered_utc=now()))
    enqueue(spec('construction-cost-output-alias-v1', MODULE+'.construction_cost_alias', ['run'],
        threads=1, memory=2, seconds=120, disk=.01, outputs=[OUT]),
        dependencies=[{**bind(REG), 'status':'registered'}])


def run():
    reg = read(REG)
    assert reg['source'] == bind(__file__)
    old = read(checked(reg['original_inventory']))
    fit, alias = checked(reg['fit']), checked(reg['scheduler_output'])
    job_path = checked(reg['scheduler_receipt'])
    exposure = read(checked(reg['prior_compute_exposure']))
    job = read(job_path)
    assert fit.read_bytes() == alias.read_bytes()
    assert exposure['fit'] == reg['fit'] and exposure['measured_cost']['job'] == reg['scheduler_receipt']
    assert job['status'] == 'complete' and str(alias) in job['expected_outputs']
    assert str(job_path) not in old['unique_scheduler_receipts']
    result = copy.deepcopy(old)
    node = result['artifact_nodes'][str(fit)]
    assert node['artifact'] == reg['fit'] and not node['scheduler_matches']
    node['scheduler_matches'] = [str(job_path)]
    node['verified_scheduler_output_alias'] = reg['scheduler_output']
    fields = ['id', 'status', 'started_utc', 'ended_utc', 'wall_seconds',
        'cpu_seconds', 'charged_cpu_seconds', 'gpu_stage_seconds',
        'peak_sampled_rss_bytes', 'expected_outputs']
    result['unique_scheduler_receipts'][str(job_path)] = dict(
        receipt=reg['scheduler_receipt'], **{k:job.get(k) for k in fields})
    additions = {}
    for name, pipeline in result['pipelines'].items():
        assert str(fit) in pipeline['ancestry_nodes']
        assert str(job_path) not in pipeline['unique_jobs']
        pipeline['unique_jobs'] = sorted(pipeline['unique_jobs'] + [str(job_path)])
        pipeline['artifacts_without_scheduler_match'].remove(str(fit))
        if str(fit) in pipeline['artifacts_without_own_scheduler_match_or_timer']:
            pipeline['artifacts_without_own_scheduler_match_or_timer'].remove(str(fit))
        additions[name] = dict(jobs=1, summed_scheduler_wall_seconds=job['wall_seconds'],
            measured_CPU_seconds=job['cpu_seconds'],
            charged_CPU_seconds=job.get('charged_cpu_seconds', job['cpu_seconds']),
            GPU_stage_seconds=job['gpu_stage_seconds'])
        for key, value in additions[name].items():
            pipeline['scoped_historical_job_totals']['complete'][key] += value
        assert pipeline['scoped_historical_job_totals']['failed'] == old['pipelines'][name]['scoped_historical_job_totals']['failed']
    assert result['selected_density_flow_totals'] == old['selected_density_flow_totals']
    result.update(registration=bind(REG), original_inventory=reg['original_inventory'],
        original_registration=old['registration'], alias_cost_additions=additions,
        alias_verified_by_full_file_bytes=True, original_inventory_completed_utc=old['completed_utc'],
        completed_utc=now())
    # The original elapsed_seconds belongs to the original traversal, not this correction.
    result['original_inventory_elapsed_seconds'] = result.pop('elapsed_seconds')
    immutable(OUT, result)
    print(json.dumps(dict(status='complete', unique_jobs=len(result['unique_scheduler_receipts']),
        added_job=job['id'], pipeline_totals={k:v['scoped_historical_job_totals'] for k,v in result['pipelines'].items()})))


if __name__ == '__main__':
    globals()[sys.argv[1]]()
