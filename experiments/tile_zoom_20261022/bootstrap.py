"""Freeze owner-reviewed scope and numerical budgets before research launches."""
from .common import *

def main():
    ROOT.mkdir(exist_ok=True)
    for name in ('jobs', 'specs', 'reports', 'registrations', 'code', 'data', 'fits', 'scores', 'truth'):
        (ROOT/name).mkdir(exist_ok=True)
    plan = LABS/'guides/plan-small-scale-zoom-20261022.md'
    frozen = ROOT/'registrations/owner-reviewed-plan.md'
    if not frozen.exists():
        frozen.write_bytes(plan.read_bytes())
    resources = dict(read(RANK/'campaign.json')['resources'])
    resources.update(gpu_stage_hours_cap=8, cpu_core_hours_cap=120, new_disk_bytes_cap=15*1024**3)
    contract = dict(schema='tile-zoom-campaign-v1',
        created_utc='2026-10-22T17:41:40+00:00', deadline_utc='2026-10-23T17:41:40+00:00',
        new_fit_cutoff_utc='2026-10-23T14:41:40+00:00', resources=resources,
        authorization='Owner reviewed small-scale plan, added mandatory 2M/8M/10M tiled/voxeled experiments, then instructed execute the plan.',
        reviewed_plan=bind(frozen),
        required=['true-support 65536/262144 common parents and mechanism studies',
            'matched full-2M adaptations on OpenAlex DenseOn and MONET DINO PCA768',
            '4096 development queries against 8M unseen primary and 10M mixed checks',
            'fixed-1M benchmark panel and separate exact 1M/2M/4M/8M projection prefixes',
            'hard immutable tile ownership, exact overview, numerical and export qualification',
            'small 3D voxel qualification', 'audited result, cost ledger, artifacts and decision'],
        scientific_policy=dict(selection_role='dev_queries', test_access=False, protected_roles_access=False,
            query_count_large_primary=4096, small_training_sizes=[65536,262144], large_training_size=2000000,
            projection_counts=[1000000,2000000,4000000,8000000], mixed_count=10000000,
            small_negative_does_not_cancel_large=True, root_frozen=True,
            primary_global_reference_eligibility=True, smooth_transition_requirement=False,
            parent_cost='report sunk baseline separately from new adaptation',
            minimum_cohort_families=30, maximum_architecture_families=1, maximum_diagnosed_repairs=1),
        reserve=dict(mandatory_large_gpu_job_hours=2.5, failures_and_qualification_gpu_job_hours=1),
        no_subagent_delegation=True)
    immutable(ROOT/'campaign.json', contract)
    state = dict(status='active', phase='preflight', updated_utc=now(), campaign=bind(ROOT/'campaign.json'),
        next='qualify bounded decoder, source roles and larger exact-truth path')
    write(ROOT/'status.json', state)
    coord = LABS/'coordination/gpu-tile-zoom.json'
    if not coord.exists():
        write(coord, dict(agent='tile-zoom',updated=now(),current=[],pending=[],requests=[],responses=[],
            notes='Owner-authorized October22–23 tile-contained research. Eight GPU-job hours total; mandatory 2M scale tests. Scheduler holds dual legacy locks and OFD lease.'))
    print(state)

if __name__ == '__main__':
    main()
