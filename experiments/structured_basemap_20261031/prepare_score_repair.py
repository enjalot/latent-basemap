"""One explicitly reviewed scorer identity repair inside the existing tranche."""
from .durable_common import *


def prepare():
    parent=ROOT/'registrations/phase-a-cost-tranche-v1.json';base=read(parent)
    old=read(ROOT/'registrations/phase-a-cost-score-v1.json')
    sources={b['path']:b for b in read(ROOT/'specs/A-cost-score-openalex-v3.json')['sources']}
    for ds in ['openalex','monet']:
        for suffix in ['evaluation-v1/complete.json','truth-clean-v1/complete.json','projections-n4000000-v1/complete.json']:
            p=PREV/'data'/ds/suffix;sources[str(p)]=bind(p)
    for name in ['cost_score_v2.py','cost_analysis_v2.py','test_cost_truth.py','prepare_score_repair.py']:
        p=RUNTIME/name;sources[str(p)]=bind(p)
    plans=[];failures=[]
    for ds in ['openalex','monet']:
        receipt=ROOT/'jobs'/f'A-cost-score-{ds}-v3/receipt.json';r=read(receipt);assert r['status']=='failed'
        failures.append(dict(receipt=bind(receipt),stderr=bind(receipt.parent/'stdout.log'),charged_cpu_seconds=r['charged_cpu_seconds'],gpu_stage_seconds=r['gpu_stage_seconds']))
        plans.append(dict(id=f'A-cost-score-{ds}-v4',component='One bounded scorer identity repair, unchanged full calibration and synthetic-analysis workload',
            gpu=False,seconds=1450,workers=1,library_threads=1,host_gib=8,new_disk_gib=.05,retained_gib=.004,cpu_seconds_bound=1550,gpu_seconds_bound=0))
    roster=base['complete_measurement_roster']+plans
    assert sum(p['cpu_seconds_bound'] for p in roster)<=base['qualification_tranche']['cpu_seconds_cap']
    reg=ROOT/'registrations/phase-a-cost-score-repair-v1.json'
    immutable(reg,dict(status='registered_single_repair_pending_independent_review',experiment_id='SB-A-score-identity-repair-v1',created_utc=now(),
        parent_tranche=bind(parent),qualification_tranche=base['qualification_tranche'],complete_measurement_roster=roster,sources=list(sources.values()),
        inherited=old['inherited'],failed_attempts=failures,
        failure='Calibration subsetting omitted required ordered query-ID and reference-set hashes; synthetic truth omitted them too. The inherited exact scorer stopped before ranking. No quality outcome was produced.',
        repair='Verify original truth query identity, recompute only ordered subset query hash, carry unchanged reference-set hash, and bind equivalent identities for synthetic stress. No altered source truth, role, coordinate or metric.',
        review_limitation='Original static independent review missed this adapter-to-scorer metadata contract. Retain that objection and runtime failure rather than relabeling it as a scientific result.',
        regression=dict(test_source=bind(RUNTIME/'test_cost_truth.py'),passed=3,wall_seconds=.312,
            checks=['Subset CSR/weights/cutoffs equal direct truth','Reordered query identity, changed reference set and duplicate IDs rejected','Consistently reordered references preserve ranks/scores','Complete synthetic tie identity and fractional recovery valid']),
        diagnostic_counter=dict(prior_scorer_repairs=0,this_repair=1,additional_cpu_seconds_bound=3100,additional_gpu_seconds_bound=0,
            tranche_cpu_fraction=3100/21600,phase_a_only=True),
        stopping='This is the only bounded scorer repair in the existing subsequent cost tranche. Both task caps and original2GPUh/6CPUh/8elapsedh caps remain. No automatic restart, no third tranche; further failures remain unresolved for a separate explicit decision. Production and B remain unadmitted.'))
    for plan in plans:
        ds=plan['id'].split('-')[3];folder=ROOT/'phase-a/cost-scores'/(ds+'-repair-v1')
        s=dict(id=plan['id'],phase='A',kind='qualification',tranche_id='A-fullsize-cost-v1',registration=bind(reg),
            sources=list(sources.values()),workers=1,library_threads=1,gpu=False,seconds=plan['seconds'],memory_gib=8,device_gib=0,
            new_disk_gib=.05,retained_gib_bound=.004,cpu_seconds_bound=1550,gpu_seconds_bound=0,sample_seconds=.5,
            disk_paths=[str(folder)],outputs=[str(folder/'cost.json'),str(folder/'analysis-cost.json')],dependencies=[],
            argv=[PYTHON,'-m',MODULE+'.cost_analysis_v2','run',ds])
        immutable(ROOT/'specs'/(s['id']+'.json'),s)
    return reg


if __name__=='__main__':print(prepare())
