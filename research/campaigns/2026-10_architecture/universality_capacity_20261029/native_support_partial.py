"""Report originally registered H6 contrasts whose inputs completed."""
from .common import *
from . import native_support as study,native_support_evaluate as evaluation
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock
import sys

REG=ROOT/'registrations/native-support-openalex-partial-analysis-v1.json'
POP='4000000-fixed1000000'


def register():
    from .density_cache_retirement import forecast
    cost=ROOT/'registrations/native-support-score-cost-v4-openalex.json';r=read(cost)
    failed=ROOT/'jobs/26-support-score-openalex-4000000-fixed1000000-d2_large_all_anchors-cost-v4/receipt.json'
    assert read(failed)['status']=='failed'
    gate=study.directory('openalex')/(POP+'-d2_large_all_anchors-cost-admission-v4.json')
    assert read(gate)['status']=='resource_limited'
    successors={c['old_job']:c['old_job']+'-cost-v4' for c in r['cells']};deps=[]
    for pop in study.POPULATIONS[:3]:
        for model in study.MODELS:
            old=f'26-support-score-openalex-{pop}-{model}'
            deps.append(dict(path=str(ROOT/'jobs'/successors.get(old,old)/'receipt.json')))
    sources=list(dict.fromkeys([str(__file__),*[b['path'] for b in r['sources']]]));bounds=forecast(1200)
    with admission_lock(ROOT):
        immutable(REG,dict(status='registered',experiment_id='UC-B2-H6-available-contrasts-v1',created_utc=now(),
            parent=bind(study.REG),execution_registration=bind(cost),sources=[bind(p) for p in sources],
            failed_scoring=bind(failed),failed_cost_gate=bind(gate),forecast=bounds,
            purpose='One fixed-target profile failed its single reviewed cost continuation. Preserve unresolved pairings while reporting independent originally registered contrasts with complete inputs.',
            policy='Wait for all18 current/fixed scoring identities to reach terminal receipts. Select pairs solely by complete input artifacts, never quality. Reuse unchanged H6 compare/density functions via process-local pair/model filters and separate partial filenames. Preserve complete missing-pair/model lists. No new outcomes, gate, score retry, approximation or roster change.',
            stopping='Two180second2-thread CPU stages. Missing comparisons remain unresolved. Full original fixed-target compare/density queue entries are retired because one required input has exhausted its continuation.'))
        for old in ('26-support-compare-openalex-'+POP,'26-support-density-openalex'):
            path=ROOT/'queue'/(old+'.json')
            if path.exists():
                assert not (ROOT/'jobs'/old/'receipt.json').exists()
                os.replace(path,ROOT/'retired-queue'/path.name)
        for action in ('compare','density'):
            result=study.directory('openalex')/(POP+'-partial-contrasts.json' if action=='compare' else 'density-partial-contrasts.json')
            job=spec('28-support-partial-openalex-'+action,MODULE+'.native_support_partial',[action],threads=2,memory=2,seconds=180,disk=.003,
                outputs=[result],card='U7',experiment='UC-B2-H6-available-contrasts-v1',registration=REG,sources=sources)
            job['research_phase']='larger_followup';enqueue(job,deps)
    print(json.dumps(bounds,indent=2))


def validate():
    r=read(REG)
    for b in r['sources']:checked(b)


def compare():
    validate();out=study.directory('openalex');all_pairs=evaluation.pair_list(POP);available=[];missing=[]
    for before,after,name in all_pairs:
        absent=[m for m in (before,after) if not (out/(POP+'-'+m+'.json')).exists()]
        if absent:missing.append(dict(name=name,missing_models=absent,status='unresolved_resource_limited'))
        else:available.append((before,after,name))
    assert available and missing
    old_pairs=evaluation.pair_list;old_write=evaluation.immutable
    evaluation.pair_list=lambda pop:available
    def write_record(path,value):
        assert Path(path)==out/(POP+'-contrasts.json')
        immutable(out/(POP+'-partial-contrasts.json'),dict(value,execution_registration=bind(REG),completeness='partial',
            missing_comparisons=missing,selection='Availability only among originally registered pairs; no quality-based selection.'))
    evaluation.immutable=write_record
    try:evaluation.compare('openalex',POP)
    finally:evaluation.pair_list=old_pairs;evaluation.immutable=old_write


def density():
    validate();out=study.directory('openalex');available=[];missing=[]
    for model in study.MODELS:
        absent=[p for p in study.POPULATIONS[:3] if not (out/(p+'-'+model+'.json')).exists()]
        if absent:missing.append(dict(model=model,missing_populations=absent,status='unresolved_resource_limited'))
        else:available.append(model)
    assert available and missing
    old_models=study.MODELS;old_write=evaluation.immutable;study.MODELS=tuple(available)
    def write_record(path,value):
        assert Path(path)==out/'density-contrasts.json'
        immutable(out/'density-partial-contrasts.json',dict(value,execution_registration=bind(REG),completeness='partial',
            missing_models=missing,selection='Availability only among originally registered models; no quality-based selection.'))
    evaluation.immutable=write_record
    try:evaluation.density('openalex')
    finally:study.MODELS=old_models;evaluation.immutable=old_write


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
