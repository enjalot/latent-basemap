"""Separately budgeted continuations of cost-limited exact atlas scoring."""
from .common import *
from . import hierarchy_evaluate as original_current, hierarchy_fixed_targets as original_fixed
from . import hierarchy_evaluate_budget_v4 as current, hierarchy_fixed_targets_budget_v4 as fixed
from . import hierarchy_score_ids_v3 as ids
from .jobs import enqueue
from .scheduler_v3 import admission_lock, alive, charged_cpu_seconds
from experiments.universality_capacity_20261028 import observed_training
import sys

REG=ROOT/'registrations/hierarchy-score-budget-execution-v4.json'


def register():
    differences=[]
    for before,after in [(original_current,current),(original_fixed,fixed)]:
        text=Path(before.__file__).read_text()
        expected=text.replace('300-(time.monotonic()-start)','1200-(time.monotonic()-start)').replace('-score-admission.json','-score-admission-budget-v4.json')
        assert expected==Path(after.__file__).read_text()
        differences.append(dict(original=bind(before.__file__),execution_copy=bind(after.__file__),
            changes=['Two wall-cost admission constants300→1200seconds','New score-admission-budget-v4 receipt name; old resource-limited receipt retained']))
    cells=[]
    for ds in ['monet','openalex']:
        for model in ['root_window','root_local_anchors','local_window']:
            for kind in ['current','fixed']:
                name=(f'16-atlas-score-{ds}-262144-{model}' if kind=='current'
                      else f'18-atlas-fixed-score-{ds}-{model}-id-v3')
                folder=ROOT/'jobs'/name;receipt=read(folder/'receipt.json')
                assert receipt['status']=='failed'
                tag=('262144-' if kind=='current' else '262144-fixed65536-')+model
                cost=original_current.atlas.directory(ds)/(tag+'-score-admission.json')
                report=read(cost);assert report['status']=='resource_limited'
                assert 300<report['forecast_remaining_seconds']<900
                assert not (original_current.atlas.directory(ds)/(tag+'.json')).exists()
                item=read(ROOT/'queue'/(name+'.json'));old=read(checked(item['spec']))
                cells.append(dict(dataset=ds,model=model,kind=kind,old_id=name,item=item,spec=old,
                                  cost=bind(cost),forecast_seconds=report['forecast_remaining_seconds']))
    sources=[__file__,current.__file__,fixed.__file__,ids.__file__]
    for c in cells:sources += [b['path'] for b in c['spec']['source_bindings']]
    sources=list(dict.fromkeys(sources))
    total=sum((1200+20)*(c['spec']['threads']+1) for c in cells)/3600
    closed_cpu=0.;pending_cpu=0.
    for p in (ROOT/'jobs').glob('*/receipt.json'):
        s=read(p.parent/'spec.json')
        if s['card'] in ['U7','U8']:closed_cpu+=charged_cpu_seconds(read(p),p.parent)
    replacing={c['old_id'] for c in cells}
    for p in (ROOT/'queue').glob('*.json'):
        s=read(checked(read(p)['spec']))
        if s['card'] in ['U7','U8'] and s['id'] not in replacing and not (ROOT/'jobs'/s['id']/'receipt.json').exists():
            pending_cpu+=(s['seconds']+20)*(s['threads']+1)
    assert closed_cpu/3600+pending_cpu/3600+total<55
    with admission_lock(ROOT):
        immutable(REG,dict(status='registered',experiment_id='UC-B2-H1-score-budget-execution-v4',
            created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),id_execution=bind(ids.REG),
            sources=[bind(p) for p in sources],reviewed_source_differences=differences,
            cells=[dict(dataset=c['dataset'],model=c['model'],kind=c['kind'],old_job=c['old_id'],
                        prior_cost_admission=c['cost'],prior_forecast_seconds=c['forecast_seconds']) for c in cells],
            rationale='All12restricted262144-reference scoring cells failed their original300second calibration cost gate before development scoring. Observed conservative forecasts are664–852seconds. New1200second executions admit these same comparisons with explicit cost headroom; original cost gates remain failed under their original identities.',
            scientific_controls='Same targets, fixed-map coordinates, exact ranking algorithm, calibration roster,4x pilot extrapolation plus60seconds, query families, quality margins and confirmation separation. Only the execution budget and admission-receipt path change. Existing canonical-ID repair is retained.',
            forecast=dict(new_gpu_stage_hours=0,new_cpu_core_hours_full_bound=total,
                          hierarchy_closed_cpu_core_hours=closed_cpu/3600,
                          hierarchy_other_pending_cpu_core_hours_bound=pending_cpu/3600,
                          hierarchy_total_with_new_bound=closed_cpu/3600+pending_cpu/3600+total,
                          hierarchy_cpu_envelope=55,each_wall_seconds=1200,
                          summed_stage_disk_gib=sum(c['spec']['disk_gib'] for c in cells)),
            stopping='One bounded budget continuation per cost-limited cell. Re-measure the same calibration pilot and require its unchanged forecast formula to fit1200seconds. No shrinking the roster, changed gates, automatic repeated attempt, or family rejection.'))
        for c in cells:
            old=c['spec'];path=ROOT/'queue'/(c['old_id']+'.json')
            os.replace(path,ROOT/'retired-queue'/path.name)
            successor=dict(old,id=c['old_id']+'-budget-v4',seconds=1200,
                argv=[PYTHON,'-m',MODULE+'.hierarchy_score_budget_v4','score',c['kind'],c['dataset'],'262144',c['model']],
                registration=bind(REG),experiment_id='UC-B2-H1-score-budget-execution-v4',source_bindings=[bind(p) for p in sources])
            enqueue(successor,c['item']['dependencies'])
    print(json.dumps(dict(registration=str(REG),cells=len(cells),forecast=read(REG)['forecast']),indent=2))


def score(kind,ds,population,model):
    r=read(REG)
    for b in r['sources']:checked(b)
    checked(r['id_execution'])
    assert population=='262144' and kind in ['current','fixed']
    target=current if kind=='current' else fixed
    folder=original_current.atlas.directory(ds)
    corrected=None
    if kind=='fixed':
        receipt=read(folder/'fixed-source-truth-id-v3.json');corrected=checked(receipt['corrected'])
    old_subtruth=target.subtruth;old_loader=observed_training.load_truth;old_write=target.immutable
    def loader(path):
        if kind=='fixed' and Path(path)==folder/'truth-fixed65536-at-262144':return old_loader(corrected.parent)
        return old_loader(path)
    def attributed(path,value):
        value=dict(value,execution_registration=bind(REG),canonical_id_execution=bind(ids.REG))
        if kind=='fixed' and 'truth_manifest' in value:value['truth_manifest']=bind(corrected)
        old_write(path,value)
    target.subtruth=ids.canonical_subtruth;observed_training.load_truth=loader;target.immutable=attributed
    try:target.score(ds,population,model)
    finally:target.subtruth=old_subtruth;observed_training.load_truth=old_loader;target.immutable=old_write


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
