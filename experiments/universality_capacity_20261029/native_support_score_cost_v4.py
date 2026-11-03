"""One costed continuation of each reviewed support-study scoring failure."""
from .common import *
from . import native_support as study, native_support_evaluate as evaluation
from .jobs import enqueue
from .scheduler_v3 import admission_lock, charged_cpu_seconds
import math, sys


def registration(ds):
    assert ds in ('openalex','monet')
    return ROOT/'registrations'/f'native-support-score-cost-v4-{ds}.json'


def register(ds):
    cells=[]; sources=[str(__file__)]
    for pop in study.POPULATIONS[:3]:
        for model in study.fit_models(pop):
            name=f'26-support-score-{ds}-{pop}-{model}';folder=ROOT/'jobs'/name
            receipt=read(folder/'receipt.json')
            if receipt['status']=='complete':continue
            assert receipt['status']=='failed' and receipt['returncode']==1
            cost=study.directory(ds)/(pop+'-'+model+'-cost-admission.json');value=read(cost)
            assert value['status']=='resource_limited'
            assert not (study.directory(ds)/(pop+'-'+model+'.json')).exists()
            # One prospective continuation from the complete measured pilot,
            # with35% headroom and rounded wall bounds; never auto-escalate.
            bound=max(1200,300*math.ceil((value['forecast_remaining_seconds']+receipt['wall_seconds'])*1.35/300))
            assert bound<=7200
            item=read(ROOT/'queue'/(name+'.json'));old=read(checked(item['spec']))
            cells.append(dict(population=pop,model=model,old_job=name,seconds=bound,cost=bind(cost),receipt=bind(folder/'receipt.json'),item=item,spec=old))
            sources += [b['path'] for b in old['source_bindings']]
    assert cells
    sources=list(dict.fromkeys(sources));terminal=set();cpu=gpu=0.
    for p in (ROOT/'jobs').glob('*/receipt.json'):
        j=read(p.parent/'spec.json');v=read(p);terminal.add(j['id']);cpu+=charged_cpu_seconds(v,p.parent);gpu+=v.get('gpu_stage_seconds',0)
    for p in (ROOT/'accounting').glob('*.json'):
        v=read(p)
        if 'cpu_seconds' in v:cpu+=v['cpu_seconds'];gpu+=v.get('gpu_stage_seconds',0)
    for p in (ROOT/'queue').glob('*.json'):
        j=read(checked(read(p)['spec']))
        if j['id'] not in terminal:cpu+=(j['seconds']+20)*(j['threads']+1);gpu+=j['seconds']+20 if j['gpu'] else 0
    new=sum((c['seconds']+20)*(c['spec']['threads']+1) for c in cells)
    assert (cpu+new)/3600<232 and gpu/3600<24
    reg=registration(ds)
    with admission_lock(ROOT):
        immutable(reg,dict(status='registered',experiment_id='UC-B2-H6-score-cost-v4-'+ds,created_utc=now(),
            parent=bind(study.REG),dataset=ds,sources=[bind(p) for p in sources],
            cells=[{k:c[k] for k in ('population','model','old_job','seconds','cost','receipt')} for c in cells],
            cause='Original1M/4M wall budgets were smaller than the conservative calibration score forecasts. These cells stopped before development outcomes. This is a cost-estimation failure, not a quality result.',
            information_gain='Complete the matched dimension/support/index factorial at1M/4M plus fixed-target competition, preserving both datasets and all frozen roles. Larger-support fits and projections are already complete.',
            change='One reviewed execution successor per failed cell. Bound=ceil300(1.35*(prior remaining forecast+prior stage wall)), minimum1200s, maximum7200s. Re-run the original4xcalibration+60 admission within that frozen bound. Exact ranks, numerical sources, coordinates, targets, uncertainty and scientific margins remain unchanged.',
            stopping='If the new cost or execution bound fails, leave that comparison unresolved. No repeated escalation, roster shrinkage or approximation. All original failed costs remain charged.',
            forecast=dict(new_cpu_core_hours_bound=new/3600,new_gpu_stage_hours=0,
                campaign_cpu_core_hours_full_bound=(cpu+new)/3600,campaign_gpu_stage_hours_full_bound=gpu/3600)))
        for c in cells:
            path=ROOT/'queue'/(c['old_job']+'.json');os.replace(path,ROOT/'retired-queue'/path.name)
            job=dict(c['spec'],id=c['old_job']+'-cost-v4',seconds=c['seconds'],registration=bind(reg),source_bindings=[bind(p) for p in sources],
                argv=[PYTHON,'-m',MODULE+'.native_support_score_cost_v4','score',ds,c['population'],c['model']])
            enqueue(job,c['item']['dependencies'])
    print(json.dumps(read(reg)['forecast'],indent=2))


def score(ds,pop,model):
    reg=registration(ds);r=read(reg)
    for b in r['sources']:checked(b)
    c=next(c for c in r['cells'] if (c['population'],c['model'])==(pop,model))
    original_seconds=study.seconds;original_write=evaluation.immutable
    def write_record(path,value):
        path=Path(path)
        if path.name.endswith('-cost-admission.json'):
            path=path.with_name(path.name.replace('-cost-admission.json','-cost-admission-v4.json'))
        original_write(path,dict(value,execution_registration=bind(reg)))
    study.seconds=lambda population:c['seconds']
    evaluation.immutable=write_record
    try:evaluation.score(ds,pop,model)
    finally:study.seconds=original_seconds;evaluation.immutable=original_write


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
