"""One reviewed execution continuation for three H5 cost-limited profiles."""
from .common import *
from . import hierarchy_overview_charts as study
from .jobs import enqueue
from .scheduler_v3 import admission_lock,charged_cpu_seconds
import sys

REG=ROOT/'registrations/hierarchy-overview-score-cost-v2.json'
CELLS=[('262144','local_window'),('262144-fixed65536','local_window'),('262144-fixed65536','root_window')]


def register():
    cells=[];sources=[__file__]
    for pop,model in CELLS:
        name=f'25-overview-charts-score-openalex-{pop}-{model}';folder=ROOT/'jobs'/name
        receipt=read(folder/'receipt.json');assert receipt['status']=='failed' and receipt['returncode']==1
        cost=study.directory('openalex')/(pop+'-'+model+'-score-admission-cost-v5.json')
        v=read(cost);assert v['status']=='resource_limited' and 1700<v['forecast_remaining_seconds']<2100
        assert not (study.directory('openalex')/(pop+'-'+model+'.json')).exists()
        item=read(ROOT/'queue'/(name+'.json'));old=read(checked(item['spec']))
        cells.append(dict(population=pop,model=model,old_job=name,cost=bind(cost),receipt=bind(folder/'receipt.json'),item=item,spec=old))
        sources += [b['path'] for b in old['source_bindings']]
    sources=list(dict.fromkeys(map(str,sources)));terminal=set();cpu=gpu=screen=0.
    for p in (ROOT/'jobs').glob('*/receipt.json'):
        s=read(p.parent/'spec.json');v=read(p);terminal.add(s['id']);cost=charged_cpu_seconds(v,p.parent);cpu+=cost;gpu+=v.get('gpu_stage_seconds',0)
        if s['card'] in ('U7','U8') and s.get('research_phase')!='larger_followup':screen+=cost
    for p in (ROOT/'accounting').glob('*.json'):
        v=read(p)
        if 'cpu_seconds' in v:cpu+=v['cpu_seconds'];gpu+=v.get('gpu_stage_seconds',0)
    for p in (ROOT/'queue').glob('*.json'):
        s=read(checked(read(p)['spec']))
        if s['id'] in terminal:continue
        cost=(s['seconds']+20)*(s['threads']+1);cpu+=cost;gpu+=s['seconds']+20 if s['gpu'] else 0
        if s['card'] in ('U7','U8') and s.get('research_phase')!='larger_followup':screen+=cost
    new=sum(2420*(c['spec']['threads']+1) for c in cells)
    assert (cpu+new)/3600<232 and (screen+new)/3600<55 and gpu/3600<24
    with admission_lock(ROOT):
        immutable(REG,dict(status='registered',experiment_id='UC-B2-H5-cost-v2',parent=bind(study.REG),sources=[bind(p) for p in sources],created_utc=now(),
            cells=[{k:c[k] for k in ('population','model','old_job','cost','receipt')} for c in cells],stage_seconds=2400,
            cause='Three OpenAlex calibration forecasts1778–1874s left insufficient room in the1800s stage after setup. No development scores were produced. Shared-host cost varies across concurrent pilots; no unique bottleneck is inferred.',
            change='One2400s execution successor for each reviewed cell; unchanged coordinates, targets, rosters, rank arithmetic,4xpilot+60 formula and scientific margins. Original cost failures retained; new receipt identity. Further failure remains unresolved.',
            forecast=dict(new_cpu_core_hours_bound=new/3600,campaign_cpu_core_hours_full_bound=(cpu+new)/3600,initial_screen_cpu_core_hours_full_bound=(screen+new)/3600,gpu_stage_hours=0)))
        for c in cells:
            p=ROOT/'queue'/(c['old_job']+'.json');os.replace(p,ROOT/'retired-queue'/p.name)
            job=dict(c['spec'],id=c['old_job']+'-cost-v2',seconds=2400,registration=bind(REG),source_bindings=[bind(p) for p in sources],
                argv=[PYTHON,'-m',MODULE+'.overview_score_cost_v2','score',c['population'],c['model']])
            enqueue(job,c['item']['dependencies'])
    print(json.dumps(read(REG)['forecast'],indent=2))


def score(pop,model):
    r=read(REG)
    for b in r['sources']:checked(b)
    assert (pop,model) in CELLS
    target=study.fixed_score if pop=='262144-fixed65536' else study.current_score
    original_seconds=study.score_seconds;original_write=target.immutable
    def write_record(path,value):
        path=Path(path)
        if path.name.endswith('-score-admission-cost-v5.json'):
            path=path.with_name(path.name.replace('-score-admission-cost-v5.json','-score-admission-overview-cost-v2.json'))
        original_write(path,dict(value,execution_registration=bind(REG)))
    study.score_seconds=lambda ds,p:2400
    target.immutable=write_record
    try:study.score('openalex',pop,model)
    finally:study.score_seconds=original_seconds;target.immutable=original_write


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
