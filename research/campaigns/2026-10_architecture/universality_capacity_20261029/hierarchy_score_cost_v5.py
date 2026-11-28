"""One explicit larger cost continuation for reviewed v4 calibration failures."""
from .common import *
from . import hierarchy_score_budget_v4 as previous, hierarchy_score_ids_v3 as ids
from . import hierarchy_evaluate_cost_v5 as current, hierarchy_fixed_targets_cost_v5 as fixed
from .jobs import enqueue
from .scheduler_v3 import admission_lock,charged_cpu_seconds
from experiments.universality_capacity_20261028 import observed_training
import sys


def reviewed_copies():
    result=[]
    for old,new,marker in [(previous.current,current,'MODELS='),(previous.fixed,fixed,'REG=')]:
        s=Path(old.__file__).read_text();assert s.count('1200-(time.monotonic()-start)')==2
        s=s.replace('1200-(time.monotonic()-start)','STAGE_SECONDS-(time.monotonic()-start)').replace('score-admission-budget-v4.json','score-admission-cost-v5.json')
        i=s.index(marker);s=s[:i]+'STAGE_SECONDS=1200\n'+s[i:]
        assert s==Path(new.__file__).read_text()
        result.append(dict(original=bind(old.__file__),parameterized_copy=bind(new.__file__),
                           differences='Two cost comparison constants become a registered stage parameter; default1200; newcost-v5admission receipt. Numerical scoring code unchanged.'))
    return result


def register(label):
    assert label.replace('-','').isalnum()
    reg=ROOT/'registrations'/('hierarchy-score-cost-v5-'+label+'.json');assert not reg.exists()
    differences=reviewed_copies();candidates=[]
    for cell in read(previous.REG)['cells']:
        old_id=cell['old_job']+'-budget-v4';queue=ROOT/'queue'/(old_id+'.json');folder=ROOT/'jobs'/old_id
        if not queue.exists() or not (folder/'receipt.json').exists():continue
        receipt=read(folder/'receipt.json')
        if receipt['status']!='failed':continue
        tag=('262144-' if cell['kind']=='current' else '262144-fixed65536-')+cell['model']
        report=previous.original_current.atlas.directory(cell['dataset'])/(tag+'-score-admission-budget-v4.json')
        if not report.exists():continue
        cost=read(report)
        if cost['status']!='resource_limited':continue
        assert 1200<cost['forecast_remaining_seconds']<=2100
        item=read(queue);old=read(checked(item['spec']))
        assert not (previous.original_current.atlas.directory(cell['dataset'])/(tag+'.json')).exists()
        candidates.append(dict(cell=cell,old_id=old_id,old=old,item=item,cost=bind(report)))
    assert candidates,'No reviewed unretired cost-limited v4 cell'
    sources=[__file__,current.__file__,fixed.__file__,ids.__file__]
    for c in candidates:sources += [b['path'] for b in c['old']['source_bindings']]
    sources=list(dict.fromkeys(sources));new_cpu=sum(2420*(c['old']['threads']+1) for c in candidates)/3600
    terminal=set();closed=pending=hierarchy=0.
    for p in (ROOT/'jobs').glob('*/receipt.json'):
        s=read(p.parent/'spec.json');v=charged_cpu_seconds(read(p),p.parent);terminal.add(s['id']);closed+=v
        if s['card'] in ('U7','U8'):hierarchy+=v
    for p in (ROOT/'accounting').glob('*.json'):
        v=read(p)
        if 'cpu_seconds' in v:closed+=v['cpu_seconds']
    for p in (ROOT/'queue').glob('*.json'):
        s=read(checked(read(p)['spec']))
        if s['id'] in terminal:continue
        v=(s['seconds']+20)*(s['threads']+1);pending+=v
        if s['card'] in ('U7','U8'):hierarchy+=v
    assert hierarchy/3600+new_cpu<55 and (closed+pending)/3600+new_cpu<232
    with admission_lock(ROOT):
        immutable(reg,dict(status='registered',experiment_id='UC-B2-H1-cost-continuation-v5-'+label,created_utc=now(),
            parent=bind(previous.REG),campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in sources],reviewed_differences=differences,
            cells=[dict(**c['cell'],prior_job=c['old_id'],prior_admission=c['cost']) for c in candidates],stage_seconds=2400,
            cause='The1200second successors stopped at calibration cost gates before dev scoring. Their new measured4xpilot+60forecasts exceed1200 under current shared load. Relative to earlier pilots, this establishes runtime sensitivity; it does not establish its unique cause or a scientific failure.',
            continuation='One2400second successor per explicitly reviewed failed cell. Samecalibration/development rosters, exactcoordinates/ranks, targets, 4xpilot+60formula andquality gates. Newcostreceipt; both prior gates remainresource_limited. No automatic unchanged retry; a furtherfailure remains unresolved pending a different execution strategy.',
            forecast=dict(new_cpu_core_hours_full_bound=new_cpu,gpu_stage_hours=0,hierarchy_total_cpu_bound=hierarchy/3600+new_cpu,campaign_total_cpu_bound=(closed+pending)/3600+new_cpu)))
        for c in candidates:
            old=c['old'];oldpath=ROOT/'queue'/(c['old_id']+'.json');os.replace(oldpath,ROOT/'retired-queue'/oldpath.name)
            s=dict(old,id=c['old_id']+'-cost-v5',seconds=2400,registration=bind(reg),
                   experiment_id=read(reg)['experiment_id'],source_bindings=[bind(p) for p in sources],
                   argv=[PYTHON,'-m',MODULE+'.hierarchy_score_cost_v5','score',str(reg),c['cell']['kind'],c['cell']['dataset'],c['cell']['model']])
            enqueue(s,c['item']['dependencies'])
    print(json.dumps(dict(registration=str(reg),cells=len(candidates),forecast=read(reg)['forecast']),indent=2))


def score(reg,kind,ds,model):
    reg=Path(reg);r=read(reg)
    for b in r['sources']:checked(b)
    assert any(c['kind']==kind and c['dataset']==ds and c['model']==model for c in r['cells'])
    target=current if kind=='current' else fixed;target.STAGE_SECONDS=r['stage_seconds']
    folder=previous.original_current.atlas.directory(ds)
    corrected=checked(read(folder/'fixed-source-truth-id-v3.json')['corrected']) if kind=='fixed' else None
    old_sub=target.subtruth;old_loader=observed_training.load_truth;old_write=target.immutable
    def loader(path):
        return old_loader(corrected.parent if kind=='fixed' and Path(path)==folder/'truth-fixed65536-at-262144' else path)
    def attributed(path,value):
        value=dict(value,execution_registration=bind(reg),canonical_id_execution=bind(ids.REG))
        if kind=='fixed' and 'truth_manifest' in value:value['truth_manifest']=bind(corrected)
        old_write(path,value)
    target.subtruth=ids.canonical_subtruth;target.immutable=attributed;observed_training.load_truth=loader
    try:target.score(ds,'262144',model)
    finally:target.subtruth=old_sub;target.immutable=old_write;observed_training.load_truth=old_loader


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
