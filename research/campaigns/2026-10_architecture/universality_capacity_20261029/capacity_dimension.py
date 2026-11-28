"""Prospective global width-by-dimension study; no work until admission."""
from .common import *
from .jobs import spec, enqueue
from .scheduler_v3 import admission_lock
from . import fits, evaluate, density, archive
import copy
import sys

REG = ROOT/'registrations/capacity-dimension-v1.json'
EXPERIMENT = 'UC-B2-U2U4-capacity-dimension-v1'
QUAL = ROOT/'reports/capacity-dimension-qualification-v1.json'
NAMES = [f'{ds}-A4000000-w2048-d3-s42' for ds in ('openalex', 'monet')]


def forecast(jobs):
    from .scheduler_v3 import charged_cpu_seconds
    terminal=set(); cpu=gpu=0.
    for p in (ROOT/'jobs').glob('*/receipt.json'):
        r=read(p); terminal.add(p.parent.name)
        cpu+=charged_cpu_seconds(r,p.parent); gpu+=r.get('gpu_stage_seconds',0)
    for p in (ROOT/'accounting').glob('*.json'):
        r=read(p)
        if 'cpu_seconds' in r:
            assert 'category' in r and 'card' in r
            cpu+=r['cpu_seconds']; gpu+=r.get('gpu_stage_seconds',0)
    pending=[]
    for p in (ROOT/'queue').glob('*.json'):
        j=read(checked(read(p)['spec']))
        if j['id'] not in terminal: pending.append(j)
    def sums(rows):
        return (sum((j['seconds']+20)*(j['threads']+1) for j in rows),
                sum(j['seconds']+20 for j in rows if j['gpu']))
    pc,pg=sums(pending); nc,ng=sums(jobs)
    assert (cpu+pc+nc)/3600<232 and (gpu+pg+ng)/3600<24
    return dict(new_cpu_core_hours_bound=nc/3600,new_gpu_stage_hours_bound=ng/3600,
        campaign_cpu_core_hours_full_enrolled_bound=(cpu+pc+nc)/3600,
        campaign_gpu_stage_hours_full_enrolled_bound=(gpu+pg+ng)/3600,
        closed_cpu_core_hours=cpu/3600,closed_gpu_stage_hours=gpu/3600,
        reservation_scope='Full bounds of every unfinished queued stage; no materialized-storage credit.')


def register(storage_proof):
    """Call only after a completed, separately reviewed storage release."""
    from . import capacity_dimension_evaluate as ce
    from .scheduler import campaign_disk_used
    from .operational import contract
    proof=read(storage_proof); assert proof['status']=='complete'
    parent=read(fits.REG); cells=[]
    for ds,name in zip(('openalex','monet'),NAMES):
        c=copy.deepcopy(next(v for v in parent['cells'] if v['dataset']==ds and v['dimension']==3))
        c.update(id=name,width=2048,parameter_count=12597763,
                 baseline_fit=bind(PREV_SECONDARY/'fits'/f'{ds}-A4000000-w2048-d2-s42/fit.json'))
        baseline=read(checked(c['baseline_fit']))
        assert baseline['successful_updates']==fits.LONG and baseline['actual_n']==4000000
        assert baseline['graph']==read(checked(c['fuzzy']))['graph']
        cells.append(c)
    paths=[__file__,ce.__file__,fits.__file__,evaluate.__file__,density.__file__,archive.__file__]
    for p in (fits.REG,evaluate.REG,density.REG,ROOT/'registrations/analysis-v1.json'):
        paths.extend(b['path'] for b in read(p)['sources'])
    paths=list(dict.fromkeys(map(str,paths)))
    sources=[bind(p) for p in paths]
    # Build unsigned prospective jobs for complete accounting before freezing.
    jobs=[]
    def draft(name,command,args,threads,memory,seconds,disk,outputs,*,gpu=False,fit=False,card='U4'):
        jobs.append(dict(id=name,command=command,args=args,threads=threads,memory=memory,
                         seconds=seconds,disk=disk,outputs=list(map(str,outputs)),gpu=gpu,fit=fit,card=card))
    draft('07-capacity-dimension-qualification-v1','qualify',[],2,2,90,.005,[QUAL],card='U0')
    for c in cells:
        name=c['id']; ds=c['dataset']
        draft('30-fit-'+name,'fit',[name],4,40,13600,2.7,[SECONDARY/'fits'/name/'fit.json'],gpu=True,fit=True)
        draft('05-archive-'+name,'archive',[name],2,3,900,.8,[ROOT/'archives'/f'{name}.json'],card='U0')
        draft('12-project-'+name,'project',[name],4,16,600,.08,[SECONDARY/'projections'/name/'complete.json'],gpu=True)
        for u in (fits.SHORT,fits.LONG):
            draft(f'16-score-{name}-u{u}','score',[name,u],4,10,1200,.02,[ROOT/'scores'/f'{name}-u{u}.json'])
            draft(f'19-capacity-factorial-{ds}-u{u}','factorial',[ds,u],2,4,300,.01,[ROOT/'reports'/f'capacity-factorial-{ds}-u{u}.json'])
        draft('19-capacity-geometry-'+ds,'geometry',[ds],2,4,1800,.02,[ROOT/'reports'/f'capacity-geometry-{ds}.json'])
        draft('15-capacity-density-project-'+ds,'density_project',[ds],8,16,1800,.06,[SECONDARY/'capacity-density'/ds/'complete.json'],card='U6')
        draft('16-capacity-density-pilot-'+ds,'density_pilot',[ds],2,8,300,.005,[ROOT/'reports'/f'capacity-density-pilot-{ds}.json'],card='U6')
        for n,seconds in ((1000000,1200),(4000000,3600)):
            draft(f'18-capacity-density-{ds}-r{n}','density_score',[ds,n],4,12,seconds,.02,[ROOT/'density-scores'/f'{name}-clean-r{n}.json'],card='U6')
            draft(f'19-capacity-density-factorial-{ds}-r{n}','density_factorial',[ds,n],2,4,300,.01,[ROOT/'reports'/f'capacity-density-factorial-{ds}-r{n}.json'],card='U6')
    bounds=forecast(jobs)
    with admission_lock(ROOT):
        actual=campaign_disk_used(ROOT)
        # Two fits are serial and the first archive is a dependency of the second.
        # .85GiB includes retained weights/full-state archive/exposure, .2GiB
        # all small new evaluation artifacts, .2GiB remains for closeout.
        peak=actual/GIB+.85+2.7+.2+.2
        assert peak<=6, f'No feasible serial storage forecast: {peak:.3f}GiB'
        assert shutil_free('/data')/GIB-(.85+2.7+.2)>=60
        c=contract(); assert datetime.now(timezone.utc).timestamp()+2*13620 < datetime.fromisoformat(c['new_fit_cutoff_utc']).timestamp()
        immutable(REG,dict(status='registered',experiment_id=EXPERIMENT,created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'),parent=bind(fits.REG),sources=sources,
            roles=parent['roles'],cells=cells,storage_release=bind(storage_proof),
            hypothesis='Network width changes the useful persistent3D operating range and may interact with dimension; quantify both main effects and their paired difference of differences.',
            controls='Existing4M support/source graph,seed42,successful-update clock650874,quarter-support negative window,full16384pair batch. New width2048/d3 cells complete the retained width1024/2048 by dimension2/3 factorial in both datasets. Equal updates are not equal compute.',
            data_roles='Existing exposed dev/calibration/alignment/fitted roles only; existing clean1M/4M references. Encoder/PCA exposure inherited. Sealed confirmation/fresh reserves remain closed.',
            inherited_qualification=bind(ROOT/'reports/training-observation-d3-v1.json'),
            qualification_scope='The completed exact observation/resume fixture already used width2048/native3D/fullbatch16384. Reuse it; check parameter counts and matched shared-body initialization before the new fits. No seed/draw replication.',
            evaluation='Primary1M profiles at323102 and650874 with full six-budget/tail/coverage/collision/source-excess/region profile. Full-horizon16K broad-geometry panel. Separate CPU-FP32 clean1M/4M dual current/fixed1M targets; no full-corpus width claim.',
            comparisons=['width_2d','width_3d','dimension_small','dimension_medium','width_dimension_interaction'],
            gates=parent['gates'],uncertainty=parent['uncertainty'],promotion='Not assessed; exploration only.',
            stopping='Fixed horizons and wall bounds. No silent schedule, batch or gate change. Bounded interrupted work preserves full state and costs. Failed/inconclusive cells remain unresolved. Changed hypotheses require new identities.',
            forecasts=dict(**bounds,actual_campaign_gib=actual/GIB,serial_peak_gib=peak,
                           per_fit_peak_gib=2.7,per_completed_fit_retained_gib_bound=.85,
                           matched_2d_fit_seconds=[read(checked(v['baseline_fit']))['fit_seconds'] for v in cells],
                           fit_wall_formula='13600seconds: matched2048/2D4M fit~10321seconds plus~25% and preparation allowance; same graph/shape except one output dimension.',
                           density_cost_gate='1M calibration256query dual-score time; bound=4*pilot*population_ratio*log2(n)/log2(1M)*2.5+180;<=1200/3600 per tier.'),
            stages=jobs))
        previous_archive=None
        for d in jobs:
            command=d['command']; module=MODULE+'.capacity_dimension' if command in ('fit','archive','project','score','qualify') else MODULE+'.capacity_dimension_evaluate'
            j=spec(d['id'],module,[command,*d['args']],threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],fit=d['fit'],outputs=d['outputs'],card=d['card'],experiment=EXPERIMENT,registration=REG,sources=paths,category='preparation' if command in ('qualify','archive') else 'experiment')
            j['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
            deps=[]
            def need(p):deps.append(dict(path=str(p),status='complete'))
            if command!='qualify':need(QUAL)
            if command=='fit':
                if previous_archive:need(previous_archive)
                j['priority']=35
                previous_archive=ROOT/'archives'/f'{d["args"][0]}.json'
            elif command in ('archive','project'):need(SECONDARY/'fits'/d['args'][0]/'fit.json')
            elif command=='score':need(SECONDARY/'projections'/d['args'][0]/'complete.json')
            elif command=='factorial':need(ROOT/'scores'/f'{d["args"][0]}-A4000000-w2048-d3-s42-u{d["args"][1]}.json')
            elif command=='geometry':need(SECONDARY/'projections'/f'{d["args"][0]}-A4000000-w2048-d3-s42'/'complete.json')
            elif command=='density_project':need(SECONDARY/'fits'/f'{d["args"][0]}-A4000000-w2048-d3-s42'/'fit.json')
            elif command=='density_pilot':need(SECONDARY/'capacity-density'/d['args'][0]/'complete.json')
            elif command=='density_score':need(ROOT/'reports'/f'capacity-density-pilot-{d["args"][0]}.json')
            elif command=='density_factorial':need(ROOT/'density-scores'/f'{d["args"][0]}-A4000000-w2048-d3-s42-clean-r{d["args"][1]}.json')
            enqueue(j,deps)
        immutable(ROOT/'audits/capacity-dimension-enrollment-v1.json',dict(status='complete',registration=bind(REG),jobs=[d['id'] for d in jobs],forecasts=bounds,created_utc=now()))
    print(json.dumps(bounds,indent=2))


def shutil_free(path):
    import shutil
    return shutil.disk_usage(path).free


def validate():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def qualify():
    import torch
    from basemap.pumap.parametric_umap.models.mlp import ResidualBottleneckMLP
    r=validate(); q=read(checked(r['inherited_qualification']))
    assert q['bitwise_observation_weights_equal'] and q['bitwise_resume_weights_equal'] and q['exposure_resume_equal'] and q['full_batch16384']
    torch.set_num_threads(2); models={}
    for d in (2,3):
        torch.manual_seed(42);m=ResidualBottleneckMLP(768,2048,d,num_layers=3)
        assert sum(p.numel() for p in m.parameters())==12595714+(d-2)*2049
        models[d]=m.state_dict()
    keys=[k for k in models[2] if not k.startswith('proj_out.')]
    assert all(torch.equal(models[2][k],models[3][k]) for k in keys)
    immutable(QUAL,dict(status='complete',registration=bind(REG),parameter_count=12597763,
        shared_body_initialization_exact=True,shared_tensors=keys,inherited_exact_resume=q['registration'],
        scope='Source/shape check; inherited full2048/native3D observer fixture supplies numerical trajectory/resume qualification.',completed_utc=now()))


def fit(name):
    validate();fits.run(name,str(REG))


def project(name):
    validate();evaluate.REG=REG;evaluate.project(name)


def score(name,u):
    validate();evaluate.REG=REG;evaluate.score(name,u)


def archive_fit(name):
    validate();archive.archive(name)


if __name__=='__main__':
    command=sys.argv[1]
    (archive_fit if command=='archive' else globals()[command])(*sys.argv[2:])
