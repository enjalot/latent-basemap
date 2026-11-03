"""One bounded end-to-end check after the H46 cutoff explanation."""
from .common import *
from . import tapered_root_pipeline as study,tapered_root_performance as performance
from . import chart_capacity_work_register as budgets
from .scheduler_v3 import admission_lock
from .jobs import spec,enqueue
import ast
import sys


def stages():
    result=[]
    def add(step,action,ds='shared',window=None,seconds=120,threads=2,memory=4,disk=.001,gpu=False,output=None,deps=()):
        name=f'85-tapered-root-{step:02d}-{action}-{ds}'+('' if window is None else '-'+str(window))
        result.append(dict(id=name,action=action,dataset=ds,window=window,seconds=seconds,threads=threads,memory=memory,disk=disk,gpu=gpu,fit=False,outputs=[str(output)],dependencies=[dict(path=str(p)) for p in deps]))
        return ROOT/'jobs'/name/'receipt.json'
    q=add(0,'qualify',output=study.QUAL)
    for ds in ('openalex','monet'):
        out=study.directory(ds)
        projection=add(1,'project',ds,seconds=1800,threads=4,memory=16,disk=.036,gpu=True,output=out/'projection-attempt.json',deps=[q]);scores=[]
        for n in study.WINDOWS:scores.append(add(2,'score',ds,n,seconds=600,memory=12,disk=.003,output=out/f'score-{n}-attempt.json',deps=[projection]))
        add(2,'movement',ds,seconds=180,memory=6,disk=.002,output=out/'movement.json',deps=[projection])
        add(3,'compare',ds,seconds=300,memory=6,disk=.004,output=out/'contrasts.json',deps=scores)
        add(3,'performance',ds,seconds=180,threads=4,memory=12,disk=.002,gpu=True,output=out/'performance.json',deps=[projection])
    return result


def draft():
    p=read(study.cutoff.paths.REG);fine=read(study.native.REG);diagnosis=read(study.cutoff.REG);inputs={}
    assert fine['kernel']==p['kernel']
    for ds in ('openalex','monet'):
        inp=p['inputs'][ds]
        inputs[ds]=dict(prepare_16=inp['support_prepare'],root_projection=inp['root_projection'],cohort_projection=inp['cohort_projection'],
            source_roles=p['source_roles'][ds],state_64=p['fine_states'][ds],truth=inp['truth'],boundary_paths=bind(study.cutoff.paths.directory(ds)/'paths.json'),
            fits={'16':inp['teacher_fit_d3'],'64':bind(study.native.directory(ds)/'fit-d3.json')},
            retained={'16':bind(ROOT/'retentions/closed-support-charts-v1'/f'{ds}-d3-clean1m-and-queries.npz'),'64':bind(ROOT/'retentions/closed-finer-support-v1'/f'{ds}-d3-clean1m-and-queries.npz')},
            baseline_profiles={'16':bind(ROOT/'hierarchy'/ds/'local-support-v1/1000000-d3_dense.json'),'64':bind(ROOT/'hierarchy'/ds/'finer-support-v1/1000000-dense.json')})
        for k,v in inputs[ds].items():
            if set(v)=={'path','sha256'}:checked(v)
            else:
                for b in v.values():checked(b)
    paths=list(dict.fromkeys([__file__,study.__file__,performance.__file__,budgets.__file__,*[b['path'] for parent in (p,fine,diagnosis) for b in parent['sources']]]))
    for path in paths:ast.parse(Path(path).read_text())
    return inputs,paths,stages(),p['kernel']


def inspect():
    inputs,paths,jobs,kernel=draft();f=budgets.forecast(jobs)
    f['prospective_storage_plus_one_gpu_materialization_gib']=f['prospective_storage_with_all_reservations_and_closeout_gib']+.037
    print(json.dumps(dict(sources=len(paths),stages=len(jobs),forecast=f,failures=budgets.failures(f)),indent=2))


def register():
    assert not study.REG.exists();inputs,paths,jobs,kernel=draft();review=ROOT/'audits/tapered-root-pipeline-prospective-review-v1.json'
    assert read(review)['status']=='passed' and read(review)['sources']==[bind(p) for p in paths]
    retirement=ROOT/'retentions/closed-scaled-state-v1/complete.json';assert read(retirement)['status']=='complete' and read(retirement)['both_query_and_pair_rng_retained']
    qualifications=[bind(study.native.QUAL),bind(ROOT/'reports/native-support-exact-selection-v2.json')]
    for b in qualifications:assert read(checked(b))['status']=='passed'
    with admission_lock(ROOT):
        f=budgets.forecast(jobs);assert not budgets.failures(f),budgets.failures(f)
        assert f['prospective_storage_with_all_reservations_and_closeout_gib']+.037<6
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],inputs=inputs,kernel=kernel,stages=jobs,forecasts=f,
            prospective_review=bind(review),completed_retirement=bind(retirement),cutoff_qualification=bind(study.cutoff.QUAL),inherited_qualifications=qualifications,
            hypothesis='Zeroing the15th anchor weight may suppress the measured root interpolation jumps at low incremental request cost, but changed routing can harm visibility, local quality or display agreement. End-to-end effects must be measured before recommending the kernel.',
            change='One fixed new root insertion version: use the existing canonical FP32 cosine nearest15 over65536 support, original exponential width max(d15-d1,1e-6), subtract the15th unnormalized weight and renormalize. Uniform fallback if the remaining sum<=1e-15, always counted. Unlike H46, production source distances stay FP32. No parameter sweep.',
            frozen='Same original fitted2D root support coordinates,16/64 nested trees,262144 native3D teacher fits,training owners,negative candidates and source preprocessing. No fitting. New query/reference root coordinates and ownership can differ from the old version. Each version remains a fixed function under arrivals.',
            roster='Both datasets,1M clean reference prefix and all5120 existing dev/cal queries, scored on the same1024 exposed density families. New16/64 routed native3D maps evaluated independently. Same original H44 finite bracket vectors are a separate root-motion diagnostic, not a re-bisection of the new map.',
            controls='Reconstruct every original root coordinate bitwise on all1M references and5120 queries. Original root-kernel calibration native outputs must match both retained teachers. Whenever ownership is unchanged, every candidate native coordinate must equal its old value. Singleton/reverse/duplicate/reference witness/reload parity and exact nested-parent identities required.',
            quality='Four full source-target profiles and paired old/new contrasts: six budgets, tails/zero, coverage/excluded/eligible-missed mass, inverse budget, source excess, collisions/density and fixed original source/overview cohorts. Report new eligible counts and owner changes. No source-truth renormalization by visibility.',
            gates='Quality preservation reported separately for each16/64 map: B15/B250/B2000 lower95%CI>=-.005, zero-B15 upper<=.01. Smooth root traces alone do not pass these gates or establish a seamless learned hierarchy. No promotion.',
            movement='Frozen original training-only native-to-root-z0 alignments define a shared display gauge. Report aligned detail shifts, root shifts, changed owners and old/new detail-overview disagreement on exposed families; never directly subtract unrelated native chart coordinates. Preserve all finite H44 root traces with explicit synthetic scope.',
            cost_gates='Per dataset1800s GPU projection bound; after warmup,4*calibration1024 compute*(1M+5120)/1024+2*inherited4MsourceIO/4+120 must fit remaining bound. Each600s CPU score retains4*calibrationrank*1024/pilot+60 after dense all-target/top15 witnesses. Witness first calibration point per represented new owner, else first frozen dev point, with fallback owners disclosed.',
            performance='Old/new kernel in each16/64 view, three alternating1/32/256/1024 whole source/PCA/root/routing/native-insertion requests. Both layouts resident prototype; cold new16 first point; request invariance before interpreting cost. Shared-host timing observations, no production tails or causal speed ratio. Encoding/index/render/network excluded.',
            resources='One120s CPU qualifier; per dataset1800s GPU projection,.036GiB, two600s CPU profiles,.003each,180s CPU movement,.002,300s CPU comparison,.004,180s GPU performance,.002. Full.109GiB new reservation plus.037GiB one-GPU materialization and.2GiB closeout checked after actual completed retirement.',
            stopping='One bounded changed kernel in both datasets. No unchanged retry or gate change. Independent cells continue after unrelated failure. Full end-to-end job bounds must fit numerical cutoff; no model fit is admitted. All failures, source/PCA reads, reconstruction and evaluation charged.',
            uncertainty='Exposed fixed-family comparisons and selected synthetic paths; no confirmation, reserve, new data/embedding/source graph, seed/draw replication, full-corpus or universal-transfer inference.',
            identifiability='Root taper changes routing, reference visibility and routed teacher placement together. Same-owner coordinate identity isolates where geometry is unchanged; this is not learned multiscale sharing or a repair of mismatched local heads.',promotion='Not assessed'))
        for d in jobs:
            module=MODULE+'.tapered_root_performance' if d['action']=='performance' else MODULE+'.tapered_root_pipeline'
            args=['run',d['dataset']] if d['action']=='performance' else [d['action']]+([] if d['dataset']=='shared' else [d['dataset']])+([] if d['window'] is None else [str(d['window'])])
            j=spec(d['id'],module,args,threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],fit=False,outputs=d['outputs'],card='U6',experiment=study.EXPERIMENT,registration=study.REG,sources=paths)
            j['research_phase']='larger_followup';j['priority']=12 if d['action'] in ('qualify','project') else 25
            enqueue(j,[dict(path=str(study.ENROLLED),status='complete'),*d['dependencies']])
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[d['id'] for d in jobs],forecast=f,created_utc=now()))
    print(json.dumps(dict(registration=bind(study.REG),forecast=f),indent=2))


if __name__=='__main__':globals()[sys.argv[1]]()
