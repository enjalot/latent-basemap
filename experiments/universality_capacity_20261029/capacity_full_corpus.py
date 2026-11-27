"""Prospective full-population width/dimension comparison, reusing frozen fits."""
from .common import *
from . import capacity_dimension as parent, capacity_dimension_evaluate as factor, density
from .jobs import spec, enqueue
from experiments.universality_capacity_20261028 import profiles, contrasts
import math
import sys
import time
import numpy as np

REG=ROOT/'registrations/capacity-full-corpus-v1.json'
ENROLLED=ROOT/'audits/capacity-full-corpus-enrollment-v1.json'
EXPERIMENT='UC-B2-U6-capacity-full-corpus-v1'
COUNTS={'openalex':{'clean':6275644,'serving':18275644},
        'monet':{'clean':69722800,'serving':92722800}}
PROJECT_SECONDS={'openalex':3000,'monet':21600}
SCORE_SECONDS={'openalex':{'clean':2400,'serving':5000},
               'monet':{'clean':11000,'serving':11000}}


def name(ds,width=2048):return f'{ds}-A4000000-w{width}-d3-s42'
def folder(ds):return ROOT/'capacity-full-corpus'/ds
def profile_paths(ds,policy,n):
    return [PREV/'density-scores'/f'{ds}-n4000000-w{w}-{policy}-r{n}.json' for w in (1024,2048)]+[
        ROOT/'density-scores'/f'{name(ds,w)}-{policy}-r{n}.json' for w in (1024,2048)]


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def cost(ds):
    """Cost-only admission; no quality value enters either forecast."""
    r=registry();out=folder(ds);out.mkdir(parents=True,exist_ok=True)
    old=read(checked(r['inherited'][ds]['small3d_projection']))
    partial_path=SECONDARY/'capacity-density'/ds/'complete.json';partial=read(partial_path)
    assert partial['clean_rows']==4000000 and partial['cell']['width']==2048
    p=ROOT/'reports'/f'capacity-density-pilot-{ds}.json';pilot=read(p)
    oldpilot=read(checked(r['inherited'][ds]['small3d_pilot']))
    scale=COUNTS[ds]['serving']/4000000
    candidates={'new_4m_total_extrapolation':scale*partial['elapsed_seconds'],
                'old_full_source_io_plus_new_width_inference':old['source_read_seconds']+scale*partial['inference_seconds']}
    predicted=2*max(candidates.values())+600
    immutable(out/'projection-cost.json',dict(status='admitted' if predicted<=PROJECT_SECONDS[ds] else 'resource_limited',
        registration=bind(REG),dataset=ds,predicted_seconds=predicted,bound_seconds=PROJECT_SECONDS[ds],
        unguarded_estimates=candidates,formula='2*max(new4M total extrapolation, old full source IO + new4M inference extrapolation)+600',
        partial_projection=bind(partial_path),inherited_projection=r['inherited'][ds]['small3d_projection'],
        scope='Timing only, shared workstation/cache observations; not a cost-speedup claim.',created_utc=now()))
    ratio=max(1.,pilot['rank_and_dual_score_seconds']/max(1.,oldpilot['rank_and_dual_score_seconds']))
    for policy,n in COUNTS[ds].items():
        b=r['inherited'][ds]['profiles'][policy][2];oldscore=read(checked(b))
        predicted=4*oldscore['elapsed_seconds']*ratio
        immutable(out/(policy+'-cost.json'),dict(status='admitted' if predicted<=SCORE_SECONDS[ds][policy] else 'resource_limited',
            registration=bind(REG),dataset=ds,reference_policy=policy,reference_rows=n,
            predicted_seconds=predicted,bound_seconds=SCORE_SECONDS[ds][policy],
            formula='4*matched small3D full-population elapsed*max(1,new1M cal rank/old1M cal rank)',
            pilot=bind(p),old_pilot=r['inherited'][ds]['small3d_pilot'],matched_score=b,
            calibration_only=True,quality_used_for_selection=False,created_utc=now()))
    immutable(out/'cost.json',dict(status='complete',registration=bind(REG),dataset=ds,
        decisions=[bind(out/(v+'-cost.json')) for v in ('projection','clean','serving')],
        scope='Each cost-limited population remains unresolved independently; no automatic bound increase or retry.',completed_utc=now()))


def project(ds):
    registry();gate=read(folder(ds)/'projection-cost.json');assert gate['status']=='admitted'
    density.REG=REG;density.project(name(ds))


def verify(ds):
    start=time.monotonic();r=registry();p=SECONDARY/'density'/name(ds)/'complete.json';new=read(p)
    old=read(checked(r['inherited'][ds]['small3d_projection']))
    pp=SECONDARY/'capacity-density'/ds/'complete.json';partial=read(pp)
    assert new['serving_rows']==old['serving_rows']==COUNTS[ds]['serving']
    assert new['source_chunk_sha256']==old['source_chunk_sha256']
    assert new['model']==partial['model'] and new['evaluation']==partial['evaluation']
    assert new['clean_to_serving']==old['clean_to_serving']
    assert np.array_equal(np.load(checked(new['queries'])),np.load(checked(partial['queries'])))
    full=np.load(checked(new['serving_coordinates']),mmap_mode='r')
    small=np.load(checked(partial['clean_coordinates']),mmap_mode='r')
    mapping=np.load(checked(new['clean_to_serving']),mmap_mode='r')
    assert len(mapping)==COUNTS[ds]['clean'] and len(small)==4000000 and full.shape==(COUNTS[ds]['serving'],3)
    for a in range(0,len(small),65536):
        end=min(a+65536,len(small))
        assert np.array_equal(small[a:end],full[mapping[a:end]]),a
    for a in range(0,len(full),1000000):assert np.isfinite(full[a:a+1000000]).all()
    immutable(folder(ds)/'verified.json',dict(status='complete',registration=bind(REG),dataset=ds,
        full_projection=bind(p),partial_projection=bind(pp),inherited_projection=r['inherited'][ds]['small3d_projection'],
        same_full_source_stream_hash=True,all_query_coordinates_exact=True,clean4m_coordinates_exact=True,
        finite_full_coordinates=True,rows=COUNTS[ds],
        scope='Full source-vector stream identity versus retained small3D manifest; exact canonical CPU-FP32 parity with the new width2048 clean4M projection. Retired small3D coordinate payload is neither required nor claimed present.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def score(ds,policy):
    registry();assert policy in COUNTS[ds]
    assert read(folder(ds)/(policy+'-cost.json'))['status']=='admitted'
    assert read(folder(ds)/'verified.json')['status']=='complete'
    density.REG=REG;density.score(name(ds),policy,COUNTS[ds][policy])


def factorial(ds,policy):
    start=time.monotonic();registry();n=COUNTS[ds][policy];pp=profile_paths(ds,policy,n)
    rec=[read(p) for p in pp]
    for r in rec:assert r['status']=='complete' and r['reference_policy']==policy and r['reference_rows']==n
    ep=PREV/'data'/ds/'evaluation-v1/complete.json';er=read(ep);q=np.load(checked(er['queries']))
    out={}
    for readout in ('current','fixed_1m_targets'):
        arrays=[dict(np.load(checked(r['per_query'][readout]))) for r in rec];factor.paired(arrays)
        values=np.stack([contrasts.features(a) for a in arrays]);families=q['families'][arrays[0]['query_pack_positions']]
        out[readout]=[dict(name=label,coefficients=c,paired=profiles.mean_intervals(np.tensordot(np.asarray(c),values,axes=(0,0)),families)) for label,c in factor.COEFFICIENTS.items()]
    immutable(folder(ds)/(policy+'-factorial.json'),dict(status='complete',registration=bind(REG),dataset=ds,
        reference_policy=policy,reference_rows=n,order=factor.ORDER,profiles=[bind(p) for p in pp],
        feature_names=factor.feature_names(arrays[0]),readouts=out,evaluation=bind(ep),
        validity='Exact paired query/source-truth/budget identities; retained two2D and small3D profiles, only new wide3D profile computed. Canonical CPU-FP32 coordinates and CPU-FP64 source truth.',
        mechanism='Width and dimension effects and their paired interaction under the actual largest eligible population. Same fitted model versions as1M/4M, not a new fit or new training sample.',
        utility='Full absolute profiles retain six budgets, zero/tails, source excess, coverage, density/collisions and source cohorts. Clean and serving populations are separate estimands.',
        uncertainty='Conditional2000 family intervals on1024 exposed density-development queries; not fit/draw or simultaneous inference.',
        promotion='Not assessed.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def density_response(ds):
    start=time.monotonic();registry();n=COUNTS[ds]['clean'];pp=[profile_paths(ds,'clean',count) for count in (1000000,4000000,n)]
    records=[[read(p) for p in row] for row in pp]
    er=read(PREV/'data'/ds/'evaluation-v1/complete.json');q=np.load(checked(er['queries']))
    out=[]
    for model,label in enumerate(factor.ORDER):
        for readout in ('current','fixed_1m_targets'):
            arrays=[dict(np.load(checked(row[model]['per_query'][readout]))) for row in records]
            for a in arrays[1:]:
                for key in ('query_ids','query_pack_positions','budget_labels'):assert np.array_equal(a[key],arrays[0][key])
            if readout=='fixed_1m_targets':
                factor.paired(arrays)
                for a,b in zip(arrays,arrays[1:]):
                    assert np.array_equal(a['budgets'][:3],b['budgets'][:3])
                    assert np.all(b['recall'][:,:3]<=a['recall'][:,:3]+1e-12)
            features=[contrasts.features(a) for a in arrays];families=q['families'][arrays[0]['query_pack_positions']]
            for a,b in ((0,2),(1,2)):
                out.append(dict(model=label,target=readout,from_references=(1000000,4000000,n)[a],to_references=n,
                    paired=profiles.mean_intervals(features[b]-features[a],families)))
    immutable(folder(ds)/'clean-density-response.json',dict(status='complete',registration=bind(REG),dataset=ds,
        reference_counts=[1000000,4000000,n],profiles=[[bind(p) for p in row] for row in pp],order=factor.ORDER,
        comparisons=out,feature_names=factor.feature_names(arrays[0]),fixed_target_fixed_budget_monotonicity=True,
        scope='Same1024 exposed density-development query families. Current-source-target change and fixed1M-target competition are separate. Fractional candidate budgets grow with population; monotonicity asserted only for B15/B250/B2000. Clean and serving populations are not pooled.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def register():
    from .scheduler_v3 import admission_lock,campaign_disk_used
    from .operational import contract
    import shutil
    prior=parent.validate();inherited={}
    for ds in COUNTS:
        old=SECONDARY/'density'/name(ds,1024)/'complete.json';assert read(old)['serving_rows']==COUNTS[ds]['serving']
        inherited[ds]=dict(small3d_projection=bind(old),small3d_pilot=bind(ROOT/'reports'/f'density-pilot-{name(ds,1024)}.json'),
            truth=bind(PREV/'data'/ds/'density-truth-v1/complete.json'),profiles={})
        truth=read(checked(inherited[ds]['truth']))
        for policy,n in COUNTS[ds].items():
            assert f'{policy}-{n}' in truth['records']
            pp=profile_paths(ds,policy,n)[:3]
            for p in pp:
                v=read(p);assert v['status']=='complete' and v['reference_rows']==n and v['reference_policy']==policy
                for b in v['per_query'].values():checked(b)
            inherited[ds]['profiles'][policy]=[bind(p) for p in pp]
    paths=list(dict.fromkeys([str(__file__),str(factor.__file__),str(density.__file__),str(parent.__file__),*[b['path'] for b in prior['sources']]]))
    jobs=[]
    def add(action,ds,args=(),seconds=180,threads=2,memory=4,disk=.002,outputs=(),deps=()):
        jobs.append(dict(id='35-capacity-full-'+action+'-'+ds+('-'+'-'.join(args) if args else ''),action=action,dataset=ds,args=list(args),
            seconds=seconds,threads=threads,memory=memory,disk=disk,gpu=False,outputs=list(map(str,outputs)),dependencies=list(deps)))
    def need(p,status='complete'):return dict(path=str(p),status=status)
    archives=[need(ROOT/'archives'/f'{name(ds)}.json') for ds in COUNTS]
    for ds in COUNTS:
        out=folder(ds)
        add('cost',ds,seconds=60,memory=2,outputs=[out/'cost.json'],deps=[*archives,
            need(SECONDARY/'capacity-density'/ds/'complete.json'),need(ROOT/'reports'/f'capacity-density-pilot-{ds}.json')])
        add('project',ds,seconds=PROJECT_SECONDS[ds],threads=8,memory=32 if ds=='monet' else 16,disk=1.1 if ds=='monet' else .25,
            outputs=[SECONDARY/'density'/name(ds)/'complete.json'],deps=[need(out/'cost.json'),need(out/'projection-cost.json','admitted')])
        add('verify',ds,seconds=300,memory=4,outputs=[out/'verified.json'],deps=[need(SECONDARY/'density'/name(ds)/'complete.json')])
        for policy,n in COUNTS[ds].items():
            add('score',ds,[policy],seconds=SCORE_SECONDS[ds][policy],threads=4,memory=32,disk=.01,
                outputs=[profile_paths(ds,policy,n)[3]],deps=[need(out/'verified.json'),need(out/(policy+'-cost.json'),'admitted')])
            add('factorial',ds,[policy],outputs=[out/(policy+'-factorial.json')],deps=[need(profile_paths(ds,policy,n)[3])])
        add('density_response',ds,outputs=[out/'clean-density-response.json'],deps=[need(out/'clean-factorial.json'),
            need(ROOT/'reports'/f'capacity-density-factorial-{ds}-r1000000.json'),need(ROOT/'reports'/f'capacity-density-factorial-{ds}-r4000000.json')])
    with admission_lock(ROOT):
        bounds=parent.forecast(jobs);h10=read(ROOT/'registrations/hierarchy-frame-translations-v1.json')['forecasts']
        postpeak=h10['post_capacity_peak_gib']+1.39;peak=max(postpeak,h10['combined_peak_gib']);assert peak<=6
        actual=campaign_disk_used(ROOT)/GIB
        for volume in ('/data','/data2'):assert shutil.disk_usage(volume).free/GIB>=60
        assert shutil.disk_usage('/data').free/GIB-max(0,peak-actual)>=60
        assert shutil.disk_usage('/').free/GIB>=20
        # Allows2h for the remaining wide fit/archive; the two full MONET scores
        # are conservatively serial here. H10 and OpenAlex use independent slots.
        path_seconds=2*3600+PROJECT_SECONDS['monet']+sum(SCORE_SECONDS['monet'].values())+1500
        assert datetime.now(timezone.utc).timestamp()+path_seconds<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        immutable(REG,dict(status='registered',experiment_id=EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),
            parent=bind(parent.REG),sources=[bind(p) for p in paths],inherited=inherited,reference_counts=COUNTS,
            question='Does added network width improve native2D/3D reliable unseen-point placement at the full eligible reference populations?',
            hypothesis='A width gain at1M/4M can persist, vanish or reverse as more candidates compete. Existing full-population controls permit the same four-cell factorial without another fit.',
            design='Reuse all four existingA4M/seed42/LONG650874 models per dataset. Compute only width2048/native3D full serving coordinates, reuse their clean view by the frozen clean-to-serving map. Two retained2D profiles and small3D profiles provide controls. No new training, embeddings, samples, relationships or memberships.',
            roles='Same1024 exposed density-development query families,CPU-FP64 source truth, and existing clean/serving reference populations. Original1M targets retained separately for each policy. Clean excludes the frozen union of proposed training and query families; serving may include fitted records. All confirmation and sealed reserves stay closed.',
            evaluation='Full width/dimension factorial and interaction at both full clean and full serving population, six budgets, zero/tails/inverse reachability, source excess, source cohorts, coverage and map density/collisions. Clean1M→4M→full paired density response with current/fixed targets separate. Absolute profiles and uncertainty remain mandatory; no fine-resolution claim from relative gains alone.',
            validity='Reuse qualified exact dual ranking. Before scoring, verify the full source-vector stream hash against the original small3D projection manifest, every query and all4M overlapping clean coordinates bitwise against the new canonical CPU projection, finite full coordinates and identical reference mapping. Retired old full coordinate caches are not required.',
            uncertainty='Conditional2000 family bootstrap for fixed fits and exposed query families; not fit/draw or simultaneous uncertainty. Exploration, not replication or confirmation.',
            gates=prior['gates'],promotion='Not assessed.',
            stopping='Fixed per-stage bounds. Projection and each population have independent cost gates using recorded input/compute timings, never quality. Cost-limited stages remain unresolved; no automatic retries or bound escalation. Failures and partial work charged. Existing successful coordinate prefixes/manifests and durable queues retained; an interrupted full projection requires a separately reviewed continuation, not an automatic resumability claim.',
            forecasts=dict(**bounds,new_retained_gib_bound=1.39,post_capacity_peak_gib=postpeak,combined_peak_gib=peak,
                projection_seconds=PROJECT_SECONDS,score_seconds=SCORE_SECONDS,conservative_monet_path_seconds=path_seconds,
                projection_formula='2*max(new4M total*(fullserving/4M),old full source IO+new4M inference*(fullserving/4M))+600',
                score_formula='4*matched small3D full-population elapsed*max(1,new1M cal rank/old1M cal rank)',
                storage_dependency='Both widefit archives precede every cost decision; full coordinate caches cannot overlap their large fit scratch. Independent CPU scoring and H10 GPU work retain aggregate resource checks.',
                deadline='All stages must finish by hour35; final hour and8CPUh/.2GiB reserved for closeout. No extension.'),stages=jobs))
        for d in jobs:
            j=spec(d['id'],MODULE+'.capacity_full_corpus',[d['action'],d['dataset'],*d['args']],threads=d['threads'],memory=d['memory'],
                seconds=d['seconds'],disk=d['disk'],outputs=d['outputs'],card='U6',experiment=EXPERIMENT,registration=REG,sources=paths,
                category='preparation' if d['action'] in ('cost','verify') else 'experiment')
            j['research_phase']='larger_followup';enqueue(j,[need(ENROLLED),*d['dependencies']])
        immutable(ENROLLED,dict(status='complete',registration=bind(REG),jobs=[d['id'] for d in jobs],forecasts=bounds,created_utc=now()))
    print(json.dumps(read(REG)['forecasts'],indent=2))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
