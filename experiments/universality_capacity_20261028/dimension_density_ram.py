"""Cost-gated native16D density profiles, with coordinates held only in RAM."""
from .common import *
from .jobs import spec, enqueue
from . import sources, dimension_fits, dimension_projections_v2, density_scores, profiles, contrasts
import numpy as np
import sys, time, math, gc

REG = ROOT/'registrations/U6-native16D-density-ram-v1.json'


def inputs():
    from experiments.benchmark_20261019 import metrics, map_rank_tree, truth
    return [__file__, sources.__file__, dimension_fits.__file__, dimension_projections_v2.__file__,
            density_scores.__file__, profiles.__file__, contrasts.__file__, metrics.__file__,
            map_rank_tree.__file__, truth.__file__, REPO/'basemap/pumap/parametric_umap/core.py',
            REPO/'basemap/pumap/parametric_umap/models/mlp.py']


def register():
    tiers={ds:{policy:sorted(v['references'] for v in read(ROOT/'data'/ds/'density-truth-v1/complete.json')['records'].values() if v['policy']==policy)
               for policy in ['clean','serving']} for ds in ['monet','openalex']}
    immutable(REG, dict(status='registered',experiment_id='UC-U6-native16D-density-ram-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in inputs()],parent_fit=bind(dimension_fits.REG),
        question='Does the small-body native16D intervention change density sensitivity on the identical CPU-path development queries and current/fixed source targets?',
        hypothesis='More output dimensions may reduce crowding at fixed support/body/work, but a1M-reference gain need not survive larger competitors. Compare all profile axes and the change of the dimension effect from1M.',
        evidence_context='Registered after2D density and paired outcomes, before any native16D fit outcome. Exploratory continuation, not confirmation. No new fit, hyperparameter selection, gate or promotion claim.',
        roster='Both spaces; A4M width1024 seed42 checkpoint650874, native16D versus the existing matching2D CPU density profiles. The same frozen1024 density-development queries; both clean/serving policies and all originally registered tiers.',tiers=tiers,
        execution='Hold FP32 native16D reference coordinates in bounded host RAM, reuse them across every admitted tier, and release at stage end. Project the shortest serving prefix containing both selected serving tiers and the actual mapped clean prefixes; clean-prefix size is not serving-prefix size. No persistent full-corpus coordinate or embedding cache. Save each complete per-tier profile before proceeding.',
        arithmetic='Fixed4096 padded CPU FP32 inference, strict calibration reverse parity; existing qualified CPU FP64 source truth and exact FP64 map-rank tree with exhaustive fallback. Full fractional ties, stable-ID self exclusion and all original budget/profile definitions. This CPU path is separate from the primary GPU-coordinate/source-truth contract.',
        profiles='B15/250/2000 and0.01/0.1/1percent budgets; conditional2000-family intervals, zero rates, all retrieval tails/coverage/loss categories, inverse10/25/50/75/90percent budgets, source-distance severity, exact full-coordinate collisions with signed-zero canonicalization, normalized map radius and actual costs. Paired16D-minus2D effects and their changes from1M for both current and fixed targets.',
        admission='First256 calibration queries against clean1M, fitted16D model. Time source read, CPU projection, exact dual scoring and full-coordinate collision profiling. Forecast each complete nested ceiling group1M,4M,16M,full:1.5*projected source+inference cost at the actual required serving-prefix length plus3*sum((4*pilot dual-score time+pilot full-collision time)*R/1M*log2(R)/log2(1M))+600seconds. Select the largest group whose time-only forecast is at most3hours MONET/2hours OpenAlex and fits the remaining ordinary-work deadline with15minutes margin. Queue still applies all caps. Omitted larger tiers remain explicitly unexecuted; no query subsampling or precision reduction.',
        resources=dict(each_pilot_seconds=2400,pilot_threads=8,pilot_memory_gib=16,pilot_disk_gib=.01,
                       full_threads=8,monet_memory_gib=48,openalex_memory_gib=24,
                       full_disk_gib=.12,full_max_wall_hours={'monet':3,'openalex':2},
                       new_gpu_hours=0,max_new_cpu_core_hours=51.5,max_new_disk_gib=.28),
        stopping='Qualification/identity/finite-coordinate/reverse-parity/coverage/monotonicity/resource failures stop only the affected stage. No cap or deadline extension. If no complete ceiling group fits, retain the calibrated cost finding and mark density unresolved. Existing fits and primary evaluations proceed independently.',
        limitation='A single fit per dimension and space, conditional query uncertainty, no seed/draw or simultaneous coverage. RAM evaluation is an offline experiment; its projection/tree construction timings are not per-request serving latency. Native16D is not a2D display.'))
    enqueue(spec('19l-d16-density-qualification',MODULE+'.dimension_density_ram',['qualify'],threads=2,memory=2,seconds=300,disk=.001,
                 outputs=[ROOT/'reports/d16-density-qualification-v1.json'],card='U0',experiment='UC-U6-native16D-density-ram-v1',registration=REG,sources=inputs(),category='preparation'))
    for ds in ['openalex','monet']:
        fit=SECONDARY/'fits'/f'{ds}-A4000000-w1024-d16-s42'/'fit.json'
        enqueue(spec('19m-d16-density-cost-'+ds,MODULE+'.dimension_density_ram',['pilot',ds],threads=8,memory=16,seconds=2400,disk=.01,
                     outputs=[ROOT/'reports'/f'd16-density-cost-{ds}-v1.json'],card='U6',experiment='UC-U6-native16D-density-ram-v1',registration=REG,sources=inputs()),
                [dict(path=str(fit),status='complete'),dict(path=str(ROOT/'reports/d16-density-qualification-v1.json'),status='complete')])
        enqueue(spec('19n-d16-density-admit-'+ds,MODULE+'.dimension_density_ram',['admit',ds],threads=1,memory=1,seconds=120,disk=.001,
                     outputs=[ROOT/'reports'/f'd16-density-admission-{ds}-v1.json'],card='U6',experiment='UC-U6-native16D-density-ram-v1',registration=REG,sources=inputs()),
                [dict(path=str(ROOT/'reports'/f'd16-density-cost-{ds}-v1.json'),status='complete')])


def density(rm,rank):
    n,d=rm.shape;total=np.zeros(d,np.float64);squares=0.
    # Exact bytes of finite FP32 vectors, after canonicalizing both signed zeros.
    # A full key is retained: this is not a probabilistic row hash.
    keys=np.empty(n,dtype=np.dtype((np.void,4*d)))
    for a in range(0,n,1000000):
        x=np.asarray(rm[a:a+1000000],np.float32).copy();assert np.isfinite(x).all();x[x==0]=0
        total+=x.sum(0,dtype=np.float64);squares+=np.square(x.astype(np.float64)).sum()
        keys[a:a+len(x)]=x.view(keys.dtype).reshape(-1)
    radius=math.sqrt(max(0,squares/n-float(np.square(total/n).sum())))
    unique,counts=np.unique(keys,return_counts=True)
    return dict(references=n,dimension=d,rms_radius=radius,unique_coordinates=len(unique),
                collision_rows=int(counts[counts>1].sum()),largest_exact_collision=int(counts.max()),
                collision_arithmetic='Exact finite FP32 coordinate bytes with signed zeros canonicalized; no hash approximation.',
                query_map15_radius_over_reference_rms_quantiles=np.quantile(np.sqrt(rank['map_top15_distance_squared'][:,-1])/max(radius,1e-30),[0,.1,.5,.9,.99,1]).tolist())


def qualify():
    from experiments.benchmark_20261019 import metrics, truth
    rng=np.random.default_rng(271028);x=np.tile(np.eye(8,dtype=np.float32),(12,1));ids=np.arange(len(x),dtype=np.int64)
    z=rng.normal(size=(len(x),16)).astype(np.float32);z[8:24]=0;z[9,3]=-0.
    qm=z[:12];qi=ids[:12]
    current=truth.build_truth(x[:12],x,qi,ids,'cosine',k=15,chunk_rows=19)
    fixed=truth.build_truth(x[:12],x[:48],qi,ids[:48],'cosine',k=15,chunk_rows=19)
    fixed['reference_ids_set_sha256']=current['reference_ids_set_sha256']
    both,dispatch=density_scores.dual_scores(qm,z,qi,ids,current,fixed)
    for label,tr in [('current',current),('fixed_1m_targets',fixed)]:
        oracle=metrics.score_exact(qm,z,qi,ids,tr,scaled_fractions=(.0001,.001,.01),chunk_rows=19)
        for key,value in oracle.items():
            if isinstance(value,np.ndarray) and value.dtype.kind in 'iufb':
                np.testing.assert_allclose(both[label][key],value,rtol=0,atol=0,equal_nan=True)
    a=density(z,both['current']);_,counts=np.unique(z,axis=0,return_counts=True)
    assert a['unique_coordinates']==len(counts) and a['collision_rows']==int(counts[counts>1].sum()) and a['largest_exact_collision']==int(counts.max())
    np.testing.assert_allclose(a['rms_radius'],np.sqrt(np.mean(np.sum((z.astype(np.float64)-z.mean(0,dtype=np.float64))**2,axis=1))),rtol=1e-14)
    immutable(ROOT/'reports/d16-density-qualification-v1.json',dict(status='complete',registration=bind(REG),
        native16D_dual_target_exact_exhaustive_parity=True,complete_ties_and_self_exclusion=True,
        full_coordinate_collision_parity_and_signed_zero=True,radius_parity=True,dispatch=dispatch,completed_utc=now()))


def context(ds):
    for b in read(REG)['sources']:checked(b)
    sys.path.insert(0,'/data/latent-basemap/parametric-umap06-site')
    import torch
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True)
    fp=SECONDARY/'fits'/f'{ds}-A4000000-w1024-d16-s42'/'fit.json';fit=read(fp)
    assert fit['status']=='complete' and fit['successful_updates']==650874
    b=fit['inference_models']['650874'];model=ParametricUMAP.load(str(checked(dict(path=b['path'],sha256=b['sha256']))),device='cpu');model.model.eval()
    assert int(model.n_components)==16
    erp=ROOT/'data'/ds/'evaluation-v1/complete.json';er=read(erp);q=np.load(checked(er['queries']))
    cp=np.arange(*er['query_ranges']['calibration'])[:256];assert len(cp)==256
    a=dimension_projections_v2.forward(model,q['vectors'][cp[:32]])
    reverse=dimension_projections_v2.forward(model,q['vectors'][cp[:32]][::-1].copy())[::-1]
    assert np.array_equal(a,reverse),'CPU native16D calibration reverse parity failed'
    return sources.Source(ds),model,fp,b,erp,er,q,cp


def project(model,role,directory):
    n=len(role);out=np.empty((n,16),np.float32);order=np.argsort(role.rows,kind='stable');load=infer=0.;digest=hashlib.sha256()
    for begin in range(0,n,20000):
        pos=order[begin:begin+20000];t=time.monotonic();x=role[pos];load+=time.monotonic()-t
        digest.update(pos.astype(np.int64,copy=False).tobytes());digest.update(x.tobytes());t=time.monotonic()
        out[pos]=dimension_projections_v2.forward(model,x);infer+=time.monotonic()-t
        if begin%1000000==0:write(directory/'live.json',dict(status='projecting_in_ram',rows=begin+len(pos),total=n,load_seconds=load,inference_seconds=infer,updated_utc=now()))
    return out,dict(rows=n,source_seconds=load,inference_seconds=infer,source_chunk_sha256=digest.hexdigest(),
                    coordinate_sha256=hashlib.sha256(memoryview(out).cast('B')).hexdigest(),shape=list(out.shape),dtype=str(out.dtype),
                    physical_disk_bytes=0,coordinate_state_bytes=out.nbytes)


def pilot(ds):
    from threadpoolctl import threadpool_limits
    t=time.monotonic();out=ROOT/'data'/ds/'d16-density-pilot-v1';out.mkdir(exist_ok=True)
    with threadpool_limits(limits=8):
        source,model,fp,b,erp,er,q,pos=context(ds);role=source.role('reference_clean',1000000)
        qm=dimension_projections_v2.forward(model,q['vectors'][pos]);rm,projection=project(model,role,out)
        costp=ROOT/'reports'/f'cpu-density-cost-{ds}-v1.json';cost=read(costp)
        tr=density_scores.bind_truth(np.load(checked(cost['truth'])),q['ids'][pos],role.ids)
        start=time.monotonic();results,dispatch=density_scores.dual_scores(qm,rm,q['ids'][pos],role.ids,tr,tr);ranking=time.monotonic()-start
        start=time.monotonic();density_profile=density(rm,results['current']);density_seconds=time.monotonic()-start
    immutable(ROOT/'reports'/f'd16-density-cost-{ds}-v1.json',dict(status='complete',registration=bind(REG),dataset=ds,
        fit=bind(fp),model=b,evaluation=bind(erp),roles=bind(source.role_path),truth=cost['truth'],
        queries=256,references=1000000,calibration_only=True,quality_not_used_for_admission=True,
        projection=projection,dual_rank_score_seconds=ranking,full_collision_profile_seconds=density_seconds,
        calibration_reverse_parity_exact=True,dispatch=dispatch,calibration_density=density_profile,
        elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    source.close()


def admit(ds):
    p=ROOT/'reports'/f'd16-density-cost-{ds}-v1.json';pilot=read(p);reg=read(REG);assert pilot['status']=='complete'
    tiers=reg['tiers'][ds];full=max(tiers['serving']);caps=sorted(set([1000000,4000000,16000000,full]));caps=[n for n in caps if n<=full]
    deadline=datetime.fromisoformat(read(ROOT/'campaign.json')['new_work_cutoff_utc'])
    remaining=(deadline-datetime.now(timezone.utc)).total_seconds()-900;maximum=10800 if ds=='monet' else 7200
    mapping_path=ROOT/'data'/ds/'density-mapping-v1.json';mapping_report=read(mapping_path)
    mapping=np.load(checked(mapping_report['clean_to_serving']),mmap_mode='r');forecasts=[]
    for cap in caps:
        roster=[dict(policy=policy,references=n) for policy in ['clean','serving'] for n in tiers[policy] if n<=cap]
        rank=sum((pilot['dual_rank_score_seconds']*4+pilot['full_collision_profile_seconds'])*(v['references']/1e6)*math.log2(v['references'])/math.log2(1e6) for v in roster)
        largest_clean=max(v['references'] for v in roster if v['policy']=='clean')
        projection_rows=max(cap,int(np.max(mapping[:largest_clean]))+1)
        assert projection_rows<=full
        projection=(pilot['projection']['source_seconds']+pilot['projection']['inference_seconds'])*projection_rows/1e6
        seconds=math.ceil(1.5*projection+3*rank+600)
        forecasts.append(dict(serving_ceiling=cap,projection_serving_rows=projection_rows,profiles=roster,projection_seconds=projection,profile_seconds=rank,
                              wall_bound_seconds=seconds,fits_registered_stage_bound=seconds<=maximum,fits_remaining_clock=seconds<=remaining))
    eligible=[x for x in forecasts if x['fits_registered_stage_bound'] and x['fits_remaining_clock']]
    chosen=eligible[-1] if eligible else None
    ar=ROOT/'registrations'/f'U6-native16D-density-stage-{ds}-v1.json'
    immutable(ar,dict(status='admitted_for_resource_checked_queue' if chosen else 'resource_limited',parent=bind(REG),calibration=bind(p),mapping=bind(mapping_path),
        dataset=ds,created_utc=now(),forecasts=forecasts,chosen=chosen,ordinary_deadline_margin_seconds=900,
        selection='Time/resource estimates only; no calibration or development quality is used. Larger omitted tiers remain unexecuted.'))
    if chosen:
        deps=[dict(path=str(ROOT/'density-scores'/f"{ds}-n4000000-w1024-{v['policy']}-r{v['references']}.json"),status='complete') for v in chosen['profiles']]
        enqueue(spec('19o-d16-density-ram-'+ds,MODULE+'.dimension_density_ram',['run',ds],threads=8,memory=48 if ds=='monet' else 24,
            seconds=chosen['wall_bound_seconds'],disk=.12,outputs=[ROOT/'reports'/f'd16-density-suite-{ds}-v1.json'],
            card='U6',experiment='UC-U6-native16D-density-ram-v1',registration=ar,sources=inputs()),deps)
    immutable(ROOT/'reports'/f'd16-density-admission-{ds}-v1.json',dict(status='complete',registration=bind(ar),dataset=ds,
        admitted=bool(chosen),chosen=chosen,forecasts=forecasts,scope='Cost-limited admission, not a scientific decision about dimensionality.',completed_utc=now()))


def paired(result,base,families,prior_delta=None):
    for key in ['query_ids','query_pack_positions','truth_offsets','truth_ids','truth_weights','budget_labels','actual_budget']:
        assert np.array_equal(result[key],base[key]),('unpaired native16D density',key)
    delta=contrasts.features(result)-contrasts.features(base)
    names=['recall:'+str(v) for v in result['budget_labels']]+['zero:'+str(v) for v in result['budget_labels']]+['inverse:'+str(v) for v in profiles.TARGETS]+['mean_top15_source_excess']
    def estimate(values):
        ci=profiles.mean_intervals(values,families)
        return {k:dict(mean_change=ci['mean'][j],ci95_percentile=ci['ci95_percentile'][j]) for j,k in enumerate(names)}
    return dict(d16_minus_d2=estimate(delta),density_change_of_dimension_effect=estimate(delta-prior_delta) if prior_delta is not None else estimate(np.zeros_like(delta))),delta


def run(ds):
    from threadpoolctl import threadpool_limits
    t=time.monotonic();ar=ROOT/'registrations'/f'U6-native16D-density-stage-{ds}-v1.json';admission=read(ar);chosen=admission['chosen'];assert chosen
    out=ROOT/'data'/ds/'d16-density-ram-v1';out.mkdir(exist_ok=True);completed=[];base_deltas={};prior_fixed={}
    with threadpool_limits(limits=8):
        source,model,fp,b,erp,er,q,cp=context(ds)
        trp=ROOT/'data'/ds/'density-truth-v1/complete.json';trr=read(trp);pos=np.asarray(trr['query_pack_positions'],np.int64);assert len(pos)==1024
        qi=q['ids'][pos];qm=dimension_projections_v2.forward(model,q['vectors'][pos]);np.save(out/'queries.npy',qm)
        serving=source.role('reference_serving',chosen['projection_serving_rows']);allmap,projection=project(model,serving,out)
        mapping_report=read(checked(admission['mapping']));mapping=np.load(checked(mapping_report['clean_to_serving']),mmap_mode='r')
        for cell in chosen['profiles']:
            policy,refs=cell['policy'],cell['references'];start=time.monotonic();role=source.role('reference_'+policy,refs)
            if policy=='clean':
                ix=np.asarray(mapping[:refs]);assert np.all(ix<len(allmap)),'Clean prefix is not contained in admitted serving prefix'
                assert np.array_equal(serving.ids[ix],role.ids);rm=allmap[ix]
            else:rm=allmap[:refs]
            ri=role.ids;currec=trr['records'][f'{policy}-{refs}'];base=trr['records'][f'{policy}-1000000']
            current=density_scores.bind_truth(np.load(checked(currec['arrays'])),qi,ri,currec)
            fixed=density_scores.bind_truth(np.load(checked(base['arrays'])),qi,ri[:1000000],base)
            original_hash=fixed['reference_ids_set_sha256'];fixed['reference_ids_set_sha256']=current['reference_ids_set_sha256']
            rank_start=time.monotonic();results,dispatch=density_scores.dual_scores(qm,rm,qi,ri,current,fixed);rank_seconds=time.monotonic()-rank_start
            top=results['current']['map_top15_reference_positions'];assert np.all(top>=0);unique,inv=np.unique(top,return_inverse=True)
            x=role[unique].astype(np.float64);lookup=inv.reshape(top.shape);distance=np.empty(top.shape,np.float64)
            for i in range(len(qi)):
                xx=x[lookup[i]];query=q['vectors'][pos[i]].astype(np.float64)
                distance[i]=1-np.clip(np.sum(xx*query,axis=1)/(np.linalg.norm(xx,axis=1)*np.linalg.norm(query)),-1,1)
            d2p=ROOT/'density-scores'/f'{ds}-n4000000-w1024-{policy}-r{refs}.json';d2=read(d2p);assert d2['status']=='complete'
            summaries={};arrays={};comparisons={}
            for label,tr in [('current',current),('fixed_1m_targets',fixed)]:
                result=results[label];result['top15_source_distance_excess']=np.maximum(distance-tr['cutoff'][:,None],0)
                result['query_ids']=qi;result['query_pack_positions']=pos;summaries[label]=density_scores.summarize(result,q['families'][pos])
                base_array=dict(np.load(checked(d2['per_query'][label])))
                comparisons[label],delta=paired(result,base_array,q['families'][pos],base_deltas.get((policy,label)))
                if refs==1000000:base_deltas[(policy,label)]=delta
                if label=='fixed_1m_targets':
                    if policy in prior_fixed:
                        old=prior_fixed[policy]
                        assert np.all(result['recall'][:,:3]<=old['recall'][:,:3]+1e-12)
                        assert np.all(result['inverse_budget']>=old['inverse_budget'])
                    prior_fixed[policy]={k:result[k].copy() for k in ['recall','inverse_budget']}
                path=ROOT/'reports'/f'd16-density-{ds}-{policy}-r{refs}-{label}-v1.npz'
                np.savez_compressed(path,**{k:v for k,v in result.items() if isinstance(v,np.ndarray)});arrays[label]=bind(path)
            density_start=time.monotonic();den=density(rm,results['current']);density_seconds=time.monotonic()-density_start
            path=ROOT/'reports'/f'd16-density-{ds}-{policy}-r{refs}-v1.json'
            immutable(path,dict(status='complete',registration=bind(REG),admission=bind(ar),dataset=ds,training_n=4000000,width=1024,
                dimension=16,update=650874,reference_policy=policy,reference_rows=refs,model=b,fit=bind(fp),roles=bind(source.role_path),
                truth=bind(trp),evaluation=bind(erp),queries=bind(out/'queries.npy'),projection_in_ram=projection,
                per_query=arrays,readouts=summaries,density=den,paired_d2=bind(d2p),paired_changes=comparisons,
                map_rank_seconds=rank_seconds,coordinate_collision_profile_seconds=density_seconds,dispatch=dispatch,
                fixed_targets=dict(source_reference_rows=1000000,source_reference_set_sha256=original_hash,competitor_reference_set_sha256=current['reference_ids_set_sha256']),
                source_distance_arithmetic='FP64 rowwise cosine on canonical FP32 source vectors minus CPU FP64 truth cutoff, clipped at zero.',
                validity='Qualified exact native16D dual-target ranks; identity/finite/reverse/coverage gates passed. Fixed-target monotonic checks apply to all completed nested tiers.',
                mechanism='Native dimension with matched small body/support/work; current and fixed targets remain distinct.',
                utility='Full scoped quality/tail/coverage/density/cost profile; offline RAM implementation, not measured serving latency.',promotion='Not assessed.',
                uncertainty='2000 paired query-family intervals conditional on fixed fits/reference roles; no fit/draw or simultaneous coverage.',
                elapsed_seconds=time.monotonic()-start,completed_utc=now()))
            completed.append(bind(path));write(out/'live.json',dict(status='scoring',completed=completed,updated_utc=now()))
            del rm,results,role;gc.collect()
    immutable(ROOT/'reports'/f'd16-density-suite-{ds}-v1.json',dict(status='complete',registration=bind(REG),admission=bind(ar),dataset=ds,
        selected_ceiling=chosen['serving_ceiling'],completed_profiles=completed,projection_in_ram=projection,
        original_tiers=read(REG)['tiers'][ds],scope='Complete within the time-only admitted ceiling; larger omitted tiers remain unresolved.',
        all_reference_coordinates_released_at_process_exit=True,source_verified_rows=source.verified_rows,
        elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
