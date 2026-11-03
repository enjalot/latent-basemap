"""Fixed-source targets inside a larger unchanged atlas population."""
from .hierarchy_evaluate import *
STAGE_SECONDS=1200
REG=ROOT/'registrations/hierarchy-fixed-target-v1.json'

def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r

def prepare(ds):
    registry();out=atlas.directory(ds);p=read(out/'projection.json');a=np.load(checked(p['arrays']))
    original=observed_training.load_truth(out/'truth-clean-65536');ri=a['reference_ids'][:262144]
    assert len(ri)==262144 and np.isin(original['ids'],ri[:65536]).all()
    assert not np.isin(a['query_ids'],ri).any()
    value=dict(original,reference_ids_sha256=truth.array_sha256(ri),reference_ids_set_sha256=truth.array_sha256(np.sort(ri)),
        backend='fixed-target-rebinding-of-qualified-CUDA-truth',
        source_reference_rows=65536,scored_candidate_reference_rows=262144,
        source_reference_ids_sha256=original['reference_ids_sha256'],
        source_truth_manifest=bind(out/'truth-clean-65536/truth.json'),
        target_scope='All original65536-source15 ties/mass and cutoffs unchanged; lookup/eligibility now covers262144candidates. This is not current full-population nearest-neighbor truth.')
    truth.save_truth(value,out/'truth-fixed65536-at-262144')
    again=observed_training.load_truth(out/'truth-fixed65536-at-262144')
    for key in ['offsets','ids','weights','cutoff','eligible_counts']:assert np.array_equal(original[key],again[key])
    immutable(out/'fixed-source-truth.json',dict(status='complete',registration=bind(REG),source=p['truths']['65536']['manifest'],
        candidate_projection=bind(out/'projection.json'),fixed=bind(out/'truth-fixed65536-at-262144/truth.json'),
        unchanged_source_targets_cutoffs_and_mass=True,completed_utc=now()))

def score(ds,population,model):
    assert population=='262144' and model in MODELS;start=time.monotonic();reg=registry();out=atlas.directory(ds)
    pr=read(out/'projection.json');a=np.load(checked(pr['arrays']))
    prepared=read(out/'prepare.json');router=np.load(checked(prepared['router']))
    fitted=population=='fitted';restricted=model in ['root_window','root_local_anchors','local_window']
    if fitted:
        assert model in ['root_all','root_window','local_window']
        tier=atlas.N;local=model=='local_window';f=read(out/('local-fit.json' if local else 'global-fit.json'))
        rm=np.load(checked(f['coordinates']));qm=rm[:512];ri=router['training_ids'];qi=ri[:512]
        ro=router['training_owner'];qo=ro[:512];families=router['training_families'][:512]
        tr=observed_training.load_truth(out/'truth-fitted');positions=np.arange(512)
        pilot_pos=np.arange(64);boundary=None
    else:
        tier=int(population);assert tier in atlas.TIERS
        key={'root_all':'global','root_window':'global','root_local_anchors':'root_local_anchors','local_window':'local'}.get(model)
        if model=='neural_context':
            p=read(checked(reg['datasets'][ds]['neural_projection']))['models']['w1024-u650874']['coordinates']
            qm=np.load(checked(p['queries']))[a['query_positions']]
            rm=np.load(checked(p['reference_clean']),mmap_mode='r')[:tier]
        else:
            qm=a['queries_'+key];rm=a['reference_'+key][:tier]
        qi=a['query_ids'];ri=a['reference_ids'][:tier]
        qo=a['query_owner'];ro=a['reference_owner'][:tier];families=a['query_families'][:4096]
        tr=observed_training.load_truth(out/f'truth-fixed65536-at-{tier}')
        positions=np.arange(4096);pilot_pos=np.arange(4096,4352)
        boundary=a['query_boundary_margin'][:4096] < .1
    pilot_truth=subtruth(tr,pilot_pos,qi[pilot_pos]);tick=time.monotonic()
    measured_score(qm[pilot_pos],rm,qi[pilot_pos],ri,pilot_truth,qo[pilot_pos],ro,restricted)
    pilot_seconds=time.monotonic()-tick
    forecast=4*pilot_seconds*len(positions)/len(pilot_pos)+60
    tag=f'{population}-fixed65536-{model}'
    immutable(out/(tag+'-score-admission-cost-v5.json'),dict(status='admitted' if forecast<STAGE_SECONDS-(time.monotonic()-start) else 'resource_limited',
        registration=bind(REG),timing_role='fitted64' if fitted else 'calibration256',pilot_seconds=pilot_seconds,
        forecast_remaining_seconds=forecast,created_utc=now()))
    assert forecast<STAGE_SECONDS-(time.monotonic()-start),'Full profile forecast exceeds stage bound'
    use=subtruth(tr,positions,qi[positions]);tick=time.monotonic()
    result=measured_score(qm[positions],rm,qi[positions],ri,use,qo[positions],ro,restricted)
    rank_seconds=time.monotonic()-tick
    s=sources.Source(ds);role=s.role('train_A_1000000',tier) if fitted else s.role('reference_clean',tier)
    assert np.array_equal(role.ids,ri)
    top=result['map_top15_reference_positions'];assert (top>=0).all()
    unique,inv=np.unique(top,return_inverse=True);x=role[unique];lookup=inv.reshape(top.shape)
    if fitted:qx=role[positions]
    else:
        q,pp,ev=atlas.query_pack(ds,reg);qx=q['vectors'][pp[:4096]]
    excess=np.empty(top.shape,np.float64)
    for i in range(len(positions)):
        d=truth.source_distances(qx[i],x[lookup[i]],'cosine')
        excess[i]=np.maximum(np.asarray(d,np.float64)-float(use['cutoff'][i]),0)
    result.update(top15_source_distance_excess=excess,inverse_budget=profiles.inverse_budgets(result),
                  query_ids=qi[positions],query_families=families,query_owner=qo[positions])
    if boundary is not None:result['boundary']=boundary
    p=out/(tag+'.npz');np.savez_compressed(p,**{k:v for k,v in result.items() if isinstance(v,np.ndarray)})
    groups=dict(all=np.arange(len(positions)))
    if boundary is not None:groups.update(boundary=np.flatnonzero(boundary),interior=np.flatnonzero(~boundary))
    summaries={}
    for label,idx in groups.items():
        if len(idx)<30:continue
        part=profiles.subset(result,idx);v=metrics._summary(part);iv=part['inverse_budget']
        v['recall_uncertainty']=profiles.mean_intervals(part['recall'],families[idx])
        v['coverage_uncertainty']=profiles.mean_intervals(part['coverage'][:,None],families[idx])
        v['zero_recovery_fraction']=(part['recall']==0).mean(0).tolist()
        v['inverse_budget']=dict(targets=profiles.TARGETS.tolist(),unreachable_fraction=(iv<0).mean(0).tolist(),
            reached_only_quantiles=[np.quantile(iv[iv[:,j]>=0,j],[.1,.5,.9,.95,.99]).tolist() if (iv[:,j]>=0).any() else None for j in range(iv.shape[1])])
        v['source_window_cohorts']=metrics.score_cohorts(part,qo[positions][idx],min_queries=30)
        summaries[label]=v
    density=[]
    for label in (range(16) if restricted else [-1]):
        ix=np.flatnonzero(ro==label) if label>=0 else np.arange(len(rm))
        z=np.asarray(rm[ix],np.float64);_,count=np.unique(z,axis=0,return_counts=True)
        radius=float(np.sqrt(np.square(z-z.mean(0)).sum(1).mean()))
        density.append(dict(chart=int(label),rows=len(ix),rms_radius=radius,unique_coordinates=len(count),
                            collision_rows=int(count[count>1].sum()),largest_collision=int(count.max())))
    immutable(out/(tag+'.json'),dict(status='complete',experiment_id=reg['experiment_id'],registration=bind(REG),
        dataset=ds,population=population+'-fixed65536',model=model,queries=len(positions),references=tier,
        projection=bind(out/'projection.json'),per_query=bind(p),groups=summaries,density=density,
        source_population='reserved training support; fitted queries/self excluded' if fitted else 'Fixed65536-source targets ranked among262144clean references; not the current262144-source neighborhood.',
        truth_manifest=bind(out/f'truth-fixed65536-at-{tier}'/'truth.json'),
        geometry_scope='Local coordinates are compared only within their named charts; there is no global-distance/RNX claim for concatenated chart frames. Root overview is a separate full map. Full six-budget, tail, coverage, source-excess and density profiles retained.',
        extra_information='Neural context uses inherited4M-trained network; descriptive contextual baseline, not matched training information.' if model=='neural_context' else 'Same65536 training support for root and local maps.',
        validity='Frozen identities/source truth, complete source ties, self exclusion and exact FP64 map-rank scoring passed.',
        mechanism='Fixed original source targets separate added map competition from changing source neighborhoods.',
        utility='Fixed-fit population-specific quality/cost profile; not a universal scale limit.',promotion='Not assessed',
        rank_seconds=rank_seconds,source_pca_verified_rows=s.verified_rows,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    s.close()

def compare(ds):
    registry();out=atlas.directory(ds);results=[]
    for model in MODELS:
        paths=[out/f'{pop}-{model}.json' for pop in ['65536','262144-fixed65536','262144']]
        values=[read(p) for p in paths];arrays=[dict(np.load(checked(v['per_query']))) for v in values]
        small,fixed,current=arrays
        for key in ['query_ids','query_families','truth_offsets','truth_ids','truth_weights']:
            assert np.array_equal(small[key],fixed[key]),key
        assert np.array_equal(small['coverage'],fixed['coverage'])
        good=small['rank_strictly_closer']>=0
        assert np.all(fixed['rank_strictly_closer'][good]>=small['rank_strictly_closer'][good])
        assert np.all(fixed['rank_tie_count'][good]>=small['rank_tie_count'][good])
        assert np.all(fixed['recall'][:,:3]<=small['recall'][:,:3]+1e-12)
        for before,after,label in [(0,1,'competition-fixed-targets'),(1,2,'target-change-at262144')]:
            b,a=arrays[before],arrays[after];assert np.array_equal(b['query_ids'],a['query_ids'])
            def features(v):return np.c_[v['recall'],(v['recall']==0).astype(float),v['coverage'],v['top15_source_distance_excess'].mean(1)]
            paired=profiles.mean_intervals(features(a)-features(b),a['query_families'])
            results.append(dict(name=model+'-'+label,before=bind(paths[before]),after=bind(paths[after]),paired=paired,
                feature_order=['recall:'+str(v) for v in a['budget_labels']]+['zero:'+str(v) for v in a['budget_labels']]+['coverage','mean_source_excess'],
                interpretation='Fixed B15/B250/B2000 isolate added competitors with old targets and coordinates fixed. Fractional budgets also grow with population.' if before==0 else 'Same262144candidate maps; only the source-neighbor target definition changes.'))
    immutable(out/'262144-fixed65536-contrasts.json',dict(status='complete',registration=bind(REG),dataset=ds,
        population='262144-fixed65536',comparisons=results,fixed_candidate_recall_monotonicity=True,
        unchanged_fixed_target_coverage=True,uncertainty='Conditional2000family bootstrap, pointwise95%; fixed fits and exposed roles.',completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
