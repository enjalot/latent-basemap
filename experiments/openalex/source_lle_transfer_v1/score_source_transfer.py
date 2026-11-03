"""Map both dimensions with shared source weights and audit the54-contrast family."""
from threadpoolctl import threadpool_limits
from source_common import *
from source_lle import reconstruction_weights,kkt_weights,normalize_source,displacement_from_weights
from qualify_source_transfer import scalar_displacement
from campaign_native_local_cap import score,BUDGETS
from campaign_density_score import truth_arrays
from local_cap_geometry import paired_bootstrap
from audit_native_init_result import verify_metrics,explicit_bootstrap

def macro(left,right):
    return min(float(np.min(np.asarray(left[p][kind][field])-right[p][kind][field]))
        for p in BUDGETS for kind in ['cohort_macro','continuity_cohort_macro'] for field in ['field','decade','type'])

def run():
    started=time.monotonic();plan=qualify();w=window();check=lambda:guard(w['deadline_timestamp'])
    assert read(STUDY/'math-qualification.json')['status']=='passed'
    if any((STUDY/n).exists() for n in ['maps','summary.json','result-audit.json']):raise FileExistsError('Preserve source-transfer attempt')
    metadata=read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata],np.arange(250000,255000))
    np.testing.assert_array_equal([r['row'] for r in metadata],np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    truths={'original250k':truth_arrays(ROOT/'validation/source-truth'),
        'density2m':truth_arrays(C/'density-2m-v1/source-truth',nested=True)}
    bases={};motions={};outputs={};diagnostics={};values={};records={}
    for d in [2,3]:
        prior,snapshot,controls=paths(d);bases[d]=np.load(controls[0][1]);motions[d]=movements(d)
        assert bases[d].shape==(2005000,d)
        folder=STUDY/f'maps/{d}d';folder.mkdir(parents=True,exist_ok=False)
        outputs[d]=np.lib.format.open_memmap(folder/'coordinates.f32.npy',mode='w+',dtype=np.float32,shape=bases[d].shape)
        diagnostics[d]={'correction_clipped':0,'total_clipped':0,'max_total_displacement':0.,'max_correction_bound_excess':-float('inf')}
    pool=np.load(POOL,mmap_mode='r');anchors=np.load(GRAPH/'anchor-vectors.f32.npy',mmap_mode='r')
    nearest=np.load(SEARCH/'nearest.u32.npy',mmap_mode='r');similarity=np.load(SEARCH/'cosine.f32.npy',mmap_mode='r')
    ids=np.r_[np.load(C/'density-2m-v1/reference_store_rows.u32.npy'),np.load(C/'density-2m-v1/query_store_rows.u32.npy')]
    weights=np.lib.format.open_memmap(STUDY/'reconstruction-weights.f64.npy',mode='w+',dtype=np.float64,shape=(len(ids),30))
    negative=zero=0;max_l1=0.;map_started=time.monotonic()
    map_deadline=min(w['start_timestamp']+plan['mapping_window_seconds'],w['deadline_timestamp'])
    for begin in range(0,len(ids),plan['chunk_rows']):
        guard(map_deadline);end=min(begin+plan['chunk_rows'],len(ids));nn=nearest[begin:end];sim=similarity[begin:end]
        source_query=normalize_source(pool[ids[begin:end]])
        weight,stats=reconstruction_weights(source_query,anchors[nn],plan['source_delta']);weights[begin:end]=weight
        negative+=stats['negative_weights'];zero+=stats['zero_trace_rows'];max_l1=max(max_l1,stats['max_l1'])
        for d in [2,3]:
            base=bases[d][begin:end]
            proposed,st=displacement_from_weights(base,motions[d],nn,sim,weight)
            assert np.all(st['correction_after']<=st['correction_limit']+1e-12)
            final,clipped=totalcap(base,proposed)
            outputs[d][begin:end]=final
            diag=diagnostics[d];diag['correction_clipped']+=int(st['correction_clipped'].sum());diag['total_clipped']+=int(clipped.sum())
            diag['max_total_displacement']=max(diag['max_total_displacement'],float(np.linalg.norm(final.astype(np.float64)-base,axis=1).max()))
            diag['max_correction_bound_excess']=max(diag['max_correction_bound_excess'],float((st['correction_after']-st['correction_limit']).max()))
        if begin%(plan['chunk_rows']*128)==0:
            write_json(STUDY/'mapping-progress.json',{'status':'mapping','rows':end,'total':len(ids),
                'elapsed_seconds':time.monotonic()-map_started,'updated_utc':now()})
    weights.flush()
    mapping_seconds=time.monotonic()-map_started
    write_json(STUDY/'weights-complete.json',{'status':'complete','contract_sha256':sha256(STUDY/'contract.json'),
        'weights_sha256':sha256(STUDY/'reconstruction-weights.f64.npy'),'negative_weights':negative,'zero_trace_rows':zero,
        'max_weight_l1':max_l1,'mapping_seconds_both_dimensions':mapping_seconds,'final_test_queries_used':False})
    for d in [2,3]:
        outputs[d].flush();folder=STUDY/f'maps/{d}d'
        write_json(folder/'complete.json',{'status':'complete','dimension':d,'normal_steps':plan['normal_steps'][str(d)],
            'contract_sha256':sha256(STUDY/'contract.json'),'coordinate_sha256':sha256(folder/'coordinates.f32.npy'),
            'weights_receipt_sha256':sha256(STUDY/'weights-complete.json'),'diagnostics':diagnostics[d],
            'geometry_screen_passed':bool(diagnostics[d]['max_total_displacement']<=5),
            'staged_bounds':'Correction limited relative to translation before final totalcap5; no post-cap linear-only bound claim.',
            'final_test_queries_used':False})
    # Verify all source weights and the complete coordinate composition separately.
    checked(STUDY/'reconstruction-weights.f64.npy',read(STUDY/'weights-complete.json')['weights_sha256'])
    weights=np.load(STUDY/'reconstruction-weights.f64.npy',mmap_mode='r')
    audit_geometry={};scalar_witness={}
    witness=np.unique(np.r_[np.arange(0,2005000,131071),[249999,250000,791874,1999999,2000000,2000271,2004999]])
    q=normalize_source(pool[ids[witness]]);x=anchors[nearest[witness]];oracle=kkt_weights(q,x)
    np.testing.assert_allclose(weights[witness],oracle,atol=1e-10,rtol=1e-9)
    max_sum_error=0.;independent_negatives=0
    for begin in range(0,len(ids),8192):
        check();end=min(begin+8192,len(ids));weight=np.asarray(weights[begin:end])
        assert np.isfinite(weight).all()
        sum_error=float(abs(weight.sum(axis=1)-1).max());assert sum_error<1e-12
        max_sum_error=max(max_sum_error,sum_error);independent_negatives+=int((weight<0).sum())
    assert independent_negatives==negative
    for d in [2,3]:
        folder=STUDY/f'maps/{d}d';checked(folder/'coordinates.f32.npy',read(folder/'complete.json')['coordinate_sha256'])
        point=np.load(folder/'coordinates.f32.npy');outputs[d]=point
        expected=scalar_displacement(bases[d][witness],motions[d][nearest[witness]],similarity[witness],oracle)
        np.testing.assert_allclose(point[witness],expected,atol=2e-6,rtol=1e-7)
        scalar_witness[str(d)]={'max_absolute_error':float(abs(point[witness]-expected).max()),'indices':witness.tolist()}
        maximum_error=0.;max_move=0.;zero_motion=np.zeros_like(motions[d])
        for begin in range(0,len(ids),8192):
            check();end=min(begin+8192,len(ids));nn=nearest[begin:end];base=bases[d][begin:end]
            sim=similarity[begin:end].astype(np.float64);soft=np.exp((sim-sim.max(axis=1,keepdims=True))/.05);soft/=soft.sum(axis=1,keepdims=True)
            changes=motions[d][nn];center=np.sum(soft[:,:,None]*changes,axis=1)
            predicted=np.einsum('nk,nkd->nd',weights[begin:end],changes)
            correction=predicted-center
            sigma=np.sqrt(np.sum(soft*np.sum((changes-center[:,None])**2,axis=2),axis=1))
            length=np.linalg.norm(correction,axis=1);active=length>2*sigma
            correction[active]*=(2*sigma[active]/length[active])[:,None]
            proposed=(base.astype(np.float64)+center+correction).astype(np.float32)
            replay,_=totalcap(base,proposed)
            np.testing.assert_allclose(point[begin:end],replay,atol=2e-6,rtol=1e-7)
            maximum_error=max(maximum_error,float(abs(point[begin:end]-replay).max()))
            length=np.linalg.norm(point[begin:end].astype(np.float64)-base,axis=1)
            assert length.max()<=5;max_move=max(max_move,float(length.max()))
            zero_result,_=displacement_from_weights(base,zero_motion,nn,similarity[begin:end],weights[begin:end])
            zero_result,_=totalcap(base,zero_result)
            np.testing.assert_array_equal(zero_result.view(np.uint32),base.view(np.uint32))
        audit_geometry[str(d)]={'all_rows_final_bound_passed':True,'all_rows_zero_identity_passed':True,
            'independent_displacement_replay_max_error':maximum_error,'max_final_displacement':max_move}
        del zero_motion
    # Same development panels and cached controls, independently checked again.
    for d in [2,3]:
        values[d]={};records[d]={}
        for control,(folder,path) in zip(CONTROLS,paths(d)[2]):
            values[d][control],records[d][control],_=verify_metrics(folder,np.load(path),metadata,truths,check)
        folder=STUDY/f'scores/{d}d';folder.mkdir(parents=True,exist_ok=False)
        values[d]['source'],records[d]['source']=score(outputs[d],folder,
            {'coordinate_sha256':sha256(STUDY/f'maps/{d}d/coordinates.f32.npy'),'map_receipt_sha256':sha256(STUDY/f'maps/{d}d/complete.json')},metadata,truths,check)
        write_json(folder/'complete.json',{'status':'complete','coordinate_sha256':sha256(STUDY/f'maps/{d}d/coordinates.f32.npy'),
            'score_sha256':{p:sha256(folder/p/'score.json') for p in BUDGETS},'final_test_queries_used':False})
    delta=np.concatenate([values[d]['source']-values[d][c] for d in [2,3] for c in CONTROLS],axis=1)
    assert delta.shape==(5000,54)
    boot=paired_bootstrap(delta,plan['bootstrap_resamples'],plan['bootstrap_seed'],check)
    ci=np.quantile(boot,[.025/54,1-.025/54],axis=0).T
    comparisons=[]
    for di,d in enumerate([2,3]):
        result={'dimension':d,'controls':{}}
        for k,control in enumerate(CONTROLS):
            offset=27*di+9*k;mean=delta[:,offset:offset+9].mean(axis=0);intervals=ci[offset:offset+9]
            worst=macro(records[d]['source'],records[d][control])
            keep=min(mean[[1,2,3,5,6,7,8]])>=-.005 and worst>=-.01
            gain=min(mean[[0,4]])>=(.01 if k==0 else .005) and min(intervals[[0,4],0])>0
            result['controls'][control]={'difference':mean.tolist(),'family95_intervals':intervals.tolist(),
                'minimum_cohort_macro_difference':worst,'retention_passed':bool(keep),'screen_passed':bool(keep and gain)}
        result['passes_all_controls_and_geometry']=bool(diagnostics[d]['max_total_displacement']<=5 and all(r['screen_passed'] for r in result['controls'].values()))
        comparisons.append(result)
    np.save(STUDY/'paired-query-differences.f64.npy',delta);np.save(STUDY/'bootstrap-differences.f64.npy',boot)
    write_json(STUDY/'summary.json',{'status':'complete','completed_utc':now(),'contract_sha256':sha256(STUDY/'contract.json'),
        'metrics':METRICS,'family_size':54,'bootstrap_resamples':plan['bootstrap_resamples'],'bootstrap_seed':plan['bootstrap_seed'],
        'means':{str(d):{n:v.mean(axis=0).tolist() for n,v in values[d].items()} for d in [2,3]},
        'comparisons':comparisons,'geometry':{str(d):read(STUDY/f'maps/{d}d/complete.json') for d in [2,3]},
        'mapping':read(STUDY/'weights-complete.json'),'paired_query_sha256':sha256(STUDY/'paired-query-differences.f64.npy'),
        'bootstrap_sha256':sha256(STUDY/'bootstrap-differences.f64.npy'),'seconds_before_audit':time.monotonic()-started,
        'no_automatic_further_extension':True,'final_test_queries_used':False})
    audited={};audited_records={};metric_witness={}
    for d in [2,3]:
        audited[d],audited_records[d],metric_witness[str(d)]=verify_metrics(STUDY/f'scores/{d}d',outputs[d],metadata,truths,check)
        np.testing.assert_array_equal(audited[d],values[d]['source'])
    pieces=[];matrix=np.column_stack([-np.eye(3,dtype=np.int64),np.ones(3,dtype=np.int64)])
    for d in [2,3]:
        stack=np.stack([values[d][c] for c in CONTROLS]+[audited[d]])
        pieces.append(np.einsum('ck,kqm->qcm',matrix,stack).reshape(5000,27))
    independent=np.concatenate(pieces,axis=1);np.testing.assert_array_equal(independent,delta)
    replay=explicit_bootstrap(independent,plan['bootstrap_resamples'],plan['bootstrap_seed'],check)
    np.testing.assert_allclose(replay,boot,atol=5e-14,rtol=0)
    replay_ci=np.quantile(replay,[.025/54,1-.025/54],axis=0).T
    np.testing.assert_allclose(replay_ci,ci,atol=5e-14,rtol=0)
    for di,d in enumerate([2,3]):
        flags=[]
        for k,control in enumerate(CONTROLS):
            offset=di*27+k*9;mean=independent[:,offset:offset+9].mean(axis=0);intervals=replay_ci[offset:offset+9]
            worst=min(float(np.min(np.asarray(audited_records[d][p][kind][field])-records[d][control][p][kind][field]))
                for p in BUDGETS for kind in ['cohort_macro','continuity_cohort_macro'] for field in ['field','decade','type'])
            keep=all(mean[m]>=-.005 for m in [1,2,3,5,6,7,8]) and worst>=-.01
            gain=all(mean[m]>=(.01 if k==0 else .005) and intervals[m,0]>0 for m in [0,4])
            row=comparisons[di]['controls'][control]
            np.testing.assert_allclose(worst,row['minimum_cohort_macro_difference'],atol=1e-14,rtol=0)
            assert row['retention_passed']==bool(keep) and row['screen_passed']==bool(keep and gain)
            flags.append(bool(keep and gain))
        assert comparisons[di]['passes_all_controls_and_geometry']==bool(audit_geometry[str(d)]['max_final_displacement']<=5 and all(flags))
    write_json(STUDY/'result-audit.json',{'status':'passed','completed_utc':now(),'summary_sha256':sha256(STUDY/'summary.json'),
        'source_KKT_max_absolute_error':float(abs(weights[witness]-oracle).max()),'all_weights_sum_to_one_max_error':max_sum_error,
        'negative_weights_count_replayed':True,'all_rows_geometry':audit_geometry,'scalar_displacement_witnesses':scalar_witness,
        'metric_witnesses':metric_witness,'all54_contrasts_and6_control_screens_replayed':True,
        'bootstrap_max_absolute_difference':float(abs(replay-boot).max()),'seconds_total':time.monotonic()-started,
        'max_rss_gib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024/2**30,
        'worker_sha256':sha256(Path(__file__)),'final_test_queries_used':False})

if __name__=='__main__':
    with threadpool_limits(limits=4):run()
