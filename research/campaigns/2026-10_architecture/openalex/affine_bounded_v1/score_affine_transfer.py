"""Evaluate one prespecified linear bound and independently replay its result."""
from threadpoolctl import threadpool_limits
from affine_transfer_common import *
from affine_displacement import affine_displacement, scalar_lstsq
from campaign_native_local_cap import score, BUDGETS
from local_cap_geometry import paired_bootstrap
from audit_native_init_result import verify_metrics, explicit_bootstrap
from campaign_density_score import truth_arrays


def macro_difference(left, right):
    return min(float(np.min(np.asarray(left[p][kind][field])-right[p][kind][field]))
        for p in BUDGETS for kind in ['cohort_macro','continuity_cohort_macro']
        for field in ['field','decade','type'])


def run():
    started=time.monotonic();plan=qualify();w=window()
    check=lambda:guard(w['deadline_timestamp'],8)
    assert read(STUDY/'math-qualification.json')['status']=='passed'
    if any((STUDY/n).exists() for n in ['maps','summary.json','result-audit.json']):
        raise FileExistsError('Preserve bounded-affine attempt')
    metadata=read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata],np.arange(250000,255000))
    np.testing.assert_array_equal([r['row'] for r in metadata],np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    truths={'original250k':truth_arrays(ROOT/'validation/source-truth'),
            'density2m':truth_arrays(C/'density-2m-v1/source-truth',nested=True)}
    base=np.load(DIRECT);native,movements=geometry()
    nearest=np.load(SEARCH/'nearest.u32.npy',mmap_mode='r')
    similarity=np.load(SEARCH/'cosine.f32.npy',mmap_mode='r')
    controls=['direct','translation','uncapped'];case='ridge010-cap2'
    values,records,witnesses={},{},{}
    for control,folder,coords in [('direct',C/'native-local-cap-v1/control-2d',base),
        ('translation',PRIOR/'scores/i00050-uncapped',np.load(TRANSLATION)),
        ('uncapped',AFFINE/'scores/ridge010',np.load(UNCAPPED))]:
        values[control],records[control],witnesses[control]=verify_metrics(folder,coords,metadata,truths,check)
    folder=STUDY/'maps'/case;folder.mkdir(parents=True,exist_ok=False)
    points=np.lib.format.open_memmap(folder/'coordinates.f32.npy',mode='w+',dtype=np.float32,shape=base.shape)
    norms=np.empty((len(base),4),dtype=np.float64);clipped=zero_geometry=0;map_started=time.monotonic()
    for begin in range(0,len(base),8192):
        check();end=min(begin+8192,len(base))
        points[begin:end],stats=affine_displacement(base[begin:end],native,movements,
            nearest[begin:end],similarity[begin:end],.1)
        assert np.all(stats['linear_norm']<=stats['cap_limit']+1e-12)
        clipped+=int(stats['cap_active'].sum());zero_geometry+=stats['zero_geometry_rows']
        for column,field in enumerate(['linear_norm_before','linear_norm','translation_norm','cap_limit']):
            norms[begin:end,column]=stats[field]
    points.flush()
    movement=np.linalg.norm(points.astype(np.float64)-base,axis=1)
    geometry_pass=bool(movement.max()<=5)
    write_json(folder/'complete.json',{'status':'complete','ridge':.1,'linear_cap_factor':2,
        'contract_sha256':sha256(STUDY/'contract.json'),'coordinate_sha256':sha256(folder/'coordinates.f32.npy'),
        'snapshot_receipt_sha256':sha256(SNAPSHOT/'complete.json'),'clipped_rows':clipped,
        'clipped_fraction':clipped/len(base),'zero_geometry_rows':zero_geometry,
        'norm_fields':['linear_before','linear_after','translation','linear_cap_limit'],
        'norm_quantiles_50_90_99_999_max':np.quantile(norms,[.5,.9,.99,.999,1],axis=0).tolist(),
        'actual_displacement_quantiles_50_90_99_999_max':np.quantile(movement,[.5,.9,.99,.999,1]).tolist(),
        'actual_displacement_above5':int(np.sum(movement>5)),'geometry_screen_passed':geometry_pass,
        'mapping_seconds':time.monotonic()-map_started,'final_test_queries_used':False})
    del norms
    output=STUDY/'scores'/case;output.mkdir(parents=True,exist_ok=False)
    values[case],records[case]=score(points,output,
        {'map_receipt_sha256':sha256(folder/'complete.json'),'coordinate_sha256':sha256(folder/'coordinates.f32.npy')},
        metadata,truths,check)
    write_json(output/'complete.json',{'status':'complete','coordinate_sha256':sha256(folder/'coordinates.f32.npy'),
        'score_sha256':{p:sha256(output/p/'score.json') for p in BUDGETS},'final_test_queries_used':False})
    delta=np.concatenate([values[case]-values[c] for c in controls],axis=1)
    assert delta.shape==(5000,27)
    bootstrap=paired_bootstrap(delta,plan['bootstrap_resamples'],plan['bootstrap_seed'],check)
    ci=np.quantile(bootstrap,[.025/27,1-.025/27],axis=0).T
    comparison={'name':case,'controls':{}}
    for k,control in enumerate(controls):
        offset=9*k;mean=delta[:,offset:offset+9].mean(axis=0)
        worst=macro_difference(records[case],records[control])
        if control=='uncapped':
            keep=min(mean)>=-.001 and min(ci[offset:offset+9,0])>=-.002 and worst>=-.002
            gain=True
        else:
            keep=min(mean[[1,2,3,5,6,7,8]])>=-.005 and worst>=-.01
            gain=min(mean[[0,4]])>=(.01 if control=='direct' else .005) and min(ci[offset+np.array([0,4]),0])>0
        comparison['controls'][control]={'difference':mean.tolist(),'family95_intervals':ci[offset:offset+9].tolist(),
            'minimum_cohort_macro_difference':worst,'retention_passed':bool(keep),'screen_passed':bool(keep and gain)}
    comparison['passes_all_controls_and_geometry']=geometry_pass and all(x['screen_passed'] for x in comparison['controls'].values())
    np.save(STUDY/'paired-query-differences.f64.npy',delta)
    np.save(STUDY/'bootstrap-differences.f64.npy',bootstrap)
    write_json(STUDY/'summary.json',{'status':'complete','completed_utc':now(),'contract_sha256':sha256(STUDY/'contract.json'),
        'metrics':METRICS,'family_size':27,'bootstrap_resamples':plan['bootstrap_resamples'],
        'bootstrap_seed':plan['bootstrap_seed'],'means':{n:v.mean(axis=0).tolist() for n,v in values.items()},
        'candidate':comparison,'geometry':read(folder/'complete.json'),
        'paired_query_sha256':sha256(STUDY/'paired-query-differences.f64.npy'),
        'bootstrap_sha256':sha256(STUDY/'bootstrap-differences.f64.npy'),
        'seconds_before_audit':time.monotonic()-started,'no_automatic_further_extension':True,'final_test_queries_used':False})
    checked(folder/'coordinates.f32.npy',read(folder/'complete.json')['coordinate_sha256'])
    points=np.load(folder/'coordinates.f32.npy')
    # Scalar witnesses include all20 previously diagnosed extremes, with no
    # selection by the new candidate's quality scores.
    ids=np.unique([0,271,249999,250000,1999999,2000000,2000271,2004999]+
        [r['evaluation_index'] for r in read(AFFINE/'geometry-diagnostic-v1/complete.json')['top20']])
    scalar=scalar_lstsq(base[ids],native,movements,nearest[ids],similarity[ids],.1)
    np.testing.assert_allclose(points[ids],scalar,atol=2e-6,rtol=1e-6)
    # Independent centering/variance calculation checks the persisted FP32
    # displacement bound for every row, allowing only output-rounding error.
    max_excess=-float('inf');max_slack=0.
    for begin in range(0,len(base),8192):
        check();end=min(begin+8192,len(base));idx=nearest[begin:end]
        sim=similarity[begin:end].astype(np.float64)
        weights=np.exp((sim-sim.max(axis=1,keepdims=True))/.05)
        weights/=weights.sum(axis=1,keepdims=True)
        changes=movements[idx]
        center=np.sum(weights[:,:,None]*changes,axis=1)
        variance=np.sum(weights*np.sum((changes-center[:,None])**2,axis=2),axis=1)
        residual=points[begin:end].astype(np.float64)-base[begin:end]-center
        excess=np.linalg.norm(residual,axis=1)-2*np.sqrt(variance)
        slack=8*np.finfo(np.float32).eps*np.maximum(1,np.maximum(abs(points[begin:end]),abs(base[begin:end])).max(axis=1))
        assert np.all(excess<=slack)
        max_excess=max(max_excess,float(excess.max()));max_slack=max(max_slack,float(slack.max()))
    audited,audited_record,metric_witness=verify_metrics(output,points,metadata,truths,check)
    np.testing.assert_array_equal(audited,values[case])
    stack=np.stack([values[c] for c in controls]+[audited])
    matrix=np.array([[-1,0,0,1],[0,-1,0,1],[0,0,-1,1]],dtype=np.int64)
    independent=np.einsum('ck,kqm->qcm',matrix,stack).reshape(5000,27)
    np.testing.assert_array_equal(independent,delta)
    replay=explicit_bootstrap(independent,plan['bootstrap_resamples'],plan['bootstrap_seed'],check)
    np.testing.assert_allclose(replay,bootstrap,atol=5e-14,rtol=0)
    replay_ci=np.quantile(replay,[.025/27,1-.025/27],axis=0).T
    np.testing.assert_allclose(replay_ci,ci,atol=5e-14,rtol=0)
    flags=[]
    for k,control in enumerate(controls):
        offset=k*9;mean=independent[:,offset:offset+9].mean(axis=0);row=comparison['controls'][control]
        worst=min(float(np.min(np.asarray(audited_record[p][kind][field])-records[control][p][kind][field]))
            for p in BUDGETS for kind in ['cohort_macro','continuity_cohort_macro'] for field in ['field','decade','type'])
        np.testing.assert_allclose(worst,row['minimum_cohort_macro_difference'],atol=1e-14,rtol=0)
        if k==2:
            keep=all(mean[m]>=-.001 and replay_ci[offset+m,0]>=-.002 for m in range(9)) and worst>=-.002
            gain=True
        else:
            keep=all(mean[m]>=-.005 for m in [1,2,3,5,6,7,8]) and worst>=-.01
            gain=all(mean[m]>=(.01 if k==0 else .005) and replay_ci[offset+m,0]>0 for m in [0,4])
        assert row['retention_passed']==bool(keep) and row['screen_passed']==bool(keep and gain)
        flags.append(bool(keep and gain))
    geometry_again=bool(np.linalg.norm(points.astype(np.float64)-base,axis=1).max()<=5)
    assert comparison['passes_all_controls_and_geometry']==(geometry_again and all(flags))
    write_json(STUDY/'result-audit.json',{'status':'passed','completed_utc':now(),'summary_sha256':sha256(STUDY/'summary.json'),
        'scalar_lstsq_max_absolute_error':float(abs(points[ids]-scalar).max()),'scalar_witness_indices':ids.tolist(),
        'all_rows_independent_geometric_bound_passed':True,'max_FP32_bound_excess':max_excess,
        'max_FP32_rounding_slack':max_slack,'metric_witnesses':metric_witness,
        'all27_contrasts_and3_control_screens_replayed':True,
        'bootstrap_max_absolute_difference':float(abs(replay-bootstrap).max()),
        'seconds_total':time.monotonic()-started,'worker_sha256':sha256(Path(__file__)),
        'final_test_queries_used':False})


if __name__=='__main__':
    with threadpool_limits(limits=4):
        run()
