"""One fixed cap, five controls, independent metric and bootstrap replay."""
from threadpoolctl import threadpool_limits
from totalcap_common import *
from totalcap import totalcap,scalar_cap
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
    if any((STUDY/n).exists() for n in ['maps','summary.json','result-audit.json']):raise FileExistsError('Preserve total-cap attempt')
    metadata=read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata],np.arange(250000,255000))
    np.testing.assert_array_equal([r['row'] for r in metadata],np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    truths={'original250k':truth_arrays(ROOT/'validation/source-truth'),
        'density2m':truth_arrays(C/'density-2m-v1/source-truth',nested=True)}
    values,records,witnesses={},{},{}
    for control,(folder,path) in zip(CONTROLS,CONTROL_PATHS):
        values[control],records[control],witnesses[control]=verify_metrics(folder,np.load(path),metadata,truths,check)
    base=np.load(DIRECT);raw=np.load(RAW);map_started=time.monotonic()
    points,active=totalcap(base,raw,5.)
    folder=STUDY/'maps'/CASE;folder.mkdir(parents=True,exist_ok=False)
    np.save(folder/'coordinates.f32.npy',points)
    lengths=np.linalg.norm(points.astype(np.float64)-base,axis=1)
    write_json(folder/'complete.json',{'status':'complete','total_cap':5.,'clipped_rows':int(active.sum()),
        'clipped_indices':np.flatnonzero(active).tolist(),'maximum_total_displacement':float(lengths.max()),
        'coordinate_sha256':sha256(folder/'coordinates.f32.npy'),'parent_coordinate_sha256':sha256(RAW),
        'contract_sha256':sha256(STUDY/'contract.json'),'mapping_seconds':time.monotonic()-map_started,
        'geometry_screen_passed':bool(lengths.max()<=5),'staged_bounds':'Parent linear correction is bounded by2sigma; final total displacement is capped at5. No post-cap linear-only bound is claimed.',
        'final_test_queries_used':False})
    output=STUDY/'scores'/CASE;output.mkdir(parents=True,exist_ok=False)
    values[CASE],records[CASE]=score(points,output,{'coordinate_sha256':sha256(folder/'coordinates.f32.npy'),
        'map_receipt_sha256':sha256(folder/'complete.json')},metadata,truths,check)
    write_json(output/'complete.json',{'status':'complete','coordinate_sha256':sha256(folder/'coordinates.f32.npy'),
        'score_sha256':{p:sha256(output/p/'score.json') for p in BUDGETS},'final_test_queries_used':False})
    delta=np.concatenate([values[CASE]-values[c] for c in CONTROLS],axis=1)
    assert delta.shape==(5000,45)
    boot=paired_bootstrap(delta,plan['bootstrap_resamples'],plan['bootstrap_seed'],check)
    ci=np.quantile(boot,[.025/45,1-.025/45],axis=0).T
    comparison={'name':CASE,'controls':{}}
    for k,control in enumerate(CONTROLS):
        mean=delta[:,k*9:k*9+9].mean(axis=0);intervals=ci[k*9:k*9+9];worst=macro(records[CASE],records[control])
        if control=='raw200':
            keep=min(mean)>=-.001 and intervals[:,0].min()>=-.002 and worst>=-.002;gain=True
        elif control=='previous50':
            keep=min(mean)>=-.005 and worst>=-.01;gain=True
        else:
            keep=min(mean[[1,2,3,5,6,7,8]])>=-.005 and worst>=-.01
            gain=min(mean[[0,4]])>=(.01 if control=='direct' else .005) and min(intervals[[0,4],0])>0
        comparison['controls'][control]={'difference':mean.tolist(),'family95_intervals':intervals.tolist(),
            'minimum_cohort_macro_difference':worst,'retention_passed':bool(keep),'screen_passed':bool(keep and gain)}
    comparison['passes_all_controls_and_geometry']=bool(lengths.max()<=5 and all(x['screen_passed'] for x in comparison['controls'].values()))
    np.save(STUDY/'paired-query-differences.f64.npy',delta);np.save(STUDY/'bootstrap-differences.f64.npy',boot)
    write_json(STUDY/'summary.json',{'status':'complete','completed_utc':now(),'metrics':METRICS,
        'contract_sha256':sha256(STUDY/'contract.json'),'family_size':45,'bootstrap_resamples':plan['bootstrap_resamples'],
        'bootstrap_seed':plan['bootstrap_seed'],'means':{n:v.mean(axis=0).tolist() for n,v in values.items()},
        'candidate':comparison,'geometry':read(folder/'complete.json'),
        'paired_query_sha256':sha256(STUDY/'paired-query-differences.f64.npy'),'bootstrap_sha256':sha256(STUDY/'bootstrap-differences.f64.npy'),
        'seconds_before_audit':time.monotonic()-started,'no_automatic_further_extension':True,'final_test_queries_used':False})
    checked(folder/'coordinates.f32.npy',read(folder/'complete.json')['coordinate_sha256'])
    persisted=np.load(folder/'coordinates.f32.npy')
    # Every unaffected row is byte-identical; all affected rows receive a scalar witness.
    actual=np.linalg.norm(persisted.astype(np.float64)-base,axis=1)
    assert np.all(actual<=5.)
    np.testing.assert_array_equal(persisted[~active].view(np.uint32),raw[~active].view(np.uint32))
    ids=np.array(read(STUDY/'math-qualification.json')['scalar_witness_indices'])
    expected=scalar_cap(base[ids],raw[ids])
    np.testing.assert_allclose(persisted[ids],expected,atol=2e-6,rtol=1e-7)
    audited,audited_record,metric_witness=verify_metrics(output,persisted,metadata,truths,check)
    np.testing.assert_array_equal(audited,values[CASE])
    stack=np.stack([values[c] for c in CONTROLS]+[audited])
    matrix=np.column_stack([-np.eye(5,dtype=np.int64),np.ones(5,dtype=np.int64)])
    independent=np.einsum('ck,kqm->qcm',matrix,stack).reshape(5000,45)
    np.testing.assert_array_equal(independent,delta)
    replay=explicit_bootstrap(independent,plan['bootstrap_resamples'],plan['bootstrap_seed'],check)
    np.testing.assert_allclose(replay,boot,atol=5e-14,rtol=0)
    replay_ci=np.quantile(replay,[.025/45,1-.025/45],axis=0).T
    np.testing.assert_allclose(replay_ci,ci,atol=5e-14,rtol=0)
    flags=[]
    for k,control in enumerate(CONTROLS):
        mean=independent[:,k*9:k*9+9].mean(axis=0);intervals=replay_ci[k*9:k*9+9]
        worst=min(float(np.min(np.asarray(audited_record[p][kind][field])-records[control][p][kind][field]))
            for p in BUDGETS for kind in ['cohort_macro','continuity_cohort_macro'] for field in ['field','decade','type'])
        if k==4:
            keep=all(mean[m]>=-.001 and intervals[m,0]>=-.002 for m in range(9)) and worst>=-.002;gain=True
        elif k==3:
            keep=all(mean[m]>=-.005 for m in range(9)) and worst>=-.01;gain=True
        else:
            keep=all(mean[m]>=-.005 for m in [1,2,3,5,6,7,8]) and worst>=-.01
            gain=all(mean[m]>=(.01 if k==0 else .005) and intervals[m,0]>0 for m in [0,4])
        row=comparison['controls'][control]
        np.testing.assert_allclose(worst,row['minimum_cohort_macro_difference'],atol=1e-14,rtol=0)
        assert row['retention_passed']==bool(keep) and row['screen_passed']==bool(keep and gain)
        flags.append(bool(keep and gain))
    assert comparison['passes_all_controls_and_geometry']==bool(actual.max()<=5 and all(flags))
    write_json(STUDY/'result-audit.json',{'status':'passed','completed_utc':now(),'summary_sha256':sha256(STUDY/'summary.json'),
        'all_rows_final_movement_bound_passed':True,'all_unchanged_rows_bit_identical':True,
        'scalar_witness_max_absolute_error':float(abs(persisted[ids]-expected).max()),'scalar_witness_indices':ids.tolist(),
        'metric_witnesses':metric_witness,'all45_contrasts_and5_control_screens_replayed':True,
        'bootstrap_max_absolute_difference':float(abs(replay-boot).max()),'seconds_total':time.monotonic()-started,
        'worker_sha256':sha256(Path(__file__)),'final_test_queries_used':False})

if __name__=='__main__':
    with threadpool_limits(limits=4):run()
