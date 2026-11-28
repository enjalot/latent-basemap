"""Fixed bounded affine transfer from two training-only local-window layouts."""
import pickle
from threadpoolctl import threadpool_limits
from window_common import *
from campaign_native_local_cap import score,BUDGETS
from campaign_density_score import truth_arrays
from local_cap_geometry import paired_bootstrap
from audit_native_init_result import verify_metrics,explicit_bootstrap
from stitch_audit import audit_stitch

def macro(left,right):
    return min(float(np.min(np.asarray(left[p][kind][field])-right[p][kind][field]))
        for p in BUDGETS for kind in ['cohort_macro','continuity_cohort_macro'] for field in ['field','decade','type'])

def run():
    started=time.monotonic();plan=qualify();w=window();check=lambda:guard(w['deadline_timestamp'],8)
    assert read(STUDY/'fits/terminal.json')['status']=='complete'
    if any((STUDY/n).exists() for n in ['maps','summary.json','result-audit.json']):raise FileExistsError('Preserve window-refinement scores')
    metadata=read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata],np.arange(250000,255000))
    np.testing.assert_array_equal([r['row'] for r in metadata],np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    truths={'original250k':truth_arrays(ROOT/'validation/source-truth'),
        'density2m':truth_arrays(C/'density-2m-v1/source-truth',nested=True)}
    nearest=np.load(SEARCH/'nearest.u32.npy',mmap_mode='r');similarity=np.load(SEARCH/'cosine.f32.npy',mmap_mode='r')
    values={};records={};geometry_audits={};fit_witnesses={};metric_witnesses={};boundary_masks={};boundary_records={}
    for d in [2,3]:
        check();p=paths(d)
        snapshot=STUDY/f'fits/{d}d'
        receipt=read(snapshot/'complete.json')
        assert receipt['status']=='complete' and receipt['windows']==128 and receipt['epochs_per_window']==200
        assert receipt['contract_sha256']==sha256(STUDY/'contract.json')
        checked(snapshot/'stitched.f64.npy',receipt['stitched_sha256'])
        checked(snapshot/'owner.i16.npy',receipt['owner_sha256'])
        fit_witnesses[str(d)]=audit_stitch(d,plan,check)
        base=np.load(p['direct']);native,motion=geometry(d,snapshot);math=math_module(d)
        centers=np.load(COVERAGE/f'centers-{d}d.f64.npy')
        center_distances=np.linalg.norm(base[-5000:].astype(np.float64)[:,None,:]-centers[None,:,:],axis=2)
        nearest_two=np.sort(center_distances,axis=1)[:,:2]
        assert np.all(nearest_two[:,1]>0)
        seam=nearest_two[:,0]/nearest_two[:,1]>.8
        assert 50<=seam.sum()<=4950
        boundary_masks[d]={'seam':seam,'interior':~seam}
        boundary_records[str(d)]={'threshold_nearest_two_center_ratio':.8,'query_counts':{name:int(mask.sum()) for name,mask in boundary_masks[d].items()},'controls':{}}
        assert boundary_records[str(d)]['query_counts']==plan['boundary_group_counts_before_fit'][str(d)]
        maps={};counts={};map_started=time.monotonic()
        for case in ['translation','affine']:
            folder=STUDY/f'maps/{d}d/{case}';folder.mkdir(parents=True,exist_ok=False)
            maps[case]=np.lib.format.open_memmap(folder/'coordinates.f32.npy',mode='w+',dtype=np.float32,shape=base.shape)
            counts[case]={'total_clipped':0,'max_total_displacement':0.}
        raw_path=STUDY/f'maps/{d}d/affine/pre-totalcap.f32.npy'
        raw=np.lib.format.open_memmap(raw_path,mode='w+',dtype=np.float32,shape=base.shape)
        linear_clipped=0
        for begin in range(0,len(base),8192):
            check();end=min(begin+8192,len(base));nn=nearest[begin:end];sim=similarity[begin:end];b=base[begin:end]
            proposed,_=transport(b,motion,nn,sim)
            maps['translation'][begin:end],active=totalcap(b,proposed)
            counts['translation']['total_clipped']+=int(active.sum())
            proposed,stats=math.affine_displacement(b,native,motion,nn,sim,.1)
            assert np.all(stats['linear_norm']<=stats['cap_limit']+1e-12)
            linear_clipped+=int(stats['cap_active'].sum());raw[begin:end]=proposed
            maps['affine'][begin:end],active=totalcap(b,proposed)
            counts['affine']['total_clipped']+=int(active.sum())
            for case in maps:
                length=np.linalg.norm(maps[case][begin:end].astype(np.float64)-b,axis=1)
                assert length.max()<=5
                counts[case]['max_total_displacement']=max(counts[case]['max_total_displacement'],float(length.max()))
        raw.flush()
        for case,point in maps.items():
            point.flush();folder=STUDY/f'maps/{d}d/{case}'
            write_json(folder/'complete.json',{'status':'complete','dimension':d,'case':case,'epochs_per_window':TARGET[d],
                'contract_sha256':sha256(STUDY/'contract.json'),'coordinate_sha256':sha256(folder/'coordinates.f32.npy'),
                'snapshot_receipt_sha256':sha256(snapshot/'complete.json'),'diagnostics':counts[case],
                'linear_clipped_rows':linear_clipped if case=='affine' else None,
                'pre_totalcap_sha256':sha256(raw_path) if case=='affine' else None,
                'mapping_seconds_both_rules':time.monotonic()-map_started,'geometry_screen_passed':True,
                'staged_bounds':'Affine linear term<=2sigma before finaltotalcap5; translation has only finaltotalcap5.',
                'final_test_queries_used':False})
        # Independently check the stored intermediate linear-only bound and final composition.
        check();raw=np.load(raw_path);max_excess=-float('inf');max_slack=0.;translation_error=0.
        for case in maps:
            folder=STUDY/f'maps/{d}d/{case}';checked(folder/'coordinates.f32.npy',read(folder/'complete.json')['coordinate_sha256'])
            maps[case]=np.load(folder/'coordinates.f32.npy')
        for begin in range(0,len(base),8192):
            check();end=min(begin+8192,len(base));idx=nearest[begin:end];sim=similarity[begin:end].astype(np.float64)
            soft=np.exp((sim-sim.max(axis=1,keepdims=True))/.05);soft/=soft.sum(axis=1,keepdims=True)
            changes=motion[idx];center=np.sum(soft[:,:,None]*changes,axis=1)
            variance=np.sum(soft*np.sum((changes-center[:,None])**2,axis=2),axis=1)
            residual=raw[begin:end].astype(np.float64)-base[begin:end]-center
            excess=np.linalg.norm(residual,axis=1)-2*np.sqrt(variance)
            slack=8*np.finfo(np.float32).eps*np.maximum(1,np.maximum(abs(raw[begin:end]),abs(base[begin:end])).max(axis=1))
            assert np.all(excess<=slack)
            max_excess=max(max_excess,float(excess.max()));max_slack=max(max_slack,float(slack.max()))
            expected,active=totalcap(base[begin:end],raw[begin:end])
            np.testing.assert_array_equal(expected.view(np.uint32),maps['affine'][begin:end].view(np.uint32))
            proposed=(base[begin:end].astype(np.float64)+center).astype(np.float32)
            expected,_=totalcap(base[begin:end],proposed)
            np.testing.assert_allclose(expected,maps['translation'][begin:end],atol=2e-6,rtol=1e-7)
            translation_error=max(translation_error,float(abs(expected-maps['translation'][begin:end]).max()))
            for point in maps.values():assert np.linalg.norm(point[begin:end].astype(np.float64)-base[begin:end],axis=1).max()<=5
        lengths=np.linalg.norm(raw.astype(np.float64)-base,axis=1)
        ids=np.unique(np.r_[[0,271,249999,250000,791874,1999999,2000000,2000271,2004999],np.argsort(lengths)[-20:]])
        oracle=math.scalar_lstsq(base[ids],native,motion,nearest[ids],similarity[ids],.1)
        np.testing.assert_allclose(oracle,raw[ids],atol=2e-6,rtol=1e-7)
        oracle=scalar_cap(base[ids],oracle)
        np.testing.assert_allclose(oracle,maps['affine'][ids],atol=2e-6,rtol=1e-7)
        geometry_audits[str(d)]={'all_rows_intermediate_bound_and_final_total_bound_passed':True,
            'all_rows_final_cap_composition_bit_identical':True,'max_intermediate_FP32_bound_excess':max_excess,
            'max_rounding_slack':max_slack,'all_rows_independent_translation_max_error':translation_error,
            'scalar_witness_indices':ids.tolist(),'scalar_max_absolute_error':float(abs(oracle-maps['affine'][ids]).max())}
        values[d]={};records[d]={};metric_witnesses[str(d)]={}
        for control,folder,coords in [('direct',C/f'native-local-cap-v1/control-{d}d',base),
            ('incumbent',p['incumbent_scores'],np.load(p['incumbent_map']))]:
            values[d][control],records[d][control],metric_witnesses[str(d)][control]=verify_metrics(folder,coords,metadata,truths,check)
        for case in ['translation','affine']:
            folder=STUDY/f'scores/{d}d/{case}';folder.mkdir(parents=True,exist_ok=False)
            values[d][case],records[d][case]=score(maps[case],folder,
                {'coordinate_sha256':sha256(STUDY/f'maps/{d}d/{case}/coordinates.f32.npy'),
                 'map_receipt_sha256':sha256(STUDY/f'maps/{d}d/{case}/complete.json')},metadata,truths,check)
            write_json(folder/'complete.json',{'status':'complete','coordinate_sha256':sha256(STUDY/f'maps/{d}d/{case}/coordinates.f32.npy'),
                'score_sha256':{panel:sha256(folder/panel/'score.json') for panel in BUDGETS},'final_test_queries_used':False})
            audited,record,witness=verify_metrics(folder,maps[case],metadata,truths,check)
            np.testing.assert_array_equal(audited,values[d][case]);records[d][case]=record
            metric_witnesses[str(d)][case]=witness
    delta=np.concatenate([values[d]['affine']-values[d][control] for d in [2,3] for control in CONTROLS],axis=1)
    assert delta.shape==(5000,54)
    bootstrap=paired_bootstrap(delta,plan['bootstrap_resamples'],plan['bootstrap_seed'],check)
    ci=np.quantile(bootstrap,[.025/54,1-.025/54],axis=0).T
    comparisons=[]
    for di,d in enumerate([2,3]):
        result={'dimension':d,'windows':128,'epochs_per_window':TARGET[d],'controls':{}}
        for k,control in enumerate(CONTROLS):
            offset=27*di+9*k;mean=delta[:,offset:offset+9].mean(axis=0);intervals=ci[offset:offset+9]
            worst=macro(records[d]['affine'],records[d][control])
            boundary={name:(values[d]['affine'][mask]-values[d][control][mask]).mean(axis=0).tolist() for name,mask in boundary_masks[d].items()}
            boundary_ok=min(min(row) for row in boundary.values())>=-.01
            boundary_records[str(d)]['controls'][control]=boundary
            keep=min(mean[[1,2,3,5,6,7,8]])>=-.005 and worst>=-.01 and boundary_ok
            gain=min(mean[[0,4]])>=(.01 if k==0 else .005) and min(intervals[[0,4],0])>0
            result['controls'][control]={'difference':mean.tolist(),'family95_intervals':intervals.tolist(),
                'minimum_cohort_macro_difference':worst,'boundary_group_differences':boundary,'boundary_retention_passed':bool(boundary_ok),'retention_passed':bool(keep),'screen_passed':bool(keep and gain)}
        result['passes_primary_controls_and_geometry']=all(result['controls'][c]['screen_passed'] for c in ['direct','incumbent'])
        result['translation_comparison_is_diagnostic_only']=True
        comparisons.append(result)
    np.save(STUDY/'paired-query-differences.f64.npy',delta);np.save(STUDY/'bootstrap-differences.f64.npy',bootstrap)
    write_json(STUDY/'summary.json',{'status':'complete','completed_utc':now(),'contract_sha256':sha256(STUDY/'contract.json'),
        'metrics':METRICS,'family_size':54,'bootstrap_resamples':plan['bootstrap_resamples'],'bootstrap_seed':plan['bootstrap_seed'],
        'means':{str(d):{n:v.mean(axis=0).tolist() for n,v in values[d].items()} for d in [2,3]},
        'comparisons':comparisons,'boundary_groups':boundary_records,'boundary_group_guards_are_point_estimates_not_additional_intervals':True,'geometry':{str(d):{case:read(STUDY/f'maps/{d}d/{case}/complete.json') for case in ['translation','affine']} for d in [2,3]},
        'fit':read(STUDY/'fits/terminal.json'),'paired_query_sha256':sha256(STUDY/'paired-query-differences.f64.npy'),
        'bootstrap_sha256':sha256(STUDY/'bootstrap-differences.f64.npy'),'seconds_before_bootstrap_audit':time.monotonic()-started,
        'no_automatic_further_extension':True,'final_test_queries_used':False})
    matrix=np.column_stack([-np.eye(3,dtype=np.int64),np.ones(3,dtype=np.int64)])
    pieces=[]
    for d in [2,3]:
        stack=np.stack([values[d][c] for c in CONTROLS]+[values[d]['affine']])
        pieces.append(np.einsum('ck,kqm->qcm',matrix,stack).reshape(5000,27))
    independent=np.concatenate(pieces,axis=1);np.testing.assert_array_equal(independent,delta)
    replay=explicit_bootstrap(independent,plan['bootstrap_resamples'],plan['bootstrap_seed'],check)
    np.testing.assert_allclose(replay,bootstrap,atol=5e-14,rtol=0)
    replay_ci=np.quantile(replay,[.025/54,1-.025/54],axis=0).T
    np.testing.assert_allclose(replay_ci,ci,atol=5e-14,rtol=0)
    for di,d in enumerate([2,3]):
        flags=[]
        for k,control in enumerate(CONTROLS):
            offset=di*27+k*9;mean=independent[:,offset:offset+9].mean(axis=0);intervals=replay_ci[offset:offset+9]
            worst=min(float(np.min(np.asarray(records[d]['affine'][p][kind][field])-records[d][control][p][kind][field]))
                for p in BUDGETS for kind in ['cohort_macro','continuity_cohort_macro'] for field in ['field','decade','type'])
            group_means={name:independent[mask,offset:offset+9].mean(axis=0) for name,mask in boundary_masks[d].items()}
            boundary_ok=all(np.all(row>=-.01) for row in group_means.values())
            keep=all(mean[m]>=-.005 for m in [1,2,3,5,6,7,8]) and worst>=-.01 and boundary_ok
            gain=all(mean[m]>=(.01 if k==0 else .005) and intervals[m,0]>0 for m in [0,4])
            row=comparisons[di]['controls'][control]
            np.testing.assert_allclose(worst,row['minimum_cohort_macro_difference'],atol=1e-14,rtol=0)
            for name,means in group_means.items():np.testing.assert_allclose(means,row['boundary_group_differences'][name],atol=1e-14,rtol=0)
            assert row['boundary_retention_passed']==bool(boundary_ok)
            assert row['retention_passed']==bool(keep) and row['screen_passed']==bool(keep and gain)
            flags.append(bool(keep and gain))
        assert comparisons[di]['passes_primary_controls_and_geometry']==all(flags[:2])
    write_json(STUDY/'result-audit.json',{'status':'passed','completed_utc':now(),'summary_sha256':sha256(STUDY/'summary.json'),
        'fit_states':fit_witnesses,'all_rows_geometry':geometry_audits,'metric_witnesses':metric_witnesses,
        'all54_contrasts_and6_control_screens_replayed':True,'bootstrap_max_absolute_difference':float(abs(replay-bootstrap).max()),
        'seconds_total':time.monotonic()-started,'worker_sha256':sha256(Path(__file__)),'final_test_queries_used':False})

if __name__=='__main__':
    with threadpool_limits(limits=4):run()
