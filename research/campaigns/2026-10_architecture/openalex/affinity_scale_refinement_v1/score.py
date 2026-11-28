"""Fixed bounded affine transfer after four registered affinity/dimension endpoints."""
import pickle
from threadpoolctl import threadpool_limits
from scale_common import *
from campaign_native_local_cap import score,BUDGETS
from campaign_density_score import truth_arrays
from local_cap_geometry import paired_bootstrap
from audit_native_init_result import verify_metrics,explicit_bootstrap

def macro(left,right):
    return min(float(np.min(np.asarray(left[p][kind][field])-right[p][kind][field]))
        for p in BUDGETS for kind in ['cohort_macro','continuity_cohort_macro'] for field in ['field','decade','type'])

def run():
    started=time.monotonic();plan=qualify();w=window();check=lambda:guard(w['deadline_timestamp'],8)
    assert read(STUDY/'fits/terminal.json')['status']=='complete'
    if any((STUDY/n).exists() for n in ['maps','summary.json','result-audit.json']):raise FileExistsError('Preserve coordinate-dose scores')
    metadata=read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata],np.arange(250000,255000))
    np.testing.assert_array_equal([r['row'] for r in metadata],np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    truths={'original250k':truth_arrays(ROOT/'validation/source-truth'),
        'density2m':truth_arrays(C/'density-2m-v1/source-truth',nested=True)}
    nearest=np.load(SEARCH/'nearest.u32.npy',mmap_mode='r');similarity=np.load(SEARCH/'cosine.f32.npy',mmap_mode='r')
    values={};records={};geometry_audits={};fit_witnesses={};metric_witnesses={}
    for affinity_case,d in CASES:
        key=case_key(affinity_case,d)
        check();p=paths(d);fit=STUDY/f'fits/{key}';snapshot=fit/f'i{TARGET[d]:05d}'
        receipt=read(snapshot/'complete.json');binding=read(fit/'contract.json')
        assert binding['case']==affinity_case
        assert receipt['binding']==binding and receipt['completed_updates']==TARGET[d]
        assert binding['worker_sha256']==sha256(CODE/'fit.py')
        assert binding['contract_sha256']==sha256(STUDY/'contract.json')
        assert binding['affinity_complete_sha256']==plan['input_sha256'][str(AFFINITY/'complete.json')]
        checked(snapshot/'state.pkl',receipt['checkpoint_sha256']);checked(snapshot/'anchors.f64.npy',receipt['coordinate_sha256'])
        with (snapshot/'state.pkl').open('rb') as f:state=pickle.load(f)
        with (fit/'qualification-middle.pkl').open('rb') as f:qualified=pickle.load(f)
        assert state['binding']==qualified['binding']==binding and state['completed_updates']==TARGET[d]
        np.testing.assert_array_equal(state['coordinates'],np.load(snapshot/'anchors.f64.npy'))
        assert state['gradient_descent_params']==qualified['gradient_descent_params']
        assert state['random_state']==qualified['random_state']==0
        assert set(state['optimizer'])=={'gains','update'}
        for a in [state['coordinates'],*state['optimizer'].values()]:
            assert a.shape==(2000000,d) and a.dtype==np.float64 and np.isfinite(a).all()
        assert read(fit/'terminal.json')['additional_updates']==TARGET[d]
        assert read(fit/'full-restart-qualification.json')['full2M_continuous4_vs2_disk2_arrays_exact']
        fit_witnesses[key]={'complete_coordinate_optimizer_state_passed':True,'qualified_parameters_unchanged':True,
            'completed_updates':TARGET[d],'coordinate_sha256':receipt['coordinate_sha256']}
        del state,qualified
        base=np.load(p['direct']);native,motion=geometry(d,snapshot);math=math_module(d)
        maps={};counts={};map_started=time.monotonic()
        for case in ['translation','affine']:
            folder=STUDY/f'maps/{key}/{case}';folder.mkdir(parents=True,exist_ok=False)
            maps[case]=np.lib.format.open_memmap(folder/'coordinates.f32.npy',mode='w+',dtype=np.float32,shape=base.shape)
            counts[case]={'total_clipped':0,'max_total_displacement':0.}
        raw_path=STUDY/f'maps/{key}/affine/pre-totalcap.f32.npy'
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
            point.flush();folder=STUDY/f'maps/{key}/{case}'
            write_json(folder/'complete.json',{'status':'complete','dimension':d,'affinity_case':affinity_case,'case':case,'completed_updates':TARGET[d],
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
            folder=STUDY/f'maps/{key}/{case}';checked(folder/'coordinates.f32.npy',read(folder/'complete.json')['coordinate_sha256'])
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
        geometry_audits[key]={'all_rows_intermediate_bound_and_final_total_bound_passed':True,
            'all_rows_final_cap_composition_bit_identical':True,'max_intermediate_FP32_bound_excess':max_excess,
            'max_rounding_slack':max_slack,'all_rows_independent_translation_max_error':translation_error,
            'scalar_witness_indices':ids.tolist(),'scalar_max_absolute_error':float(abs(oracle-maps['affine'][ids]).max())}
        values[key]={};records[key]={};metric_witnesses[key]={}
        for control,folder,coords in [('direct',C/f'native-local-cap-v1/control-{d}d',base),
            ('incumbent',p['incumbent_scores'],np.load(p['incumbent_map']))]:
            values[key][control],records[key][control],metric_witnesses[key][control]=verify_metrics(folder,coords,metadata,truths,check)
        for case in ['translation','affine']:
            folder=STUDY/f'scores/{key}/{case}';folder.mkdir(parents=True,exist_ok=False)
            values[key][case],records[key][case]=score(maps[case],folder,
                {'coordinate_sha256':sha256(STUDY/f'maps/{key}/{case}/coordinates.f32.npy'),
                 'map_receipt_sha256':sha256(STUDY/f'maps/{key}/{case}/complete.json')},metadata,truths,check)
            write_json(folder/'complete.json',{'status':'complete','coordinate_sha256':sha256(STUDY/f'maps/{key}/{case}/coordinates.f32.npy'),
                'score_sha256':{panel:sha256(folder/panel/'score.json') for panel in BUDGETS},'final_test_queries_used':False})
            audited,record,witness=verify_metrics(folder,maps[case],metadata,truths,check)
            np.testing.assert_array_equal(audited,values[key][case]);records[key][case]=record
            metric_witnesses[key][case]=witness
    keys=[case_key(case,d) for case,d in CASES]
    delta=np.concatenate([values[key]['affine']-values[key][control] for key in keys for control in CONTROLS],axis=1)
    family=len(CASES)*len(CONTROLS)*len(METRICS)
    assert family==plan['family_size']==108 and delta.shape==(5000,family)
    bootstrap=paired_bootstrap(delta,plan['bootstrap_resamples'],plan['bootstrap_seed'],check)
    ci=np.quantile(bootstrap,[.025/family,1-.025/family],axis=0).T
    comparisons=[]
    for case_index,(affinity_case,d) in enumerate(CASES):
        key=case_key(affinity_case,d)
        result={'case':affinity_case,'key':key,'dimension':d,'start_updates':START[d],'target_updates':TARGET[d],'controls':{}}
        for k,control in enumerate(CONTROLS):
            offset=27*case_index+9*k;mean=delta[:,offset:offset+9].mean(axis=0);intervals=ci[offset:offset+9]
            worst=macro(records[key]['affine'],records[key][control])
            keep=min(mean[[1,2,3,5,6,7,8]])>=-.005 and worst>=-.01
            gain=min(mean[[0,4]])>=(.01 if k==0 else .005) and min(intervals[[0,4],0])>0
            result['controls'][control]={'difference':mean.tolist(),'family95_intervals':intervals.tolist(),
                'minimum_cohort_macro_difference':worst,'retention_passed':bool(keep),'screen_passed':bool(keep and gain)}
        result['passes_primary_controls_and_geometry']=all(result['controls'][name]['screen_passed'] for name in ['direct','incumbent'])
        result['translation_comparison_is_diagnostic_only']=True
        comparisons.append(result)
    np.save(STUDY/'paired-query-differences.f64.npy',delta);np.save(STUDY/'bootstrap-differences.f64.npy',bootstrap)
    write_json(STUDY/'summary.json',{'status':'complete','completed_utc':now(),'contract_sha256':sha256(STUDY/'contract.json'),
        'metrics':METRICS,'family_size':family,'bootstrap_resamples':plan['bootstrap_resamples'],'bootstrap_seed':plan['bootstrap_seed'],
        'means':{key:{name:v.mean(axis=0).tolist() for name,v in values[key].items()} for key in keys},
        'comparisons':comparisons,'geometry':{key:{rule:read(STUDY/f'maps/{key}/{rule}/complete.json') for rule in ['translation','affine']} for key in keys},
        'fit':read(STUDY/'fits/terminal.json'),'paired_query_sha256':sha256(STUDY/'paired-query-differences.f64.npy'),
        'bootstrap_sha256':sha256(STUDY/'bootstrap-differences.f64.npy'),'seconds_before_bootstrap_audit':time.monotonic()-started,
        'no_automatic_further_extension':True,'final_test_queries_used':False})
    matrix=np.column_stack([-np.eye(3,dtype=np.int64),np.ones(3,dtype=np.int64)])
    pieces=[]
    for key in keys:
        stack=np.stack([values[key][control] for control in CONTROLS]+[values[key]['affine']])
        pieces.append(np.einsum('ck,kqm->qcm',matrix,stack).reshape(5000,27))
    independent=np.concatenate(pieces,axis=1);np.testing.assert_array_equal(independent,delta)
    replay=explicit_bootstrap(independent,plan['bootstrap_resamples'],plan['bootstrap_seed'],check)
    np.testing.assert_allclose(replay,bootstrap,atol=5e-14,rtol=0)
    replay_ci=np.quantile(replay,[.025/family,1-.025/family],axis=0).T
    np.testing.assert_allclose(replay_ci,ci,atol=5e-14,rtol=0)
    for case_index,key in enumerate(keys):
        flags=[]
        for k,control in enumerate(CONTROLS):
            offset=case_index*27+k*9;mean=independent[:,offset:offset+9].mean(axis=0);intervals=replay_ci[offset:offset+9]
            worst=min(float(np.min(np.asarray(records[key]['affine'][panel][kind][field])-records[key][control][panel][kind][field]))
                for panel in BUDGETS for kind in ['cohort_macro','continuity_cohort_macro'] for field in ['field','decade','type'])
            keep=all(mean[m]>=-.005 for m in [1,2,3,5,6,7,8]) and worst>=-.01
            gain=all(mean[m]>=(.01 if k==0 else .005) and intervals[m,0]>0 for m in [0,4])
            row=comparisons[case_index]['controls'][control]
            np.testing.assert_allclose(worst,row['minimum_cohort_macro_difference'],atol=1e-14,rtol=0)
            assert row['retention_passed']==bool(keep) and row['screen_passed']==bool(keep and gain)
            flags.append(bool(keep and gain))
        assert comparisons[case_index]['passes_primary_controls_and_geometry']==all(flags[:2])
    write_json(STUDY/'result-audit.json',{'status':'passed','completed_utc':now(),'summary_sha256':sha256(STUDY/'summary.json'),
        'fit_states':fit_witnesses,'all_rows_geometry':geometry_audits,'metric_witnesses':metric_witnesses,
        'all108_contrasts_and12_control_screens_replayed':True,'bootstrap_max_absolute_difference':float(abs(replay-bootstrap).max()),
        'seconds_total':time.monotonic()-started,'worker_sha256':sha256(Path(__file__)),'final_test_queries_used':False})

if __name__=='__main__':
    with threadpool_limits(limits=4):run()
