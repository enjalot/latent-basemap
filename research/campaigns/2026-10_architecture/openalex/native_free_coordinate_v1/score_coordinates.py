"""Unseen-map recovery and a separate actual-anchor diagnostic after native-loss fitting."""
import torch
from threadpoolctl import threadpool_limits
from coordinate_common import *
from campaign_native_local_cap import score,BUDGETS
from campaign_density_score import truth_arrays
from local_cap_geometry import paired_bootstrap
from audit_native_init_result import verify_metrics,explicit_bootstrap
sys.path.insert(0,str(C/'training-generalization-code-v1'))
from training_generalization_checks import map_witnesses
from score_validation import map_recall

TRAIN_BUDGETS=[15,30,50,100,250,500,1000,2000,16000]

def macro(left,right):
    return min(float(np.min(np.asarray(left[p][kind][field])-right[p][kind][field]))
        for p in BUDGETS for kind in ['cohort_macro','continuity_cohort_macro'] for field in ['field','decade','type'])

def training_diagnostic(d,target,snapshot,check):
    check();native=np.load(paths(d)['native']);points=np.load(snapshot/'anchors.f32.npy')
    selected=np.load(TRAINING/'training_query_indices.u32.npy')
    assert len(selected)==512 and len(np.unique(selected))==512
    mask=np.ones(len(native),bool);mask[selected]=False
    anchors=np.load(GRAPH/'store_rows.u32.npy')
    np.testing.assert_array_equal(anchors[mask],np.load(TRAINING/'reference_store_rows.u32.npy'))
    np.testing.assert_array_equal(anchors[selected],np.load(TRAINING/'query_store_rows.u32.npy')[:512])
    offsets=np.load(TRAINING/'offsets.u64.npy')[:513]
    truth=np.load(TRAINING/'truth_indices.u32.npy')[:int(offsets[-1])]
    mass=np.load(TRAINING/'truth_mass.f64.npy')[:int(offsets[-1])]
    folder=STUDY/f'training-diagnostic/{d}d/u{target:07d}';folder.mkdir(parents=True,exist_ok=False)
    values,ties=map_recall(points[mask],points[selected],offsets,truth,mass,15,TRAIN_BUDGETS)
    witness=map_witnesses(points[mask],points[selected],offsets,truth,mass,values,TRAIN_BUDGETS)
    control=np.load(TRAINING/f'native-{d}d-recall.f64.npy')[:512]
    if target==MILESTONES[0]:
        baseline,_=map_recall(native[mask],native[selected],offsets,truth,mass,15,TRAIN_BUDGETS)
        np.testing.assert_array_equal(control,baseline)
        map_witnesses(native[mask],native[selected],offsets,truth,mass,control,TRAIN_BUDGETS)
    np.save(folder/'recall.f64.npy',values)
    record={'status':'complete','dimension':d,'additional_updates':target,'queries':512,'references':1999488,
        'budgets':TRAIN_BUDGETS,'free_coordinate_recall':values.mean(0).tolist(),'initial_native_recall':control.mean(0).tolist(),
        'difference':(values-control).mean(0).tolist(),'metric_witness':witness,'ties':ties,
        'recall_sha256':sha256(folder/'recall.f64.npy'),'truth_receipt_sha256':sha256(TRAINING/'truth-complete.json'),
        'interpretation':'Descriptive actualanchorcoordinate result ontraining references; separatefromunseenmaptransfer;notacapacityceilingorpromotiontest.',
        'final_test_queries_used':False}
    write_json(folder/'complete.json',record);return record

def endpoint(d,target,plan,check,metadata,truths,nearest,similarity):
    p=paths(d);fit=STUDY/f'fits/{d}d';snapshot=fit/f'u{target:07d}'
    receipt=read(snapshot/'complete.json');binding=read(fit/'contract.json')
    assert receipt['binding']==binding and receipt['completed_updates']==target
    assert binding['contract_sha256']==sha256(STUDY/'contract.json')
    assert binding['worker_sha256']==sha256(CODE/'train_coordinates.py')
    assert binding['optimizer_sha256']==sha256(CODE/'coordinate_optimizer.py')
    assert binding['native_sha256']==sha256(C/'priority-code-v1/native.py')
    assert binding['initial_coordinate_sha256']==plan['input_sha256'][str(p['native'])]
    assert binding['graph_sha256']==plan['input_sha256'][str(GRAPH/'neighbors.u32.npy')]
    assert binding['dimension']==d and binding['pair_seed']==2026101795+d
    checked(snapshot/'checkpoint.pt',receipt['checkpoint_sha256']);checked(snapshot/'anchors.f32.npy',receipt['coordinate_sha256'])
    state=torch.load(snapshot/'checkpoint.pt',map_location='cpu',weights_only=False)
    assert state['binding']==binding and state['completed_updates']==target
    assert state['coordinates'].dtype==torch.float32 and tuple(state['coordinates'].shape)==(2000000,d)
    np.testing.assert_array_equal(state['coordinates'].numpy(),np.load(snapshot/'anchors.f32.npy'))
    group=state['optimizer']['param_groups'];assert len(group)==1
    assert group[0]['lr']==.01 and group[0]['weight_decay']==0 and group[0]['betas']==(.9,.999) and group[0]['eps']==1e-8
    assert group[0]['foreach']==False and group[0]['fused']==False and group[0]['params']==[0]
    assert set(state['optimizer']['state'])=={0}
    opt=state['optimizer']['state'][0];assert int(opt['step'])==target
    for a in [state['coordinates'],opt['exp_avg'],opt['exp_avg_sq']]:
        assert tuple(a.shape)==(2000000,d) and a.dtype==torch.float32 and torch.isfinite(a).all()
    assert state['generator'].dtype==torch.uint8 and state['generator'].numel()>0
    fit_witness={'complete_coordinate_optimizer_state_passed':True,'completed_updates':target,
        'coordinate_sha256':receipt['coordinate_sha256'],'fresh_optimizer_settings_and_native_graph_loss_bound':True}
    del state,opt
    values={d:{}};records={d:{}};geometry_audits={};metric_witnesses={str(d):{}}
    base=np.load(p['direct']);native,motion=geometry(d,snapshot);math=math_module(d)
    maps={};counts={};map_started=time.monotonic()
    for case in ['translation','affine']:
        folder=STUDY/f'maps/{d}d/u{target:07d}/{case}';folder.mkdir(parents=True,exist_ok=False)
        maps[case]=np.lib.format.open_memmap(folder/'coordinates.f32.npy',mode='w+',dtype=np.float32,shape=base.shape)
        counts[case]={'total_clipped':0,'max_total_displacement':0.}
    raw_path=STUDY/f'maps/{d}d/u{target:07d}/affine/pre-totalcap.f32.npy'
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
        point.flush();folder=STUDY/f'maps/{d}d/u{target:07d}/{case}'
        write_json(folder/'complete.json',{'status':'complete','dimension':d,'case':case,'completed_updates':target,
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
        folder=STUDY/f'maps/{d}d/u{target:07d}/{case}';checked(folder/'coordinates.f32.npy',read(folder/'complete.json')['coordinate_sha256'])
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
        folder=STUDY/f'scores/{d}d/u{target:07d}/{case}';folder.mkdir(parents=True,exist_ok=False)
        values[d][case],records[d][case]=score(maps[case],folder,
            {'coordinate_sha256':sha256(STUDY/f'maps/{d}d/u{target:07d}/{case}/coordinates.f32.npy'),
             'map_receipt_sha256':sha256(STUDY/f'maps/{d}d/u{target:07d}/{case}/complete.json')},metadata,truths,check)
        write_json(folder/'complete.json',{'status':'complete','coordinate_sha256':sha256(STUDY/f'maps/{d}d/u{target:07d}/{case}/coordinates.f32.npy'),
            'score_sha256':{panel:sha256(folder/panel/'score.json') for panel in BUDGETS},'final_test_queries_used':False})
        audited,record,witness=verify_metrics(folder,maps[case],metadata,truths,check)
        np.testing.assert_array_equal(audited,values[d][case]);records[d][case]=record
        metric_witnesses[str(d)][case]=witness
    train=training_diagnostic(d,target,snapshot,check)
    return values[d],records[d],{'geometry':geometry_audits[str(d)],'fit_state':fit_witness,
        'metrics':metric_witnesses[str(d)],'training':train}

def run():
    started=time.monotonic();plan=qualify();w=window();check=lambda:guard(w['deadline_timestamp'],12)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_initialized()
    assert read(STUDY/'fits/terminal.json')['status']=='complete'
    if any((STUDY/n).exists() for n in ['maps','summary.json','result-audit.json']):raise FileExistsError('Preserve free-coordinate scores')
    metadata=read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata],np.arange(250000,255000))
    np.testing.assert_array_equal([r['row'] for r in metadata],np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    truths={'original250k':truth_arrays(ROOT/'validation/source-truth'),'density2m':truth_arrays(C/'density-2m-v1/source-truth',nested=True)}
    nearest=np.load(SEARCH/'nearest.u32.npy',mmap_mode='r');similarity=np.load(SEARCH/'cosine.f32.npy',mmap_mode='r')
    cases=[(d,n) for d in [2,3] for n in MILESTONES];values={};records={};witnesses={}
    for d,target in cases:
        key=f'{d}d-u{target:07d}'
        values[key],records[key],witnesses[key]=endpoint(d,target,plan,check,metadata,truths,nearest,similarity)
        write_json(STUDY/'score-progress.json',{'status':'scoring','completed_endpoints':list(values),'updated_utc':now(),'pid':os.getpid()})
    delta=np.concatenate([values[f'{d}d-u{n:07d}']['affine']-values[f'{d}d-u{n:07d}'][control] for d,n in cases for control in CONTROLS],axis=1)
    assert delta.shape==(5000,162)
    bootstrap=paired_bootstrap(delta,plan['bootstrap_resamples'],plan['bootstrap_seed'],check)
    ci=np.quantile(bootstrap,[.025/162,1-.025/162],axis=0).T
    comparisons=[]
    for i,(d,target) in enumerate(cases):
        key=f'{d}d-u{target:07d}';result={'name':key,'dimension':d,'additional_updates':target,'controls':{}}
        for k,control in enumerate(CONTROLS):
            offset=27*i+9*k;mean=delta[:,offset:offset+9].mean(axis=0);intervals=ci[offset:offset+9]
            worst=macro(records[key]['affine'],records[key][control])
            keep=min(mean[[1,2,3,5,6,7,8]])>=-.005 and worst>=-.01
            gain=min(mean[[0,4]])>=(.01 if k==0 else .005) and min(intervals[[0,4],0])>0
            result['controls'][control]={'difference':mean.tolist(),'family95_intervals':intervals.tolist(),
                'minimum_cohort_macro_difference':worst,'retention_passed':bool(keep),'screen_passed':bool(keep and gain)}
        result['passes_all_controls_and_geometry']=all(row['screen_passed'] for row in result['controls'].values())
        comparisons.append(result)
    np.save(STUDY/'paired-query-differences.f64.npy',delta);np.save(STUDY/'bootstrap-differences.f64.npy',bootstrap)
    write_json(STUDY/'summary.json',{'status':'complete','completed_utc':now(),'contract_sha256':sha256(STUDY/'contract.json'),
        'metrics':METRICS,'family_size':162,'bootstrap_resamples':plan['bootstrap_resamples'],'bootstrap_seed':plan['bootstrap_seed'],
        'means':{key:{name:v.mean(axis=0).tolist() for name,v in value.items()} for key,value in values.items()},
        'comparisons':comparisons,'training_diagnostics':{key:w['training'] for key,w in witnesses.items()},
        'geometry':{f'{d}d-u{n:07d}':{case:read(STUDY/f'maps/{d}d/u{n:07d}/{case}/complete.json') for case in ['translation','affine']} for d,n in cases},
        'fit':read(STUDY/'fits/terminal.json'),'paired_query_sha256':sha256(STUDY/'paired-query-differences.f64.npy'),
        'bootstrap_sha256':sha256(STUDY/'bootstrap-differences.f64.npy'),'seconds_before_bootstrap_audit':time.monotonic()-started,
        'no_automatic_further_extension':True,'final_test_queries_used':False})
    matrix=np.column_stack([-np.eye(3,dtype=np.int64),np.ones(3,dtype=np.int64)])
    independent=np.concatenate([np.einsum('ck,kqm->qcm',matrix,np.stack([values[f'{d}d-u{n:07d}'][c] for c in CONTROLS]+[values[f'{d}d-u{n:07d}']['affine']])).reshape(5000,27) for d,n in cases],axis=1)
    np.testing.assert_array_equal(independent,delta)
    replay=explicit_bootstrap(independent,plan['bootstrap_resamples'],plan['bootstrap_seed'],check)
    np.testing.assert_allclose(replay,bootstrap,atol=5e-14,rtol=0)
    replay_ci=np.quantile(replay,[.025/162,1-.025/162],axis=0).T
    np.testing.assert_allclose(replay_ci,ci,atol=5e-14,rtol=0)
    for i,(d,target) in enumerate(cases):
        key=f'{d}d-u{target:07d}';flags=[]
        for k,control in enumerate(CONTROLS):
            offset=i*27+k*9;mean=independent[:,offset:offset+9].mean(axis=0);intervals=replay_ci[offset:offset+9]
            worst=min(float(np.min(np.asarray(records[key]['affine'][p][kind][field])-records[key][control][p][kind][field]))
                for p in BUDGETS for kind in ['cohort_macro','continuity_cohort_macro'] for field in ['field','decade','type'])
            keep=all(mean[m]>=-.005 for m in [1,2,3,5,6,7,8]) and worst>=-.01
            gain=all(mean[m]>=(.01 if k==0 else .005) and intervals[m,0]>0 for m in [0,4])
            row=comparisons[i]['controls'][control]
            np.testing.assert_allclose(worst,row['minimum_cohort_macro_difference'],atol=1e-14,rtol=0)
            assert row['retention_passed']==bool(keep) and row['screen_passed']==bool(keep and gain)
            flags.append(bool(keep and gain))
        assert comparisons[i]['passes_all_controls_and_geometry']==all(flags)
    write_json(STUDY/'result-audit.json',{'status':'passed','completed_utc':now(),'summary_sha256':sha256(STUDY/'summary.json'),
        'endpoint_witnesses':witnesses,'all162_contrasts_and18_control_screens_replayed':True,
        'bootstrap_max_absolute_difference':float(abs(replay-bootstrap).max()),'seconds_total':time.monotonic()-started,
        'worker_sha256':sha256(Path(__file__)),'final_test_queries_used':False})

if __name__=='__main__':
    with threadpool_limits(limits=4):run()
