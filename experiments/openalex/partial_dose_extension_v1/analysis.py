"""Score all four registered maps and replay the full108-contrast family."""
import sys
from partial_core import *
for folder in DEPS:sys.path.insert(0,str(folder))
from campaign_density_score import truth_arrays
from campaign_native_local_cap import BUDGETS, score
from audit_native_init_result import verify_metrics, explicit_bootstrap
from local_cap_geometry import paired_bootstrap
from totalcap import totalcap, scalar_cap

def macro_difference(candidate,control):
    return min(float(np.min(np.asarray(candidate[p][kind][f])-control[p][kind][f]))
        for p in BUDGETS for kind in ['cohort_macro','continuity_cohort_macro']
        for f in ['field','decade','type'])

def export_map(partial,shift,center,scale,d,steps,fixed_hash):
    folder=STUDY/'maps'/key(d,steps);folder.mkdir(parents=True)
    base=np.load(paths(d)['direct300K'],mmap_mode='r')
    points=np.lib.format.open_memmap(folder/'coordinates.f32.npy',mode='w+',dtype=np.float32,shape=(2005000,d))
    active_count=0;maximum=0.
    for a in range(0,len(points),16384):
        guard();b=min(a+16384,len(points))
        raw=((np.asarray(partial[a:b])+shift)/scale+center).astype(np.float32)
        points[a:b],active=totalcap(base[a:b],raw);active_count+=int(active.sum())
    points.flush()
    # Separate traversal checks every stored row from saved partial coordinates.
    for a in range(0,len(points),16384):
        guard();b=min(a+16384,len(points))
        proposal=np.add(np.divide(np.add(np.asarray(partial[a:b]),shift),scale),center).astype(np.float32)
        expected,_=totalcap(base[a:b],proposal)
        np.testing.assert_array_equal(points[a:b],expected)
        maximum=max(maximum,float(np.linalg.norm(points[a:b].astype(np.float64)-base[a:b],axis=1).max()))
    rows=[0,1,249999,1999999,2000000,2004999]
    raw=np.array([[(float(x)+float(s))/float(scale)+float(c) for x,s,c in zip(partial[i],shift,center)]
                  for i in rows],dtype=np.float32)
    np.testing.assert_array_equal(points[rows],scalar_cap(base[rows],raw))
    assert np.isfinite(points).all() and maximum<=5
    write(folder/'complete.json',{'status':'complete','utc':now(),'dimension':d,'updates':steps,
        'contract_sha256':sha(STUDY/'contract.json'),'coordinate_sha256':sha(folder/'coordinates.f32.npy'),
        'partial_state_sha256':sha(STUDY/'fits'/f'{d}d'/f'i{steps:05d}.npz'),
        'fixed_reference_sha256':fixed_hash,'all_row_export_replayed':True,'scalar_witness_rows':rows,
        'maximum_native_relative_displacement':maximum,'cap_active_rows':active_count,
        'final_test_queries_used':False})

def run_analysis(deadline):
    started=time.monotonic()
    check=lambda:guard(deadline)
    metadata=read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata],np.arange(250000,255000))
    np.testing.assert_array_equal([r['row'] for r in metadata],np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    truths={'original250k':truth_arrays(ROOT/'validation/source-truth'),
            'density2m':truth_arrays(C/'density-2m-v1/source-truth',nested=True)}
    controls,control_records,control_witnesses={},{},{}
    values,records,witnesses,geometry={},{},{},{}
    for d in [2,3]:
        for name,folder in score_paths(d).items():
            p=paths(d)[name];points=np.load(p,mmap_mode='r')
            controls[d,name],control_records[d,name],control_witnesses[f'{d}d-{name}']=verify_metrics(
                folder,points,metadata,truths,check)
            assert all(control_records[d,name][panel]['binding']['coordinate_sha256']==sha(p) for panel in BUDGETS)
        for steps in TARGETS[d]:
            name=key(d,steps);folder=STUDY/'maps'/name;p=folder/'coordinates.f32.npy'
            receipt=read(folder/'complete.json');assert sha(p)==receipt['coordinate_sha256']
            geometry[name]=receipt
            points=np.load(p,mmap_mode='r');out=STUDY/'scores'/name;out.mkdir(parents=True)
            write(STUDY/'progress.json',{'status':'scoring','utc':now(),'case':name})
            binding={'coordinate_sha256':sha(p),'map_receipt_sha256':sha(folder/'complete.json'),
                     'contract_sha256':sha(STUDY/'contract.json'),'dimension':d,'updates':steps}
            observed,_=score(points,out,binding,metadata,truths,check)
            values[name],records[name],witnesses[name]=verify_metrics(out,points,metadata,truths,check)
            np.testing.assert_array_equal(observed,values[name])
            write(out/'complete.json',{'status':'complete','utc':now(),'means':observed.mean(0).tolist(),
                                      'family_selection_pending':True,'final_test_queries_used':False})
    write(STUDY/'progress.json',{'status':'family_and_replay','utc':now()})
    names=['direct300K','support4M','priorPartial']
    delta=np.concatenate([values[key(d,s)]-controls[d,c] for d,s in CASES for c in names],axis=1)
    assert delta.shape==(5000,108)
    boot=paired_bootstrap(delta,100000,2026101842,check)
    intervals=np.quantile(boot,[.025/108,1-.025/108],axis=0).T
    independent=np.stack([values[key(d,s)][:,j]-controls[d,c][:,j]
                          for d,s in CASES for c in names for j in range(9)],axis=1)
    np.testing.assert_array_equal(delta,independent)
    replay=explicit_bootstrap(independent,100000,2026101842,check)
    np.testing.assert_allclose(boot,replay,atol=5e-14,rtol=0)
    replay_ci=np.quantile(replay,[.025/108,1-.025/108],axis=0).T
    np.testing.assert_allclose(intervals,replay_ci,atol=5e-14,rtol=0)
    comparisons=[]
    for i,(d,s) in enumerate(CASES):
        name=key(d,s);parts={}
        for ci,c in enumerate(names):
            offset=(i*3+ci)*9;diff=delta[:,offset:offset+9].mean(0);bounds=intervals[offset:offset+9]
            macro=macro_difference(records[name],control_records[d,c]);threshold=.01 if c=='direct300K' else .005
            tight=all(diff[j]>=threshold and bounds[j,0]>0 for j in [0,4])
            retention=all(diff[j]>=-.005 for j in [1,2,3,5,6,7,8]) and macro>=-.01
            idiff=independent[:,offset:offset+9].mean(0);ibounds=replay_ci[offset:offset+9]
            assert tight==bool(np.all(idiff[[0,4]]>=threshold) and np.all(ibounds[[0,4],0]>0))
            assert retention==bool(np.min(idiff[[1,2,3,5,6,7,8]])>=-.005 and macro>=-.01)
            parts[c]={'difference':diff.tolist(),'family95_intervals':bounds.tolist(),
                'minimum_recall_and_continuity_cohort_macro_difference':macro,
                'tight_gain_passed':bool(tight),'retention_passed':bool(retention),'screen_passed':bool(tight and retention)}
        comparisons.append({'key':name,'dimension':d,'updates':s,'controls':parts,
            'passes_all_three_controls_and_geometry':all(v['screen_passed'] for v in parts.values()) and
                geometry[name]['maximum_native_relative_displacement']<=5})
    np.save(STUDY/'paired-query-differences.f64.npy',delta);np.save(STUDY/'bootstrap-differences.f64.npy',boot)
    check();stored=sum(p.stat().st_size for p in STUDY.rglob('*') if p.is_file());assert stored<2*2**30
    write(STUDY/'summary.json',{'status':'complete','utc':now(),'contract_sha256':sha(STUDY/'contract.json'),
        'metrics':read(INTENT)['metrics'],'means':{k:v.mean(0).tolist() for k,v in values.items()},
        'parent_means':{f'{d}d-{c}':v.mean(0).tolist() for (d,c),v in controls.items()},
        'comparisons':comparisons,'family_size':108,'bootstrap_draws':100000,'bootstrap_seed':2026101842,
        'geometry':geometry,'analysis_seconds':time.monotonic()-started,'stored_bytes_before_summary':stored,
        'paired_sha256':sha(STUDY/'paired-query-differences.f64.npy'),
        'bootstrap_sha256':sha(STUDY/'bootstrap-differences.f64.npy'),
        'scope':'Adaptive follow-up on reused development queries; no fresh confirmation.',
        'final_test_queries_used':False,'GPU_used':False})
    write(STUDY/'result-audit.json',{'status':'passed','utc':now(),'summary_sha256':sha(STUDY/'summary.json'),
        'all108_contrasts_and12_control_screens_replayed':True,'all_row_export_replayed':True,
        'bootstrap_max_absolute_difference':float(np.max(abs(boot-replay))),
        'metric_witnesses':witnesses,'parent_metric_witnesses':control_witnesses,
        'final_test_queries_used':False})
