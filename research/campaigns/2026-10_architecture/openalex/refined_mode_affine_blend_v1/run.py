"""Build and evaluate the six registered blends, then replay all comparisons."""
import signal
import traceback
from threadpoolctl import threadpool_limits
from blend_common import *


def run():
    started=time.monotonic()
    assert not (STUDY/'summary.json').exists()
    assert not (STUDY/'window.json').exists()
    write_json(STUDY/'window.json',{'utc':now(),'deadline_timestamp':min(time.time()+900,1792283067),
        'active_elapsed_cap_seconds':900,'GPU_used':False})
    plan=qualify()
    metadata=read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata],np.arange(250000,255000))
    np.testing.assert_array_equal([r['row'] for r in metadata],np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    truths={'original250k':truth_arrays(ROOT/'validation/source-truth'),
            'density2m':truth_arrays(C/'density-2m-v1/source-truth',nested=True)}
    controls,control_records,control_witnesses={},{},{}
    values,records,witnesses,geometry={},{},{},{}
    for d in [2,3]:
        maps={n:np.load(p,mmap_mode='r') for n,p in paths(d).items()}
        for n,points in maps.items():
            guard()
            assert np.all(np.linalg.norm(points.astype(np.float64)-maps['direct300K'],axis=1)<=5)
            controls[d,n],control_records[d,n],control_witnesses[f'{d}d-{n}']=verify_metrics(
                score_paths(d)[n],points,metadata,truths,guard)
            for panel in BUDGETS:
                assert control_records[d,n][panel]['binding']['coordinate_sha256']==sha256(paths(d)[n])
        for alpha in [.05,.1,.2]:
            name=key(d,alpha)
            write_json(STUDY/'progress.json',{'status':'building','utc':now(),'case':name})
            folder=STUDY/'maps'/name;folder.mkdir(parents=True)
            path=folder/'coordinates.f32.npy'
            points=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(2005000,d))
            active_count=0;max_move=0.
            for begin in range(0,len(points),16384):
                guard();end=min(begin+16384,len(points))
                points[begin:end],active=blend(maps['direct300K'][begin:end],maps['support4M'][begin:end],
                                              maps['mode2M'][begin:end],alpha)
                active_count+=int(active.sum())
            points.flush()
            # Separate pass replays every stored row; scalar witnesses independently check arithmetic.
            for begin in range(0,len(points),16384):
                guard();end=min(begin+16384,len(points))
                a=maps['support4M'][begin:end].astype(np.float64)
                m=maps['mode2M'][begin:end].astype(np.float64)
                proposal=np.add(a,np.multiply(alpha,np.subtract(m,a))).astype(np.float32)
                expected,_=totalcap(maps['direct300K'][begin:end],proposal)
                np.testing.assert_array_equal(points[begin:end],expected)
                max_move=max(max_move,float(np.linalg.norm(points[begin:end].astype(np.float64)-
                                                          maps['direct300K'][begin:end],axis=1).max()))
            rows=sorted(set([0,1,250000,1999999,2000000,2004999]+
                np.random.default_rng(2026101837+d).choice(len(points),16,replace=False).tolist()))
            np.testing.assert_array_equal(points[rows],scalar_blend(maps['direct300K'][rows],
                maps['support4M'][rows],maps['mode2M'][rows],alpha))
            assert max_move<=5 and np.isfinite(points).all()
            receipt={'status':'complete','dimension':d,'alpha':alpha,'contract_sha256':sha256(STUDY/'contract.json'),
                'coordinate_sha256':sha256(path),'all_rows_replayed':True,'scalar_witness_rows':rows,
                'max_total_displacement':max_move,'cap_active_rows':active_count,
                'parent_sha256':{n:sha256(p) for n,p in paths(d).items()},'final_test_queries_used':False}
            write_json(folder/'complete.json',receipt);geometry[name]=receipt
            write_json(STUDY/'progress.json',{'status':'scoring','utc':now(),'case':name})
            out=STUDY/'scores'/name;out.mkdir(parents=True)
            binding={'coordinate_sha256':sha256(path),'map_receipt_sha256':sha256(folder/'complete.json'),
                'contract_sha256':sha256(STUDY/'contract.json'),'dimension':d,'alpha':alpha}
            observed,_=score(points,out,binding,metadata,truths,guard)
            values[name],records[name],witnesses[name]=verify_metrics(out,points,metadata,truths,guard)
            np.testing.assert_array_equal(observed,values[name])
            print(json.dumps({'case':name,'means':values[name].mean(0).tolist()}),flush=True)
            del points
    write_json(STUDY/'progress.json',{'status':'paired_family_and_independent_replay','utc':now()})
    delta=np.concatenate([values[key(d,a)]-controls[d,c] for d,a in CASES for c in CONTROLS],axis=1)
    assert delta.shape==(5000,108)
    boot=paired_bootstrap(delta,100000,2026101836,guard)
    intervals=np.quantile(boot,[.025/108,1-.025/108],axis=0).T
    independent=np.stack([values[key(d,a)][:,j]-controls[d,c][:,j]
        for d,a in CASES for c in CONTROLS for j in range(9)],axis=1)
    np.testing.assert_array_equal(independent,delta)
    replay=explicit_bootstrap(independent,100000,2026101836,guard)
    np.testing.assert_allclose(boot,replay,atol=5e-14,rtol=0)
    replay_ci=np.quantile(replay,[.025/108,1-.025/108],axis=0).T
    np.testing.assert_allclose(intervals,replay_ci,atol=5e-14,rtol=0)
    comparisons=[]
    for i,(d,a) in enumerate(CASES):
        name=key(d,a);parts={}
        for ci,c in enumerate(CONTROLS):
            offset=(i*2+ci)*9
            diff=delta[:,offset:offset+9].mean(0);bounds=intervals[offset:offset+9]
            macro=macro_difference(records[name],control_records[d,c])
            threshold=.01 if c=='direct300K' else .005
            tight=all(diff[j]>=threshold and bounds[j,0]>0 for j in [0,4])
            retention=all(diff[j]>=-.005 for j in [1,2,3,5,6,7,8]) and macro>=-.01
            idiff=independent[:,offset:offset+9].mean(0);ibounds=replay_ci[offset:offset+9]
            assert tight==bool(np.all(idiff[[0,4]]>=threshold) and np.all(ibounds[[0,4],0]>0))
            assert retention==bool(np.min(idiff[[1,2,3,5,6,7,8]])>=-.005 and macro>=-.01)
            parts[c]={'difference':diff.tolist(),'family95_intervals':bounds.tolist(),
                'minimum_recall_and_continuity_cohort_macro_difference':macro,
                'tight_gain_passed':bool(tight),'retention_passed':bool(retention),
                'screen_passed':bool(tight and retention)}
        comparisons.append({'key':name,'dimension':d,'alpha':a,'controls':parts,
            'passes_both_controls_and_geometry':all(p['screen_passed'] for p in parts.values()) and
                                               geometry[name]['max_total_displacement']<=5})
    np.save(STUDY/'paired-query-differences.f64.npy',delta)
    np.save(STUDY/'bootstrap-differences.f64.npy',boot)
    guard()
    stored=sum(p.stat().st_size for p in STUDY.rglob('*') if p.is_file())
    assert stored<.5*2**30
    write_json(STUDY/'summary.json',{'status':'complete','utc':now(),'contract_sha256':sha256(STUDY/'contract.json'),
        'metrics':METRICS,'family_size':108,'bootstrap_draws':100000,'bootstrap_seed':2026101836,
        'means':{k:v.mean(0).tolist() for k,v in values.items()},
        'parent_means':{f'{d}d-{c}':v.mean(0).tolist() for (d,c),v in controls.items()},
        'comparisons':comparisons,'geometry':geometry,'seconds':time.monotonic()-started,
        'stored_bytes_before_summary':stored,'paired_sha256':sha256(STUDY/'paired-query-differences.f64.npy'),
        'bootstrap_sha256':sha256(STUDY/'bootstrap-differences.f64.npy'),
        'scope':'Adaptive six-candidate test on reused development queries; no fresh confirmation.',
        'final_test_queries_used':False,'GPU_used':False,'new_training_or_NN_lookup':False})
    write_json(STUDY/'result-audit.json',{'status':'passed','utc':now(),'summary_sha256':sha256(STUDY/'summary.json'),
        'all108_contrasts_and12_control_screens_replayed':True,'all_row_geometry_replayed':True,
        'bootstrap_max_absolute_difference':float(np.max(abs(boot-replay))),
        'metric_witnesses':witnesses,'parent_metric_witnesses':control_witnesses,
        'maximum_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'final_test_queries_used':False})


if __name__=='__main__':
    def interrupted(*unused):
        raise InterruptedError('Own CPU blend study interrupted; preserve partial outputs')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        with threadpool_limits(limits=4):
            run()
        write_json(STUDY/'terminal.json',{'status':'complete','utc':now(),
            'summary_sha256':sha256(STUDY/'summary.json'),'audit_sha256':sha256(STUDY/'result-audit.json'),
            'final_test_queries_used':False})
    except BaseException:
        write_json(STUDY/'terminal.json',{'status':'incomplete','utc':now(),'traceback':traceback.format_exc(),
            'partial_outputs_retained':True,'final_test_queries_used':False})
        raise
