"""Fixed128 local windows per dimension; reuse four exactly bound preflight fits."""
import gc
import mmap
from threadpoolctl import threadpool_limits
from window_common import *
sys.path.insert(0,str(VENDOR))
sys.path.insert(0,str(C/'local-window-preflight-code-v2'))
import umap
from local_math import fit_window


def run():
    started=time.monotonic();plan=qualify();limits=window()
    assert Path(umap.__file__).resolve().parent==VENDOR/'umap'
    guard(limits['fit_deadline_timestamp'],12)
    assert read(GRAPH/'terminal.json')['status']=='complete'
    assert read(PREFLIGHT/'terminal.json')['status']=='complete'
    assert read(PREFLIGHT/'complete.json')['sampled_graph_gate_passed']
    measured=read(PREFLIGHT/'complete.json')['forecast_with50percent_and600seconds']
    assert time.time()+measured<limits['fit_deadline_timestamp'],'Measured fixed fit family does not fit remaining window'
    write_json(STUDY/'fit-admission.json',{'status':'admitted_after_supplied_graph_preflight_and_measured_timing',
        'utc':now(),'forecast_seconds_with_margins':measured,'fit_deadline_timestamp':limits['fit_deadline_timestamp'],
        'reuse_four_exact_qualified_windows':True,'no_development_quality_used':True,'final_test_queries_used':False})
    output=STUDY/'fits';output.mkdir()
    vectors=np.load(C/'large-tsne-2m-v1/graph/anchor-vectors.f32.npy',mmap_mode='r')
    receipts={}
    for d in [2,3]:
        guard(limits['fit_deadline_timestamp'],12)
        folder=output/f'{d}d';folder.mkdir()
        windows=np.load(COVERAGE/f'windows-{d}d.u32.npy')
        centers=np.load(COVERAGE/f'centers-{d}d.f64.npy')
        native=np.asarray(np.load(paths(d)['native']),dtype=np.float64)
        owner=np.full(len(native),-1,dtype=np.int16);best=np.full(len(native),np.inf)
        for k,ids in enumerate(windows):
            delta=native[ids]-centers[k]
            squared=np.einsum('ij,ij->i',delta,delta)
            replace=squared<best[ids];owner[ids[replace]]=k;best[ids[replace]]=squared[replace]
        np.save(folder/'owner.i16.npy',owner)
        stitched=native.copy();per_window=[];fit_start=time.monotonic()
        for k,ids in enumerate(windows):
            guard(limits['fit_deadline_timestamp'],12)
            key=f'{d}d-c{k:03d}';graph=GRAPH/'graphs'/key
            graph_receipt=read(graph/'complete.json')
            for name,digest in graph_receipt['files'].items():checked(graph/name,digest)
            np.testing.assert_array_equal(ids,np.load(graph/'anchor_indices.u32.npy'))
            target=folder/'windows'/f'c{k:03d}';target.mkdir(parents=True)
            if k in [0,64]:
                prior=PREFLIGHT/key;previous=read(prior/'complete.json')
                checked(prior/'complete.json',plan['input_sha256'][str(prior/'complete.json')])
                assert previous['precomputed_graph_receipt_sha256']==sha256(graph/'complete.json')
                assert previous['n_epochs']==200 and previous['cpu_threads']==4 and previous['seed']==k
                for name in ['local.f32.npy','aligned.f64.npy']:
                    checked(prior/name,previous['files'][name]);os.link(prior/name,target/name)
                local=np.load(target/'local.f32.npy');aligned=np.load(target/'aligned.f64.npy')
                transform=previous['alignment'];bandwidth=previous['alignment_bandwidth']
                fit_seconds=previous['fit_seconds'];reused=True
            else:
                features=np.array(vectors[ids],dtype=np.float32)
                precomputed=(np.load(graph/'knn-indices.i32.npy'),np.load(graph/'knn-distances.f32.npy'))
                local,aligned,transform,model,fit_seconds,bandwidth=fit_window(features,native[ids],centers[k],k,precomputed)
                np.testing.assert_array_equal(model._knn_indices,precomputed[0])
                np.testing.assert_array_equal(model._knn_dists,precomputed[1])
                np.save(target/'local.f32.npy',local);np.save(target/'aligned.f64.npy',aligned)
                del features,precomputed,model;reused=False
            assert aligned.shape==(47059,d) and np.isfinite(aligned).all()
            selected=owner[ids]==k;stitched[ids[selected]]=aligned[selected]
            record={'status':'complete','completed_utc':now(),'dimension':d,'center_id':k,'epochs':200,
                'fit_seconds':fit_seconds,'preflight_fit_reused':reused,
                'preflight_receipt_sha256':sha256(PREFLIGHT/key/'complete.json') if reused else None,
                'graph_receipt_sha256':sha256(graph/'complete.json'),'alignment':transform,'alignment_bandwidth':bandwidth,
                'assigned_rows':int(selected.sum()),'contract_sha256':sha256(STUDY/'contract.json'),
                'files':{p.name:sha256(p) for p in target.iterdir()},'final_test_queries_used':False}
            write_json(target/'complete.json',record);per_window.append(record)
            write_json(folder/'progress.json',{'status':'fitting_windows','utc':now(),'pid':os.getpid(),
                'completed_windows':k+1,'total_windows':128,'elapsed_seconds':time.monotonic()-fit_start})
            del local,aligned;vectors._mmap.madvise(mmap.MADV_DONTNEED);gc.collect()
        np.testing.assert_array_equal(stitched[owner<0],native[owner<0])
        assert np.isfinite(stitched).all() and sum(r['assigned_rows'] for r in per_window)==np.count_nonzero(owner>=0)
        np.save(folder/'stitched.f64.npy',stitched)
        record={'status':'complete','completed_utc':now(),'dimension':d,'training_anchors':2000000,
            'windows':128,'epochs_per_window':200,'reused_preflight_windows':2,
            'covered_anchors':int(np.count_nonzero(owner>=0)),'uncovered_unchanged':True,
            'stitched_sha256':sha256(folder/'stitched.f64.npy'),'owner_sha256':sha256(folder/'owner.i16.npy'),
            'fit_seconds_including_reused':sum(r['fit_seconds'] for r in per_window),
            'new_fit_seconds':sum(r['fit_seconds'] for r in per_window if not r['preflight_fit_reused']),
            'elapsed_seconds_this_dimension':time.monotonic()-fit_start,'contract_sha256':sha256(STUDY/'contract.json'),
            'window_receipts':{str(k):sha256(folder/'windows'/f'c{k:03d}'/'complete.json') for k in range(128)},
            'final_test_queries_used':False}
        write_json(folder/'complete.json',record);receipts[str(d)]=record
        del native,owner,best,stitched,windows;gc.collect()
    guard(limits['fit_deadline_timestamp'],12)
    write_json(output/'terminal.json',{'status':'complete','completed_utc':now(),'dimensions':receipts,
        'seconds':time.monotonic()-started,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'GPU_used':False,'final_test_queries_used':False})


if __name__=='__main__':
    with threadpool_limits(limits=4):run()
