"""Actual two-level endpoints with unchanged global truth denominators."""
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H,guard,now,read,write,sha
from projection import project
from score_math import map_recall,audit,BUDGETS


def wait_case(path,root_terminal):
    while not path.exists():
        guard()
        if root_terminal.exists():assert read(root_terminal)['status']=='complete'
        time.sleep(5)


def case(name,d,out):
    tick=time.monotonic();key=f'{name}-{d}d';neighbors=H/'zoom-neighbors-v1'/key
    wait_case(neighbors/'complete.json',neighbors.parent/'terminal.json')
    receipt=read(neighbors/'complete.json');folder=out/key;folder.mkdir()
    route=np.load(neighbors/'route.u8.npy');assert sha(neighbors/'route.u8.npy')==receipt['route_sha256']
    source=H/'source-search-v1'/name;off=np.load(source/'truth-indptr.i64.npy');truth=np.load(source/'truth-indices.i32.npy');mass=np.load(source/'truth-weights.f64.npy')
    nref=262144;nq=2048;fine=np.empty((nq,2),np.float64);coverage=np.empty(nq,np.float64);seen=np.zeros(nq,np.uint8)
    views=np.empty((nref+nq,d),np.float32);records=[];projection_seconds=0.;score_seconds=0.
    for w in range(16):
        guard();part=neighbors/f'w{w:02d}';nr=read(part/'complete.json')
        for filename,digest in nr['files'].items():assert sha(part/filename)==digest
        positions=np.load(part/'assigned-positions.i32.npy');nn=np.load(part/'nearest.i32.npy');cos=np.load(part/'cosine.f64.npy')
        localpath=H/'local-maps-v2'/key/f'w{w:02d}-raw.f32.npy';local=np.load(localpath)
        t=time.monotonic();placed=project(local,nn,cos,batch=256,parallel=True);projection_seconds+=time.monotonic()-t;views[positions]=placed
        localrefs=positions[positions<nref];qids=positions[positions>=nref]-nref;count=len(localrefs);assert count>250 and np.all(positions[:count]==localrefs)
        inverse=np.full(nref,-1,np.int32);inverse[localrefs]=np.arange(count)
        ip=[0];ids=[];weights=[]
        for q in qids:
            lo,hi=off[q:q+2];mapped=inverse[truth[lo:hi]];keep=mapped>=0
            ids.append(mapped[keep]);weights.append(mass[lo:hi][keep]);ip.append(ip[-1]+int(keep.sum()))
            coverage[q]=float(mass[lo:hi][keep].sum()/15)
        if len(qids):
            t=time.monotonic();ip=np.asarray(ip,np.int64);ids=np.concatenate(ids);weights=np.concatenate(weights)
            scores,diag=map_recall(placed[:count],placed[count:],ip,ids,weights,workers=2,budgets=[15,250])
            witness=audit(placed[:count],placed[count:],ip,ids,weights,scores,count=min(8,len(qids)),budgets=[15,250])
            assert np.all(scores<=coverage[qids,None]+1e-13);fine[qids]=scores;seen[qids]+=1
            score_seconds+=time.monotonic()-t
        else:diag=[];witness={'no_queries':True}
        records.append({'window':w,'references':count,'queries':len(qids),'map_witness':witness,
            'tie_diagnostics':diag,'local_fit_coordinates_sha256':sha(localpath),
            'neighbor_receipt_sha256':sha(part/'complete.json')})
        write(folder/'progress.json',{'status':'fine_view_projection','utc':now(),'windows_complete':w+1,'total':16})
    assert np.all(seen==1)
    np.save(folder/'per-view-raw.f32.npy',views);np.save(folder/'fine-recall.f64.npy',fine);np.save(folder/'source-route-coverage.f64.npy',coverage)
    write(folder/'fine-ready.json',{'status':'complete','utc':now(),'projection_seconds':projection_seconds,'score_seconds':score_seconds,
        'mean_route_coverage':float(coverage.mean()),'fine_means':fine.mean(0).tolist(),'windows':records})
    static=H/'static-evaluation-v2'/key
    while True:
        guard();p=static/'case-progress.json'
        if p.exists() and all(c in read(p)['cases'] for c in ['parent100','whole250']):break
        terminal=static.parent/'terminal.json'
        if terminal.exists():assert read(terminal)['status']=='complete'
        write(folder/'progress.json',{'status':'waiting_for_coarse_and_matched_control','utc':now()});time.sleep(5)
    parent=np.load(static/'parent100-recall.f64.npy');flat=np.load(static/'whole250-recall.f64.npy')
    policies={'fine15':np.column_stack([fine[:,0],parent[:,1:]]),'fine15_250':np.column_stack([fine,parent[:,2:]])}
    for name0,scores in policies.items():np.save(folder/f'{name0}-recall.f64.npy',scores)
    r={'status':'complete','utc':now(),'name':name,'dimension':d,'budgets':BUDGETS,'rows':{'queries':nq,'references':nref},
        'means':{'parent100':parent.mean(0).tolist(),'whole250':flat.mean(0).tolist(),**{n:s.mean(0).tolist() for n,s in policies.items()}},
        'fine_means':fine.mean(0).tolist(),'mean_source_route_coverage':float(coverage.mean()),
        'policy_nonmonotone_query_fraction':{n:float(np.any(np.diff(s,axis=1)<-1e-13,axis=1).mean()) for n,s in policies.items()},
        'windows':records,'projection_seconds':projection_seconds,'score_seconds':score_seconds,
        'seconds_including_wait':time.monotonic()-tick,'coordinate_payload_bytes_if_all_levels_loaded':2*(nref+nq)*d*4,
        'extra_assignment_bytes':len(route),'up_to_query_placements':2,'total_training_row_epochs':250*65536,
        'source_search_receipt_sha256':sha(source/'complete.json'),'zoom_neighbor_receipt_sha256':sha(neighbors/'complete.json'),
        'control_score_bindings':{str(static/f'{c}-recall.f64.npy'):sha(static/f'{c}-recall.f64.npy') for c in ['parent100','whole250']},
        'files':{p.name:sha(p) for p in folder.glob('*.npy')},
        'scope':'Switchingviews, not a staticmap or necessarily nestedranking; omittedtruth remains in denominator. Preliminarymean comparisons; fixed inference remains.'}
    write(folder/'complete.json',r);return r


def run():
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);intent=read(H/'zoom-evaluation-intent-v1.json');write(out/'intent.json',intent)
    numba.set_num_threads(2);records=[]
    with threadpool_limits(limits=2):
        for name in intent['panels']:
            for d in [2,3]:
                r=case(name,d,out);records.append(r);write(out/'progress.json',{'status':'two_level_comparisons','utc':now(),'completed':len(records),'total':16})
                print({'completed':name,'dimension':d},flush=True)
    write(out/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,'cases':records,'inference_pending':True})


if __name__=='__main__':run()
