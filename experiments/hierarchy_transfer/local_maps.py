"""Local fitting and fixed seam/whole/random repair arms, before unseen scoring."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from scipy.sparse import load_npz
from threadpoolctl import threadpool_limits
from common import H,guard,read,write,sha,now
from layout import graph_from_neighbors,fit,similarity
from seam_math import operators,repair,fixture


def one(name,d,out):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):return inner(name,d,Path(out))


def inner(name,d,out):
    tick=time.monotonic();key=f'{name}-{d}d';graphs=H/'local-graphs-v2'/key;source=H/'parent-maps-v2'/key
    while not (graphs/'complete.json').exists():
        guard()
        if (H/'local-graphs-v2/terminal.json').exists():assert read(H/'local-graphs-v2/terminal.json')['status']=='complete'
        time.sleep(5)
    folder=out/key;folder.mkdir();parent=np.load(source/'parent100.f32.npy');owner=np.load(source/'owner.i16.npy')
    stitched=parent.astype(np.float64);seen=np.zeros(len(parent),np.uint8);records=[]
    for w in range(16):
        guard();graphdir=graphs/f'w{w:02d}';receipt=read(graphdir/'complete.json')
        ids=np.load(source/f'window{w:02d}-ids.i32.npy');core=np.load(source/f'window{w:02d}-core.i32.npy')
        assert sha(source/f'window{w:02d}-ids.i32.npy')==receipt['window_ids_sha256']
        for name0,digest in receipt['files'].items():assert sha(graphdir/name0)==digest
        nn=np.load(graphdir/'neighbors.i32.npy');cos=np.load(graphdir/'cosine.f64.npy')
        graph,_,_=graph_from_neighbors(nn,cos,202610181440+d*100+w)
        initial=parent[ids].astype(np.float64);initial-=initial.mean(0);initial=(initial/np.max(np.abs(initial))*10).astype(np.float32)
        raw,fr=fit(initial,graph,100,202610181440+d*100+w)
        aligned,transform=similarity(raw,parent[ids]);np.testing.assert_array_equal(ids[:len(core)],core)
        stitched[core]=aligned[:len(core)];seen[core]+=1
        np.save(folder/f'w{w:02d}-raw.f32.npy',raw);np.save(folder/f'w{w:02d}-aligned.f64.npy',aligned)
        records.append({'window':w,'fit':fr,'alignment':transform,'core_rows':len(core),
            'graph_receipt_sha256':sha(graphdir/'complete.json')})
    assert np.all(seen==1) and np.isfinite(stitched).all();np.save(folder/'stitched.f64.npy',stitched)
    globalgraph=load_npz(source/'graph.npz');matrices,metadata=operators(globalgraph,owner,202610181450+d)
    corrections={}
    for mode,matrix in matrices.items():
        for strength in [.25,1.,4.]:
            guard();proposed,receipt=repair(parent,stitched,matrix,strength);label=f'{mode}-{strength:g}'
            np.save(folder/f'{label}.f64.npy',proposed);corrections[label]=receipt
    receipt={'status':'complete','utc':now(),'name':name,'dimension':d,'rows':len(parent),'fits':records,
        'seam_geometry':metadata,'repairs':corrections,'seconds':time.monotonic()-tick,
        'total_local_row_epochs':sum(r['fit']['row_epochs'] for r in records),
        'total_parent_plus_local_row_epochs':100*len(parent)+sum(r['fit']['row_epochs'] for r in records),
        'files':{p.name:sha(p) for p in folder.glob('*.npy')},'heldout_used':False,
        'scope':'Training-only candidates; objective decrease is not evidence of fidelity improvement.'}
    assert receipt['total_parent_plus_local_row_epochs']==250*len(parent)
    write(folder/'complete.json',receipt);return receipt


def run():
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);intent=read(H/'seam-study-intent-v1.json');write(out/'intent.json',intent)
    qualified=fixture();write(out/'math-canary.json',qualified)
    records=[]
    with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn')) as pool:
        pending=[pool.submit(one,name,d,str(out)) for name in intent['panels'] for d in [2,3]]
        for future in as_completed(pending):
            r=future.result();records.append(r);write(out/'progress.json',{'status':'local_and_seam_fits','utc':now(),'completed':len(records),'total':16})
            print({'completed':r['name'],'dimension':r['dimension'],'seconds_including_dependency_wait':r['seconds']},flush=True)
    write(out/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,'cases':records,'math_canary':qualified,'quality_scored':False})


if __name__=='__main__':run()
