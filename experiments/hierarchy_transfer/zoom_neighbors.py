"""Fixed source-majority routing and qualified per-view insertion neighbors."""
import os
from pathlib import Path
import time
import numpy as np
import torch
from common import H,guard,now,read,write,sha
from gpu import Lease
from source_search import support_neighbors


def run():
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);intent=read(H/'zoom-neighbors-intent-v1.json');write(out/'intent.json',intent)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;records=[]
    for name in intent['panels']:
        roles=H/'evaluation-panels-v1'/name;search=H/'source-search-v1'/name
        source=read(search/'complete.json');assert sha(roles/'complete.json')==source['role_receipt_sha256']
        support=np.load(H/'training-panels-v1'/name/'vectors.f32.npy',mmap_mode='r')[:65536]
        vectors=np.concatenate([np.load(roles/'reference-vectors.f32.npy'),np.load(roles/'query-vectors.f32.npy')])
        global_nn=np.load(search/'nearest-support.i32.npy')[:,:15]
        assert sha(search/'nearest-support.i32.npy')==source['files']['nearest-support.i32.npy']
        for d in [2,3]:
            key=f'{name}-{d}d';folder=out/key;folder.mkdir();parent=H/'parent-maps-v2'/key
            owner=np.load(parent/'owner.i16.npy');labels=owner[global_nn]
            counts=np.column_stack([(labels==w).sum(1) for w in range(16)]);route=np.argmax(counts,axis=1).astype(np.uint8)
            np.save(folder/'route.u8.npy',route);local=[]
            with Lease('hierarchy-transfer-zoom-neighbors') as lease:
                torch.cuda.set_per_process_memory_fraction(.8)
                for w in range(16):
                    root=folder/f'w{w:02d}';root.mkdir();positions=np.flatnonzero(route==w).astype(np.int32)
                    ids=np.load(parent/f'window{w:02d}-ids.i32.npy');assert len(positions)>250
                    nn,cos,qualified=support_neighbors(support[ids],vectors[positions],lease,root)
                    np.save(root/'assigned-positions.i32.npy',positions);np.save(root/'nearest.i32.npy',nn);np.save(root/'cosine.f64.npy',cos)
                    r={'status':'complete','utc':now(),'window':w,'assigned_rows':len(positions),
                        'assigned_queries':int((positions>=262144).sum()),'assigned_references':int((positions<262144).sum()),
                        'qualification':qualified,'training_window_ids_sha256':sha(parent/f'window{w:02d}-ids.i32.npy'),
                        'files':{p.name:sha(p) for p in root.glob('*.npy')}}
                    write(root/'complete.json',r);local.append(r)
            r={'status':'complete','utc':now(),'name':name,'dimension':d,'windows':local,
                'source_search_receipt_sha256':sha(search/'complete.json'),
                'owner_sha256':sha(parent/'owner.i16.npy'),'route_sha256':sha(folder/'route.u8.npy'),
                'scope':'Source15majorityowner and deterministicfirsttie forbothreferenceandquery; omittedtruthneverremoved fromglobaldenominator.'}
            write(folder/'complete.json',r);records.append(r);write(out/'progress.json',{'status':'zoom_source_neighbors','utc':now(),'completed':len(records),'total':16})
            print({'completed':key},flush=True)
    write(out/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,'cases':records,'quality_scored':False})


if __name__=='__main__':run()
