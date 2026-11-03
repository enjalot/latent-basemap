"""Fourfold support graph and descriptor replication on nested training rows."""
import os
from pathlib import Path
import time
import numpy as np
import torch
from common import H,guard,now,read,write,sha
from gpu import Lease
from profiles import nearest,metrics,spectrum


def run():
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);intent=read(H/'scale-profiles-intent-v1.json');write(out/'intent.json',intent)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;records=[]
    for name in intent['panels']:
        source=H/'training-panels-v1'/name;receipt=read(source/'complete.json');path=source/'vectors.f32.npy'
        assert sha(path)==receipt['files'][path.name];x=np.array(np.load(path,mmap_mode='r')[:intent['rows']],np.float32)
        folder=out/name;folder.mkdir();start=time.monotonic()
        with Lease('hierarchy-transfer-fourfold-support-graphs') as lease:
            torch.cuda.set_per_process_memory_fraction(.8);nn,cos,qualified=nearest(x,50,lease,folder)
        np.save(folder/'neighbors.i32.npy',nn);np.save(folder/'cosine.f64.npy',cos)
        features,_=metrics(x,nn,cos);spec,eigenvalues=spectrum(x);np.save(folder/'covariance-eigenvalues.f64.npy',eigenvalues)
        r={'status':'complete','utc':now(),'name':name,'rows':len(x),'dimension':x.shape[1],
            'training_receipt_sha256':sha(source/'complete.json'),'source_neighbor_qualification':qualified,
            'spectrum':spec,**features,'seconds':time.monotonic()-start,
            'files':{p.name:sha(p) for p in folder.glob('*.npy')},
            'scope':'Nested262Ktraining-onlygraph andgeometry; compare65Kprofiles at sameunderlyinguniverse, not anotherseed.'}
        write(folder/'complete.json',r);records.append(r);write(out/'progress.json',{'status':'scale_source_graphs','utc':now(),'completed':len(records),'total':len(intent['panels'])})
        print({'completed':name,'seconds':r['seconds']},flush=True)
    write(out/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,'profiles':records,'map_quality_scored':False})


if __name__=='__main__':run()
