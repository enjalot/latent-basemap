"""Qualified exact-context source graphs for fixed parent-derived windows."""
import os
from pathlib import Path
import time
import numpy as np
import torch
from common import H, guard, now, read, write, sha
from profiles import nearest
from gpu import Lease


def run():
    out=Path(os.environ['TRANSFER_OUT']);tick=time.monotonic();intent=read(H/'seam-study-intent-v1.json');write(out/'intent.json',intent)
    records=[];torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    for name in intent['panels']:
        x=np.array(np.load(H/'training-panels-v1'/name/'vectors.f32.npy',mmap_mode='r')[:65536],np.float32)
        for d in [2,3]:
            key=f'{name}-{d}d';parent=H/'parent-maps-v2'/key
            while not (parent/'parent-ready.json').exists():
                guard()
                if (H/'parent-maps-v2/terminal.json').exists():assert read(H/'parent-maps-v2/terminal.json')['status']=='complete'
                write(out/'progress.json',{'status':'waiting_for_parent','utc':now(),'case':key});time.sleep(5)
            root=out/key;root.mkdir();local=[]
            with Lease('hierarchy-transfer-local-graphs') as lease:
                torch.cuda.set_per_process_memory_fraction(.8)
                for w in range(16):
                    folder=root/f'w{w:02d}';folder.mkdir();ids=np.load(parent/f'window{w:02d}-ids.i32.npy')
                    nn,cos,qualified=nearest(x[ids],30,lease,folder)
                    np.save(folder/'neighbors.i32.npy',nn);np.save(folder/'cosine.f64.npy',cos)
                    r={'status':'complete','utc':now(),'case':key,'window':w,'rows':len(ids),
                        'parent_ready_sha256':sha(parent/'parent-ready.json'),
                        'window_ids_sha256':sha(parent/f'window{w:02d}-ids.i32.npy'),
                        'qualification':qualified,'files':{p.name:sha(p) for p in folder.glob('*.npy')}}
                    write(folder/'complete.json',r);local.append(r)
            result={'status':'complete','utc':now(),'case':key,'windows':local};write(root/'complete.json',result);records.append(result)
            write(out/'progress.json',{'status':'local_graphs','utc':now(),'completed_cases':len(records),'total_cases':16})
            print({'completed':key},flush=True)
    write(out/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,'cases':records,'quality_scored':False})


if __name__=='__main__':run()
