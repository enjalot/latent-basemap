"""Fourfold support search on unchanged evaluation identities and source truth."""
import os
from pathlib import Path
import time
import numpy as np
import torch
from common import H,guard,now,read,write,sha
from gpu import Lease
from source_search import support_neighbors


def run():
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);intent=read(H/'large-source-search-intent-v1.json');write(out/'intent.json',intent)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;records=[]
    for name in intent['panels']:
        roles=H/'evaluation-panels-v1'/name;old=H/'source-search-v1'/name
        receipt=read(old/'complete.json');assert sha(roles/'complete.json')==receipt['role_receipt_sha256']
        folder=out/name;folder.mkdir();start=time.monotonic()
        for filename in ['reference-vectors.f32.npy','query-vectors.f32.npy']:
            assert sha(roles/filename)==read(roles/'complete.json')['files'][filename]
        support=np.load(H/'training-panels-v1'/name/'vectors.f32.npy');assert len(support)==262144
        vectors=np.concatenate([np.load(roles/'reference-vectors.f32.npy'),np.load(roles/'query-vectors.f32.npy')])
        with Lease('hierarchy-transfer-large-support-search') as lease:
            torch.cuda.set_per_process_memory_fraction(.8);nn,cos,qualification=support_neighbors(support,vectors,lease,folder)
        np.save(folder/'nearest-support.i32.npy',nn);np.save(folder/'support-cosine.f64.npy',cos)
        for filename in ['truth-indices.i32.npy','truth-weights.f64.npy','truth-indptr.i64.npy']:
            assert sha(old/filename)==receipt['files'][filename];os.link(old/filename,folder/filename)
        r={'status':'complete','utc':now(),'name':name,'reference_rows':262144,'query_rows':2048,'training_rows':262144,
            'neighbor_qualification':qualification,'unchanged_truth_receipt_sha256':sha(old/'complete.json'),
            'role_receipt_sha256':sha(roles/'complete.json'),'training_receipt_sha256':sha(H/'training-panels-v1'/name/'complete.json'),
            'files':{p.name:sha(p) for p in folder.glob('*.npy')},'seconds':time.monotonic()-start,
            'scope':'Same262Kreference/2048querytarget, larger262Ksupport. This doesnotincreasecorpusreferencepopulation.'}
        write(folder/'complete.json',r);records.append(r);write(out/'progress.json',{'status':'large_support_neighbors','utc':now(),'completed':len(records),'total':len(intent['panels'])})
        print({'completed':name,'seconds':r['seconds']},flush=True)
    write(out/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,'panels':records,'map_quality_scored':False})


if __name__=='__main__':run()
