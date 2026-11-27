"""Check batch/thread/public-wrapper parity on actual new heldout vectors."""
import os
from pathlib import Path
import time
import numba
import numpy as np
from common import H,guard,read,write,sha,now
from projection import project,wrapper_single


def run():
    out=Path(os.environ['TRANSFER_OUT']);tick=time.monotonic();intent=read(H/'static-evaluation-intent-v1.json');write(out/'intent.json',intent)
    source=H/'source-search-v1/monet-clip512'
    while not (source/'complete.json').exists():
        guard()
        if (source.parent/'terminal.json').exists():assert read(source.parent/'terminal.json')['status']=='complete'
        time.sleep(5)
    for n,digest in intent['placement_dependencies'].items():assert sha(n)==digest
    nn=np.load(source/'nearest-support.i32.npy')[-2048:][:32];cos=np.load(source/'support-cosine.f64.npy')[-2048:][:32];records=[]
    for d in [2,3]:
        for name,path in [('parent',H/'parent-maps-v2'/f'monet-clip512-{d}d'/'parent100.f32.npy'),
                          ('seam',H/'local-maps-v2'/f'monet-clip512-{d}d'/'seam-1.f64.npy')]:
            reference=np.load(path).astype(np.float32);numba.set_num_threads(1)
            serial=project(reference,nn,cos,batch=32,parallel=False)
            chunked=project(reference,nn,cos,batch=8,parallel=False)
            numba.set_num_threads(4);parallel=project(reference,nn,cos,batch=32,parallel=True)
            np.testing.assert_array_equal(serial,chunked);np.testing.assert_array_equal(serial,parallel)
            for q in [0,15,31]:np.testing.assert_array_equal(serial[q:q+1],wrapper_single(reference,nn[q:q+1],cos[q:q+1]))
            np.save(out/f'{name}-{d}d-projection.f32.npy',serial)
            records.append({'dimension':d,'map':name,'queries':32,'batch8_vs32_bit_exact':True,
                'serial_vs4thread_parallel_bit_exact':True,'public_single_query_witnesses':3,
                'input_coordinates_sha256':sha(path)})
    write(out/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,'cases':records,
        'source_search_receipt_sha256':sha(source/'complete.json'),'quality_scored':False,
        'files':{p.name:sha(p) for p in out.glob('*.npy')}})


if __name__=='__main__':run()
