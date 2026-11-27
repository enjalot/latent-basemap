"""Cold CPU model replay before new-query placement or scoring."""
import sys
from replication_common import *
sys.path.insert(0,'/home/enjalot/code/latent-basemap')
sys.path.insert(0,str(C/'priority-code-v1'))
import native
import torch
from threadpoolctl import threadpool_limits

def run():
    started=time.monotonic();plan=qualify();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    query=np.load(S/'query-vectors.f32.npy').astype(np.float16).astype(np.float32)
    witness=np.load(S/'reference-witness-vectors.f32.npy').astype(np.float16).astype(np.float32)
    results={}
    for d in [2,3]:
        guard(True);path=C/f'dose/constant-{d}d/u0300000/model.pt'
        assert sha(path)==plan['input_sha256'][str(path)]
        model=native.make_model(d,device='cpu').eval()
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'])
        with torch.inference_mode():observed=model(torch.from_numpy(witness)).numpy()
        prior=np.load(parent_map(d,'native'),mmap_mode='r')[:4096]
        np.testing.assert_array_equal(observed.view(np.uint32),prior.view(np.uint32))
        points=np.empty((5000,d),np.float32)
        for a in range(0,5000,4096):
            b=min(a+4096,5000);batch=np.zeros((4096,768),np.float32);batch[:b-a]=query[a:b]
            with torch.inference_mode():points[a:b]=model(torch.from_numpy(batch)).numpy()[:b-a]
        assert np.isfinite(points).all()
        np.save(S/f'native-{d}d.f32.npy',points)
        np.save(S/f'witness-native-{d}d.f32.npy',observed[:32])
        results[str(d)]={'native4096_reference_replay_bit_exact':True,'fresh_queries':5000,
            'coordinate_sha256':sha(S/f'native-{d}d.f32.npy'),'model_sha256':sha(path)}
    write(S/'native-complete.json',{'status':'passed','utc':now(),'dimensions':results,
        'seconds':time.monotonic()-started,'GPU_used':False,'quality_computed':False,'final_test_queries_used':False})

if __name__=='__main__':
    with threadpool_limits(limits=4):run()
