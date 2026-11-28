"""Reproduce the frozen GPU evaluation engine before new-query placement."""
import signal,sys
from replication_common import *
sys.path.insert(0,'/home/enjalot/code/latent-basemap')
sys.path.insert(0,str(C/'code-v1'))
import native
from train import normalized
sys.path.insert(0,str(C/'support4m-graph-code-v1'))
from safe_gpu_lease import WaitingGpuLease
import torch
from threadpoolctl import threadpool_limits

def run():
    started=time.monotonic();plan=qualify();assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    query=np.load(S/'query-vectors.f32.npy').astype(np.float16).astype(np.float32)
    witness=np.load(S/'reference-witness-vectors.f32.npy').astype(np.float16).astype(np.float32)
    store=np.load(ROOT/'candidate-pool/embeddings.f16.npy',mmap_mode='r')
    original_batch=normalized(store[:16384]).astype(np.float32)
    np.testing.assert_array_equal(original_batch[:4096],witness)
    results={}
    with WaitingGpuLease('openalex-fresh-query-GPU-native-replay',ROOT,FIT_DEADLINE,S/'gpu-admission-waits.jsonl') as lease:
        torch.cuda.set_per_process_memory_fraction(.8)
        for d in [2,3]:
            guard(True);path=C/f'dose/constant-{d}d/u0300000/model.pt'
            assert sha(path)==plan['input_sha256'][str(path)]
            model=native.make_model(d).eval()
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'])
            with torch.inference_mode():observed=model(torch.from_numpy(original_batch).cuda()).cpu().numpy()
            prior=np.load(parent_map(d,'native'),mmap_mode='r')[:16384]
            np.testing.assert_array_equal(observed.view(np.uint32),prior.view(np.uint32))
            batch=np.zeros((16384,768),np.float32);batch[:5000]=query
            with torch.inference_mode():points=model(torch.from_numpy(batch).cuda()).cpu().numpy()[:5000].copy()
            assert np.isfinite(points).all()
            np.save(S/f'native-{d}d.f32.npy',points)
            np.save(S/f'witness-native-{d}d.f32.npy',observed[:32])
            results[str(d)]={'native4096_reference_replay_bit_exact':True,'all16384_original_batch_rows_bit_exact':True,
                'fresh_queries':5000,'original_batch_shape':16384,'TF32':False,
                'coordinate_sha256':sha(S/f'native-{d}d.f32.npy'),'model_sha256':sha(path)}
            lease.check(force=True)
    write(S/'native-complete.json',{'status':'passed','utc':now(),'dimensions':results,
        'seconds':time.monotonic()-started,'GPU_used':True,'peak_device_bytes':lease.peak_bytes,
        'quality_computed':False,'final_test_queries_used':False})

if __name__=='__main__':
    def stop(*unused):raise InterruptedError('GPU native replay stopped')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    with threadpool_limits(limits=4):run()
