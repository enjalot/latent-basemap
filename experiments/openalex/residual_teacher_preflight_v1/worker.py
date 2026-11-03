"""Two bounded 2,000-update regression pilots; no development map scoring."""
import gc
import mmap
import signal
from threadpoolctl import threadpool_limits
from common import *
from safe_gpu_lease import WaitingGpuLease
from totalcap import totalcap

def run():
    started=time.monotonic();plan=qualify()
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
    fit=np.load(STUDY/'fit-ids.u32.npy');held=np.load(STUDY/'heldout-ids.u32.npy');mon=np.load(STUDY/'monitor-fit-ids.u32.npy')
    witness=np.load(STUDY/'witness-ids.u32.npy')
    assert np.intersect1d(fit,held).size==0 and len(fit)+len(held)==N
    vectors=np.load(GRAPH/'anchor-vectors.f32.npy',mmap_mode='r');assert vectors.shape==(N,768)
    records={}
    with WaitingGpuLease('openalex-residual-teacher-preflight',ROOT,read(STUDY/'window.json')['deadline_timestamp'],STUDY/'gpu-waits.jsonl') as lease:
        import torch
        from model import fresh,step,save_state,load_state,equal,predict
        torch.set_num_threads(2);torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        gpu_start=time.monotonic();torch.cuda.reset_peak_memory_stats()
        features=torch.tensor(np.asarray(vectors),device='cuda',dtype=torch.float32)
        vectors._mmap.madvise(mmap.MADV_DONTNEED)
        fit_gpu=torch.as_tensor(fit.astype(np.int64),device='cuda')
        held_gpu=torch.as_tensor(held.astype(np.int64),device='cuda');mon_gpu=torch.as_tensor(mon.astype(np.int64),device='cuda')
        witness_gpu=torch.as_tensor(witness.astype(np.int64),device='cuda')
        for d in [2,3]:
            guard();lease.check(force=True);out=STUDY/f'{d}d';out.mkdir()
            native=np.load(teacher_paths(d)['native']);target=np.load(STUDY/f'target-delta-{d}d.f32.npy')
            targets=torch.tensor(target,device='cuda');checks=time.monotonic()
            model,opt,rng=fresh(d)
            np.testing.assert_array_equal(predict(model,features,witness_gpu[:32]),np.zeros((32,d),np.float32))
            for _ in range(4):step(model,opt,rng,features,targets,fit_gpu)
            save_state(out/'canary-continuous.pt',model,opt,rng,4)
            del model,opt,rng;gc.collect()
            model,opt,rng=fresh(d)
            for _ in range(2):step(model,opt,rng,features,targets,fit_gpu)
            save_state(out/'canary-split.pt',model,opt,rng,2)
            del model,opt,rng;gc.collect()
            model,opt,rng,count=load_state(out/'canary-split.pt',d);assert count==2
            for _ in range(2):step(model,opt,rng,features,targets,fit_gpu)
            save_state(out/'canary-restored.pt',model,opt,rng,4)
            equal(torch.load(out/'canary-continuous.pt',weights_only=False,map_location='cpu'),
                torch.load(out/'canary-restored.pt',weights_only=False,map_location='cpu'))
            a=predict(model,features,witness_gpu[:128],128);b=predict(model,features,witness_gpu[:128],17)
            np.testing.assert_allclose(a,b,atol=1e-6,rtol=1e-5)
            qualification={'status':'passed','zero_output_identity':True,'actual_input_continuous4_vs2_disk2_state_exact':True,
                'same_process_disk_reload_only':True,'fresh_process_training_restart_not_claimed':True,
                'FP32_inference_batch_max_error':float(abs(a-b).max()),'qualification_updates_discarded':True,
                'seconds':time.monotonic()-checks,'torch_version':torch.__version__,'cuda_version':torch.version.cuda}
            write_json(out/'qualification.json',qualification)
            del model,opt,rng;gc.collect();model,opt,rng=fresh(d)
            curve=[];fit_start=time.monotonic()
            for update in range(1,2001):
                loss,norm=step(model,opt,rng,features,targets,fit_gpu)
                if update%50==0:
                    guard();lease.check();write_json(STUDY/'progress.json',{'status':'regression_preflight','utc':now(),'dimension':d,
                        'actual_successful_updates':update,'target_updates':2000,'loss':loss,'gradient_norm_before_clip':norm,
                        'elapsed_seconds':time.monotonic()-fit_start,'pid':os.getpid()})
                if update in [250,1000,2000]:
                    guard();tick=time.monotonic();metric={}
                    for label,ids,ids_gpu in [('fit_monitor',mon,mon_gpu),('heldout',held,held_gpu)]:
                        pred=predict(model,features,ids_gpu)
                        actual,_=totalcap(native[ids],(native[ids].astype(np.float64)+pred).astype(np.float32))
                        delta=actual.astype(np.float64)-native[ids]
                        squared=(delta-target[ids].astype(np.float64))**2
                        metric[label]={'MSE':float(squared.mean()),'per_dimension_MSE':squared.mean(axis=0).tolist(),
                            'raw_MSE':float(((pred.astype(np.float64)-target[ids])**2).mean())}
                        np.save(out/f'{label}-predicted-delta-{update}.f32.npy',pred)
                    curve.append({'updates':update,**metric,'prediction_seconds':time.monotonic()-tick,'seconds_since_start':time.monotonic()-fit_start})
                    write_json(out/'learning-curve.json',curve)
            save_state(out/'checkpoint-2000.pt',model,opt,rng,2000)
            witness_pred=predict(model,features,witness_gpu)
            np.save(out/'witness-predicted-delta.f32.npy',witness_pred)
            torch.cuda.synchronize();elapsed=time.monotonic()-fit_start
            baseline=read(STUDY/f'baseline-{d}d.json')
            ratio=curve[-1]['heldout']['MSE']/baseline['constant_fit_mean_heldout_MSE']
            records[str(d)]={'status':'complete','dimension':d,'updates':2000,'curve':curve,
                'seconds_including_monitor_inference':elapsed,'relative_to_fit_mean_heldout_MSE':ratio,
                'at_least10percent_MSE_improvement_over_constant':bool(ratio<=.9),
                'forecast10000_updates_seconds_50percent_plus300':elapsed*5*1.5+300,
                'qualification':qualification,'files':{p.name:sha256(p) for p in out.iterdir()},
                'heldout_roles':'Held out from regression only; these rows participated in the fixed teacher layout.',
                'development_or_final_queries_used':False,'no_map_quality_claim':True}
            write_json(out/'complete.json',records[str(d)])
            del model,opt,rng,targets,target,native;gc.collect();torch.cuda.empty_cache()
        lease.check(force=True);gpu_seconds=time.monotonic()-gpu_start
        peak=torch.cuda.max_memory_allocated()
        del features,fit_gpu,held_gpu,mon_gpu,witness_gpu;gc.collect();torch.cuda.empty_cache()
    guard();write_json(STUDY/'complete.json',{'status':'complete','completed_utc':now(),'contract_sha256':sha256(STUDY/'contract.json'),
        'dimensions':records,'seconds':time.monotonic()-started,'GPU_stage_seconds':gpu_seconds,
        'GPU_stage_includes_CPU_checks_and_monitoring':True,'observed_whole_device_peak_bytes':lease.peak_bytes,
        'torch_peak_allocated_bytes':peak,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'GPU_released':True,'development_map_fit_admitted':False,'final_test_queries_used':False})

if __name__=='__main__':
    def interrupt(*unused):raise InterruptedError('Own residual teacher pilot interrupted')
    signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
    with threadpool_limits(limits=2):run()
