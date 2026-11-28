"""Qualify actual-size GPU state and timing, then fit six immutable endpoints."""
import gc
import signal
import torch
from coordinate_common import *
from coordinate_optimizer import make,labels_for,update,capture,restore,save,same
from qualify_coordinates import replay
from safe_gpu_lease import WaitingGpuLease

def binding(d):
    return {'contract_sha256':sha256(STUDY/'contract.json'),'worker_sha256':sha256(Path(__file__)),
        'optimizer_sha256':sha256(CODE/'coordinate_optimizer.py'),'native_sha256':sha256(C/'priority-code-v1/native.py'),
        'initial_coordinate_sha256':sha256(paths(d)['native']),'graph_sha256':sha256(GRAPH/'neighbors.u32.npy'),
        'dimension':d,'pair_seed':2026101795+d,'precision':'FP32','final_test_queries_used':False}

def run():
    plan=qualify();require_decision();w=window();deadline=w['fit_deadline_timestamp']
    assert predecessor_ready() and read(STUDY/'cpu-qualification.json')['status']=='passed'
    if (STUDY/'fits').exists():raise FileExistsError('Preserve coordinate fit attempt')
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    started=time.monotonic();qualifications=[];fit_records=[]
    with WaitingGpuLease('openalex-native-free-coordinates-v2', ROOT, deadline, STUDY/'gpu-admission.jsonl') as lease:
        check=lambda:(guard(deadline),lease.check())
        check();raw=np.load(GRAPH/'neighbors.u32.npy');assert raw.shape==(2000000,15)
        assert raw.min()>=0 and raw.max()<2000000
        neighbors=torch.from_numpy(raw.astype(np.int32)).cuda();del raw
        for d in [2,3]:
            check();folder=STUDY/f'cuda-checks/{d}d';folder.mkdir(parents=True,exist_ok=False)
            initial=np.load(paths(d)['native']);bind=binding(d)
            result=replay(initial,neighbors,d,folder,'cuda',32,check,bind)
            coords,opt=make(initial,'cuda');gen=torch.Generator(device='cuda');gen.manual_seed(2026101795+d)
            labels=labels_for('cuda')
            for _ in range(32):check();update(coords,opt,neighbors,gen,labels)
            torch.cuda.synchronize();clock=time.monotonic()
            for i in range(256):
                if i%32==0:check()
                update(coords,opt,neighbors,gen,labels)
            torch.cuda.synchronize();elapsed=time.monotonic()-clock
            assert int(next(iter(opt.state.values()))['step'])==288
            result.update({'timed_updates':256,'timed_seconds':elapsed,'updates_per_second':256/elapsed,
                'forecast_100K_seconds':100000*elapsed/256,'all_qualification_updates_discarded':True})
            qualifications.append(result)
            del coords,opt,gen,initial,labels;gc.collect();torch.cuda.empty_cache()
        check();forecast=sum(q['forecast_100K_seconds'] for q in qualifications)
        margin=forecast*1.5+240;remaining=deadline-time.time()
        write_json(STUDY/'cuda-qualification.json',{'status':'passed','completed_utc':now(),
            'contract_sha256':sha256(STUDY/'contract.json'),'dimensions':qualifications,
            'forecast_both100K_seconds':forecast,'forecast_with_margin_seconds':margin,
            'remaining_fit_window_seconds':remaining,'peak_device_bytes':lease.peak_bytes,
            'all_qualification_updates_discarded':True,'final_test_queries_used':False})
        if margin>=remaining:raise TimeoutError('Measured coordinate forecast exceeds fixed GPU window')
        write_json(STUDY/'fit-admission.json',{'status':'admitted_after_both_fullsize_replay_and_timing_checks',
            'admitted_utc':now(),'qualification_sha256':sha256(STUDY/'cuda-qualification.json'),
            'forecast_with_margin_seconds':margin,'final_test_queries_used':False})
        for d in [2,3]:
            check();folder=STUDY/f'fits/{d}d';folder.mkdir(parents=True,exist_ok=False)
            bind=binding(d);write_json(folder/'contract.json',bind)
            initial=np.load(paths(d)['native']);coords,opt=make(initial,'cuda')
            generator=torch.Generator(device='cuda');generator.manual_seed(2026101795+d)
            labels=labels_for('cuda');completed=0;fit_started=time.monotonic()
            while completed<100000:
                if completed%100==0:check()
                loss,norm=update(coords,opt,neighbors,generator,labels);completed+=1
                if completed%1000==0:
                    write_json(folder/'progress.json',{'status':'training','pid':os.getpid(),'dimension':d,
                        'successful_updates':completed,'target_updates':100000,'elapsed_seconds':time.monotonic()-fit_started,
                        'loss':float(loss),'gradient_norm':float(norm),'updated_utc':now()})
                if completed%5000==0:
                    check();state=capture(coords,opt,generator,completed,bind)
                    assert torch.isfinite(state['coordinates']).all()
                    assert all(int(x['step'])==completed and torch.isfinite(x['exp_avg']).all() and torch.isfinite(x['exp_avg_sq']).all()
                        for x in state['optimizer']['state'].values())
                    save(folder/'state.pt',state)
                    if completed in MILESTONES:
                        snapshot=folder/f'u{completed:07d}';snapshot.mkdir(exist_ok=False)
                        save(snapshot/'checkpoint.pt',state)
                        np.save(snapshot/'anchors.f32.npy',state['coordinates'].numpy())
                        movement=np.linalg.norm(state['coordinates'].numpy().astype(np.float64)-initial,axis=1)
                        write_json(snapshot/'complete.json',{'status':'complete','binding':bind,'completed_updates':completed,
                            'checkpoint_sha256':sha256(snapshot/'checkpoint.pt'),'coordinate_sha256':sha256(snapshot/'anchors.f32.npy'),
                            'fit_seconds':time.monotonic()-fit_started,'loss':float(loss),'gradient_norm':float(norm),
                            'displacement_quantiles_50_90_99_999_max':np.quantile(movement,[.5,.9,.99,.999,1]).tolist(),
                            'qualification_sha256':sha256(STUDY/'cuda-qualification.json'),'completed_utc':now(),
                            'final_test_queries_used':False})
                        del movement
                    del state
            record={'status':'complete','dimension':d,'successful_updates':completed,'fit_seconds':time.monotonic()-fit_started,
                'snapshots':{str(n):sha256(folder/f'u{n:07d}/complete.json') for n in MILESTONES},'final_test_queries_used':False}
            write_json(folder/'terminal.json',record);fit_records.append(record)
            del coords,opt,generator,labels,initial;gc.collect();torch.cuda.empty_cache()
        check();del neighbors;torch.cuda.synchronize()
        peak=lease.peak_bytes
    write_json(STUDY/'fits/terminal.json',{'status':'complete','completed_utc':now(),'dimensions':fit_records,
        'qualification_sha256':sha256(STUDY/'cuda-qualification.json'),'total_seconds':time.monotonic()-started,
        'peak_device_bytes':peak,'GPU_released':True,'final_test_queries_used':False})

if __name__=='__main__':
    def stop(*unused):raise InterruptedError('Native free-coordinate fit interrupted')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    run()
