"""Four continued GPU fits, releasing milestone receipts to an independent CPU queue."""
import gc
import mmap
import signal
import traceback
from threadpoolctl import threadpool_limits
from common import *
from safe_gpu_lease import WaitingGpuLease
from projection import similarity, transform, totalcap, scalar_cap


def run():
    started = time.monotonic()
    plan = qualify()
    admission = read(STUDY/'decision.json')
    assert admission['status'] == 'admit_fixed_four_case_weight_continuation'
    assert admission['contract_sha256'] == sha256(STUDY/'contract.json')
    assert admission['window_sha256'] == sha256(STUDY/'window.json')
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '0'
    train_ids, eval_ids = roles()
    with WaitingGpuLease('openalex-nce-weight-continuation-four100K',ROOT,
                         read(STUDY/'window.json')['fit_deadline_timestamp'], STUDY/'gpu-waits.jsonl') as lease:
        import torch
        from state import State, digest
        from rebind import rebind
        from schedule import loss_m
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(.8)
        torch.cuda.reset_peak_memory_stats()
        gpu_started = time.monotonic()
        def check():
            guard('fit')
            lease.check()
        def load_array(path,dtype,chunk):
            a = np.load(path,mmap_mode='r')
            out = torch.empty(a.shape,device='cuda',dtype=dtype)
            host_dtype = np.float16 if dtype == torch.float16 else np.int32 if dtype == torch.int32 else np.float64
            for begin in range(0,len(a),chunk):
                check()
                host = np.array(a[begin:begin+chunk],dtype=host_dtype,copy=True)
                out[begin:begin+len(host)] = torch.from_numpy(host).cuda()
                a._mmap.madvise(mmap.MADV_DONTNEED)
            return out
        features = load_array(GRAPH/'anchor-vectors.f32.npy',torch.float16,16384)
        neighbors = load_array(GRAPH/'neighbors.u32.npy',torch.int32,32768)
        cdf = load_array(CDF,torch.float64,32768)
        source = np.load(ROOT/'candidate-pool/embeddings.f16.npy',mmap_mode='r')
        def infer(model, training=False):
            ids = train_ids if training else eval_ids
            result = np.empty((len(ids),model.proj_out.out_features),dtype=np.float32)
            was_training = model.training
            model.eval()
            try:
                with torch.inference_mode():
                    for begin in range(0,len(ids),16384):
                        check()
                        end = min(begin+16384,len(ids))
                        if training:
                            x = features[begin:end].float()
                        else:
                            x = np.array(source[ids[begin:end]],dtype=np.float32,copy=True)
                            x /= np.linalg.norm(x,axis=1,keepdims=True)
                            x = torch.from_numpy(x.astype(np.float16).astype(np.float32)).cuda()
                        result[begin:end] = model(x).cpu().numpy()
                        source._mmap.madvise(mmap.MADV_DONTNEED)
            finally:
                model.train(was_training)
            assert np.isfinite(result).all()
            return result
        records = {}
        for case in cases():
            check()
            case_started = time.monotonic()
            name,d = case['name'],case['dimension']
            out = STUDY/'fits'/name
            out.mkdir(parents=True,exist_ok=True)
            bound = binding(case)
            parent_file = parent_path(case)
            rolling = out/'checkpoint.pt'
            if rolling.exists():
                prior = read(out/'checkpoint.json')
                assert sha256(rolling) == prior['checkpoint_sha256']
                state = State(torch.load(rolling,map_location='cpu',weights_only=False),bound,own=True)
                assert state.completed == prior['completed_additional']
            else:
                state = State(rebind(torch.load(parent_file,map_location='cpu',weights_only=False),bound),bound,own=True)
            native_train = np.load(C/f'training-generalization-v1/native-{d}d-training.f32.npy')
            direct = np.load(C/f'density-300k-v1/maps/2m-constant-{d}d-300000/coordinates.f32.npy')
            train_seconds = 0.
            def save():
                snapshot = state.snapshot()
                steps = state.verify_steps()
                temporary = rolling.with_suffix('.tmp')
                torch.save(snapshot,temporary)
                temporary.replace(rolling)
                receipt = {'status':'complete','utc':now(),'binding':bound,
                    'completed_additional':state.completed,'optimizer_counters':steps,
                    'study_additional_updates':state.completed-100000,'noise_weight_next_update':loss_m(case['schedule'],state.completed),
                    'checkpoint_sha256':sha256(rolling),'typed_state_sha256':digest(snapshot),
                    'additional_overflows':state.overflows,'final_test_queries_used':False}
                write_json(out/'checkpoint.json',receipt)
                return receipt
            for milestone in [150000,200000]:
                milestone_dir = out/f'u{milestone:06d}'
                if (milestone_dir/'complete.json').exists():
                    continue
                while state.completed < milestone:
                    before = time.monotonic()
                    stats = state.advance(features,neighbors,cdf,min(1000,milestone-state.completed),check)
                    torch.cuda.synchronize()
                    train_seconds += time.monotonic()-before
                    entry = {'utc':now(),'case':name,'completed_additional':state.completed,
                             'training_seconds_this_process':train_seconds,'noise_weight_next_update':loss_m(case['schedule'],state.completed),**stats}
                    with (out/'training.jsonl').open('a') as f:
                        f.write(json.dumps(entry,allow_nan=False)+'\n')
                    write_json(STUDY/'fit-progress.json',entry)
                    if state.completed % 5000 == 0:
                        save()
                assert state.completed == milestone
                check()
                receipt = read(out/'checkpoint.json')
                milestone_dir.mkdir(exist_ok=False)
                os.link(rolling,milestone_dir/'checkpoint.pt')
                before_digest = digest(state.snapshot())
                raw_training, raw_eval = infer(state.model,True), infer(state.model)
                fit = similarity(raw_training,native_train)
                aligned = transform(raw_eval,fit)
                capped, active = totalcap(direct,aligned)
                rows = [0,1,271,250000,1999999,2000000,2004999]
                np.testing.assert_array_equal(capped[rows],scalar_cap(direct[rows],aligned[rows]))
                assert before_digest == digest(state.snapshot()), 'Inference changed training state'
                movement = np.linalg.norm(capped.astype(np.float64)-direct,axis=1)
                for filename,a in [('training-raw.f32.npy',raw_training),('evaluation-raw.f32.npy',raw_eval),
                                   ('coordinates.f32.npy',capped)]:
                    np.save(milestone_dir/filename,a)
                write_json(milestone_dir/'alignment.json',fit)
                complete = {**receipt,'completed_utc':now(),'case':case,'milestone':milestone,
                    'raw_projection_rule':'Native normalized-half source convention; full FP32 inference.',
                    'primary_projection_rule':'Training-only uniform similarity with reflection allowed; final native-relative cap5.',
                    'inference_preserved_all_training_state':True,'all_movement_at_most5':bool(np.all(movement<=5)),
                    'maximum_movement':float(movement.max()),'capped_rows':int(active.sum()),
                    'capped_fraction':float(active.mean()),'scalar_cap_witness_rows':rows,
                    'projection_and_training_seconds':time.monotonic()-case_started,
                    'successful_training_seconds_this_process':train_seconds,
                    'files':{p.name:sha256(p) for p in sorted(milestone_dir.iterdir()) if p.is_file()},
                    'scope':'Reused development panels; final5K sealed; no125M projection.'}
                write_json(milestone_dir/'complete.json',complete)
                del raw_training,raw_eval,aligned,capped,active,movement
            records[name] = {'status':'complete','completed_additional':state.completed,
                             'seconds':time.monotonic()-case_started,'training_seconds_this_process':train_seconds,
                             'final_receipt_sha256':sha256(out/'u200000/complete.json')}
            write_json(out/'complete.json',records[name])
            del state,native_train,direct
            gc.collect()
        peak = torch.cuda.max_memory_allocated()
        stage_seconds = time.monotonic()-gpu_started
        lease.check(force=True)
        del features,neighbors,cdf,source
        gc.collect()
        torch.cuda.empty_cache()
    write_json(STUDY/'fit-complete.json',{'status':'complete','utc':now(),'cases':records,
        'seconds':time.monotonic()-started,'GPU_stage_seconds':stage_seconds,
        'GPU_stage_includes_projection_and_CPU_serialization':True,'GPU_utilization_not_measured_by_stage_time':True,
        'observed_whole_device_peak_bytes':lease.peak_bytes,'torch_peak_allocated_bytes':peak,
        'GPU_released':True,'contract_sha256':sha256(STUDY/'contract.json'),'final_test_queries_used':False})


if __name__ == '__main__':
    def interrupt(*unused):
        raise InterruptedError('Own NCE fit interrupted; committed checkpoints retained')
    signal.signal(signal.SIGTERM,interrupt)
    signal.signal(signal.SIGINT,interrupt)
    try:
        with threadpool_limits(limits=2):
            run()
    except BaseException:
        write_json(STUDY/'fit-error.json',{'status':'incomplete','utc':now(),'traceback':traceback.format_exc(),
            'committed_checkpoints_retained':True,'final_test_queries_used':False})
        raise
