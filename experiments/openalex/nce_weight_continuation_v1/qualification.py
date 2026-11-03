"""Actual full-input restoration, first-update parity, paired draws and CUDA timing."""
import argparse
import gc
import importlib.util
import mmap
import signal
from threadpoolctl import threadpool_limits
from common import *
from safe_gpu_lease import WaitingGpuLease


def run(phase):
    started = time.monotonic()
    qualify()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '0'
    assert phase in ['initial', 'resume']
    if phase == 'resume':
        old = read(Q/'initial-complete.json')
        path = Path(f'/proc/{old["pid"]}/stat')
        assert not path.exists() or path.read_text().rsplit(')',1)[1].split()[19] != old['start_ticks']
    with WaitingGpuLease('openalex-nce-weight-qualification-'+phase, ROOT,
                         read(Q/'window.json')['deadline_timestamp'], Q/'gpu-waits.jsonl') as lease:
        import torch
        from state import State, digest, cpu_copy
        from rebind import rebind, scientific_digest
        from schedule import qualify_schedule
        spec = importlib.util.spec_from_file_location('qualified_parent_state', PARENT_CODE/'state.py')
        parent_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(parent_module)
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(.8)
        torch.cuda.reset_peak_memory_stats()
        schedule_check = qualify_schedule()
        stage_started = time.monotonic()

        def check():
            guard('qualification')
            lease.check()

        def load(path, dtype, chunk):
            a = np.load(path, mmap_mode='r')
            out = torch.empty(a.shape, device='cuda', dtype=dtype)
            hd = np.float16 if dtype == torch.float16 else np.int32 if dtype == torch.int32 else np.float64
            for begin in range(0, len(a), chunk):
                check()
                host = np.array(a[begin:begin+chunk], dtype=hd, copy=True)
                out[begin:begin+len(host)] = torch.from_numpy(host).cuda()
                a._mmap.madvise(mmap.MADV_DONTNEED)
            return out

        features = load(GRAPH/'anchor-vectors.f32.npy', torch.float16, 16384)
        neighbors = load(GRAPH/'neighbors.u32.npy', torch.int32, 32768)
        cdf = load(CDF, torch.float64, 32768)
        assert features.shape == (N,768) and neighbors.shape == cdf.shape == (N,300)
        resident = sum(a.numel()*a.element_size() for a in [features,neighbors,cdf])
        assert resident == 10272000000
        records, paired = {}, {}
        for case in cases():
            check()
            name = case['name']
            parent = torch.load(parent_path(case), map_location='cpu', weights_only=False)
            parent_digest = digest(parent)
            bound = binding(case)
            rebound = rebind(parent, bound)
            out = Q/name
            if phase == 'initial':
                out.mkdir()
                state = State(rebound,bound,own=True)
                assert scientific_digest(state.snapshot()) == scientific_digest(parent)
                del state
                # Parent implementation and both new schedules have identical first loss,
                # clipped model gradients, eta gradient and resulting full scientific state.
                original = parent_module.State(parent,parent['binding'],own=True)
                roles0 = original.sample(neighbors,cdf)
                first_original = original.step(features,roles0)
                original_state = scientific_digest(original.snapshot())
                original_grads = digest([p.grad for p in original.model.parameters()]+[original.eta.grad])
                roles_digest = digest(roles0)
                del original,roles0
                state = State(rebound,bound,own=True)
                roles1 = state.sample(neighbors,cdf)
                assert digest(roles1) == roles_digest
                first_new = state.step(features,roles1)
                assert first_new == first_original
                assert scientific_digest(state.snapshot()) == original_state
                assert digest([p.grad for p in state.model.parameters()]+[state.eta.grad]) == original_grads
                del state,roles1
                # The paired sampled roles do not depend on the changed weights or m.
                state = State(rebound,bound,own=True)
                role_hashes = []
                for _ in range(4):
                    sampled = state.sample(neighbors,cdf)
                    role_hashes.append(digest(sampled))
                    state.step(features,sampled)
                steps = state.verify_steps()
                full4 = digest(state.snapshot())
                if case['dimension'] in paired:
                    assert paired[case['dimension']] == role_hashes
                else:
                    paired[case['dimension']] = role_hashes
                del state,sampled
                state = State(rebound,bound,own=True)
                state.advance(features,neighbors,cdf,2,check)
                torch.save(state.snapshot(),out/'split2.pt')
                records[name] = {'status':'complete','binding':bound,
                    'full4_state_sha256':full4,'split2_sha256':sha256(out/'split2.pt'),
                    'continuous_optimizer_steps':steps,'first_loss_and_all_gradients_exact':True,
                    'first_scientific_state_exact_vs_parent':True,'initial_full_state_preserved':True,
                    'first_four_sampled_roles_sha256':role_hashes,
                    'parent_input_unchanged':digest(parent)==parent_digest}
                assert records[name]['parent_input_unchanged']
                write_json(out/'initial.json',records[name])
            else:
                prior = read(out/'initial.json')
                assert prior['binding'] == bound
                assert sha256(out/'split2.pt') == prior['split2_sha256']
                state = State(torch.load(out/'split2.pt',map_location='cpu',weights_only=False),bound,own=True)
                assert state.completed == 100002
                state.advance(features,neighbors,cdf,2,check)
                assert digest(state.snapshot()) == prior['full4_state_sha256']
                restored_steps = state.verify_steps()
                del state
                state = State(rebound,bound,own=True)
                state.advance(features,neighbors,cdf,32,check)
                torch.cuda.synchronize()
                timing = time.monotonic()
                stats = state.advance(features,neighbors,cdf,512,check)
                torch.cuda.synchronize()
                elapsed = time.monotonic()-timing
                assert state.completed == 100544
                timed_steps = state.verify_steps()
                records[name] = {'status':'passed','binding':bound,
                    'full4_vs_fresh_process_split2plus2_exact':True,
                    'restored_optimizer_counters':restored_steps,'timed_optimizer_counters':timed_steps,
                    'warmup_successful_updates':32,'timed_successful_updates':512,
                    'timed_seconds':elapsed,'seconds_per_successful_update':elapsed/512,
                    'forecast100K_seconds_without_margin':elapsed*100000/512,
                    'last_stats':stats,'parent_input_unchanged':digest(parent)==parent_digest,
                    'all_qualification_updates_discarded':True}
                assert records[name]['parent_input_unchanged']
                write_json(out/'qualification.json',records[name])
            write_json(Q/'progress.json',{'utc':now(),'phase':phase,'case':name,'completed_cases':len(records),'pid':os.getpid()})
            del state,parent,rebound
            gc.collect()
        stage_seconds = time.monotonic()-stage_started
        peak = torch.cuda.max_memory_allocated()
        lease.check(force=True)
        del features,neighbors,cdf
        gc.collect()
        torch.cuda.empty_cache()
    result = {'status':'complete','utc':now(),'phase':phase,'cases':records,
        'pid':os.getpid(),'start_ticks':Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(')',1)[1].split()[19],
        'schedule_boundary_and_intermediate_checks':schedule_check,
        'same_accepted_step_draws_between_schedules':True,'resident_tensor_bytes':resident,
        'seconds':time.monotonic()-started,'GPU_stage_seconds':stage_seconds,
        'observed_whole_device_peak_bytes':lease.peak_bytes,'torch_peak_allocated_bytes':peak,
        'contract_sha256':sha256(STUDY/'contract.json'),'production_admitted':False,
        'final_test_queries_used':False}
    write_json(Q/f'{phase}-complete.json',result)
    if phase == 'resume':
        result['forecast_four100K_seconds_50percent_plus600'] = 1.5*sum(v['forecast100K_seconds_without_margin'] for v in records.values())+600
        result['initial_complete_sha256'] = sha256(Q/'initial-complete.json')
        write_json(Q/'complete.json',result)


if __name__ == '__main__':
    def interrupt(*unused):
        raise InterruptedError('Own continuation qualification interrupted')
    signal.signal(signal.SIGTERM,interrupt)
    signal.signal(signal.SIGINT,interrupt)
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase',choices=['initial','resume'],required=True)
    with threadpool_limits(limits=2):
        run(parser.parse_args().phase)
