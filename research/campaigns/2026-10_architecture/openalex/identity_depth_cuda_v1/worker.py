"""Full-input depth canaries, fresh-process restoration and four measured CUDA timings."""
import argparse
import gc
import mmap
import signal
from threadpoolctl import threadpool_limits
from common import *
from safe_gpu_lease import WaitingGpuLease


def run(phase):
    started = time.monotonic()
    plan = qualify()
    assert phase in ['initial', 'resume'] and os.environ['CUDA_VISIBLE_DEVICES'] == '0'
    assert not (STUDY / f'{phase}-complete.json').exists()
    if phase == 'resume':
        initial = read(STUDY / 'initial-complete.json')
        assert initial['status'] == 'complete'
        old_pid = initial['worker_pid']
        old_stat = Path(f'/proc/{old_pid}/stat')
        assert not old_stat.exists() or old_stat.read_text().rsplit(')', 1)[1].split()[19] != initial['worker_start_ticks']
    records = {}
    with WaitingGpuLease(f'openalex-identity-depth-{phase}', ROOT,
                         read(STUDY / 'window.json')['deadline_timestamp'], STUDY / 'gpu-waits.jsonl') as lease:
        import torch
        from state import State, digest
        from identity_checks import check_identity
        from objective import nce_loss
        from math_oracle import oracle
        from affinity_positive_sampler import rank_from_uniform
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(.8)
        torch.cuda.reset_peak_memory_stats()
        gpu_started = time.monotonic()
        def check():
            guard()
            lease.check()
        def load_array(path, dtype, chunk):
            array = np.load(path, mmap_mode='r')
            result = torch.empty(array.shape, device='cuda', dtype=dtype)
            for begin in range(0, len(array), chunk):
                check()
                end = min(begin + chunk, len(array))
                host_dtype = np.float16 if dtype == torch.float16 else np.int32 if dtype == torch.int32 else np.float64
                host = np.array(array[begin:end], dtype=host_dtype, copy=True)
                if dtype == torch.float16:
                    assert np.isfinite(host).all()
                result[begin:end] = torch.from_numpy(host).cuda()
                array._mmap.madvise(mmap.MADV_DONTNEED)
            del array, host
            return result
        features = load_array(GRAPH / 'anchor-vectors.f32.npy', torch.float16, 16384)
        neighbors = load_array(GRAPH / 'neighbors.u32.npy', torch.int32, 32768)
        cdf = load_array(CDF, torch.float64, 32768)
        assert features.shape == (N, 768) and neighbors.shape == cdf.shape == (N, 300)
        resident_bytes = sum(v.numel() * v.element_size() for v in [features, neighbors, cdf])
        assert resident_bytes == plan['expected_resident_tensor_bytes']
        # Independent scalar inverse CDF on actual CUDA-selected rows, with edge uniforms.
        rng = torch.Generator(device='cuda').manual_seed(2026101829)
        rows = torch.randint(N, (128,), generator=rng, device='cuda')
        u = torch.rand(128, generator=rng, dtype=torch.float64, device='cuda')
        u[0] = 0
        u[1] = torch.nextafter(torch.ones((), dtype=torch.float64, device='cuda'), torch.zeros((), dtype=torch.float64, device='cuda'))
        ranks = rank_from_uniform(cdf[rows], u, 300, True)
        cpu = cdf[rows].cpu().numpy()
        uu = u.cpu().numpy()
        expected = np.array([np.searchsorted(row, min(value * row[-1], np.nextafter(row[-1], 0)), side='right')
                             for row, value in zip(cpu, uu)])
        np.testing.assert_array_equal(expected, ranks.cpu().numpy())
        sampler_qualification = {'status': 'passed', 'actual_CUDA_rows': 128, 'independent_scalar_CDF_ranks_exact': True}
        del rng, rows, u, ranks, cpu, uu, expected
        parents = {}
        for case in cases():
            check()
            d = case['dimension']
            if d not in parents:
                parents.clear()
                parent_path = C / f'dose/constant-{d}d/u0300000/checkpoint.pt'
                receipt = read(parent_path.parent / 'complete.json')
                assert receipt['torch_version'] == torch.__version__ and receipt['cuda_version'] == torch.version.cuda
                parents[d] = torch.load(parent_path, weights_only=False, map_location='cpu')
            parent = parents[d]
            parent_hash = digest(parent)
            out = STUDY / case['name']
            bound = binding(case)
            if phase == 'initial':
                out.mkdir()
                state = State(parent, bound)
                identity = check_identity(state, parent, features, case, check)
                # FP32 coordinates from the actual parent/model inputs, then independent CPU loss oracle.
                with torch.no_grad():
                    point = state.model(features[:64].float()).detach()
                nh, nt = torch.arange(32, 48, device='cuda'), torch.arange(40, 56, device='cuda')
                xyz = point.clone().requires_grad_(True)
                eta = state.eta.detach().clone().requires_grad_(True)
                loss = nce_loss(xyz[:16], xyz[16:32], xyz[32:48], xyz[40:56], nh, nt, N, eta, case['kernel'], case['m'])
                gradients = torch.autograd.grad(loss, [xyz, eta])
                cpu_point = point.double().cpu().requires_grad_(True)
                cpu_eta = eta.detach().double().cpu().requires_grad_(True)
                reference_loss = nce_loss(cpu_point[:16], cpu_point[16:32], cpu_point[32:48], cpu_point[40:56],
                                         nh.cpu(), nt.cpu(), N, cpu_eta, case['kernel'], case['m'])
                reference_gradients = torch.autograd.grad(reference_loss, [cpu_point, cpu_eta])
                scalar = oracle(cpu_point[:16].detach().numpy(), cpu_point[16:32].detach().numpy(),
                    cpu_point[32:48].detach().numpy(), cpu_point[40:56].detach().numpy(),
                    nh.cpu().numpy(), nt.cpu().numpy(), N, float(cpu_eta.detach()), case['kernel'], case['m'])
                assert abs(float(reference_loss.detach()) - scalar) < 1e-12
                assert abs(float(loss.detach()) - scalar) < 5e-6 * max(1, abs(scalar))
                errors = []
                for actual, expected in zip(gradients, reference_gradients):
                    torch.testing.assert_close(actual.double().cpu(), expected, atol=2e-6, rtol=5e-4)
                    errors.append(float((actual.double().cpu() - expected).abs().max()))
                numerical = {'status': 'passed', 'CUDA_FP32_vs_independent_scalar_loss_error': abs(float(loss.detach()) - scalar),
                    'CPU_FP64_scalar_loss_error': abs(float(reference_loss.detach()) - scalar),
                    'CUDA_FP32_vs_CPU_FP64_coordinate_and_normalizer_gradient_max_errors': errors}
                del xyz, eta, point, cpu_point, cpu_eta, loss, reference_loss, gradients, reference_gradients, nh, nt
                state.advance(features, neighbors, cdf, 4, check)
                steps = state.verify_steps()
                expected_digest = digest(state.snapshot())
                del state
                gc.collect()
                state = State(parent, bound)
                state.advance(features, neighbors, cdf, 2, check)
                state.verify_steps()
                torch.save(state.snapshot(), out / 'split2.pt')
                records[case['name']] = {'status': 'complete', 'binding': bound,
                    'continuous4_typed_state_sha256': expected_digest,
                    'split2_checkpoint_sha256': sha256(out / 'split2.pt'), 'continuous_steps': steps,
                    'numerical_qualification': numerical, 'identity_qualification': identity, 'caller_parent_state_unchanged': digest(parent) == parent_hash,
                    'restart_qualification_pending': True}
                assert records[case['name']]['caller_parent_state_unchanged']
                write_json(out / 'initial.json', records[case['name']])
            else:
                receipt = read(out / 'initial.json')
                assert receipt['binding'] == bound
                assert sha256(out / 'split2.pt') == receipt['split2_checkpoint_sha256']
                state = State(torch.load(out / 'split2.pt', weights_only=False, map_location='cpu'), bound, own=True)
                assert state.completed == 2
                state.advance(features, neighbors, cdf, 2, check)
                steps = state.verify_steps()
                restored_digest = digest(state.snapshot())
                assert restored_digest == receipt['continuous4_typed_state_sha256'], 'Fresh-process state mismatch'
                del state
                gc.collect()
                state = State(parent, bound)
                state.advance(features, neighbors, cdf, 32, check)
                torch.cuda.synchronize()
                before = time.monotonic()
                last = state.advance(features, neighbors, cdf, 256, check)
                torch.cuda.synchronize()
                seconds = time.monotonic() - before
                assert state.completed == 288
                timed_steps = state.verify_steps()
                records[case['name']] = {'status': 'passed', 'binding': bound,
                    'fresh_process_continuous4_vs2_disk2_typed_state_exact': True,
                    'restored_state_sha256': restored_digest, 'restored_steps': steps,
                    'caller_parent_state_unchanged': digest(parent) == parent_hash,
                    'warmup_successful_updates': 32, 'timed_successful_updates': 256,
                    'timed_seconds': seconds, 'seconds_per_successful_update': seconds / 256,
                    'forecast100K_seconds_without_margin': seconds * 100000 / 256,
                    'last_stats': last, 'timed_optimizer_steps': timed_steps,
                    'total_preflight_overflow_retries': state.overflows, 'all_updates_discarded': True}
                assert records[case['name']]['caller_parent_state_unchanged']
                write_json(out / 'qualification.json', records[case['name']])
            write_json(STUDY / 'progress.json', {'status': phase, 'utc': now(), 'pid': os.getpid(),
                'case': case['name'], 'completed_cases': len(records), 'total_cases': 4})
            del state
            gc.collect()
            lease.check(force=True)
        lease.check(force=True)
        stage_seconds = time.monotonic() - gpu_started
        peak = torch.cuda.max_memory_allocated()
        del features, neighbors, cdf, parents
        gc.collect()
        torch.cuda.empty_cache()
    guard()
    result = {'status': 'complete', 'completed_utc': now(), 'phase': phase,
        'contract_sha256': sha256(STUDY / 'contract.json'), 'cases': records,
        'worker_pid': os.getpid(), 'worker_start_ticks': Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(')', 1)[1].split()[19],
        'sampler_qualification': sampler_qualification, 'resident_tensor_bytes': resident_bytes,
        'seconds': time.monotonic() - started, 'GPU_stage_seconds': stage_seconds,
        'GPU_stage_includes_CPU_checks_and_monitoring': True, 'observed_whole_device_peak_bytes': lease.peak_bytes,
        'torch_peak_allocated_bytes': peak, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'GPU_released': True, 'production_fit_admitted': False, 'final_test_queries_used': False}
    write_json(STUDY / f'{phase}-complete.json', result)
    if phase == 'resume':
        result['forecast_four100K_fits_seconds_50percent_plus600'] = 1.5 * sum(row['forecast100K_seconds_without_margin'] for row in records.values()) + 600
        result['prior_phase_sha256'] = sha256(STUDY / 'initial-complete.json')
        write_json(STUDY / 'complete.json', result)


if __name__ == '__main__':
    def interrupt(*unused):
        raise InterruptedError('Own CUDA qualification interrupted')
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['initial', 'resume'], required=True)
    with threadpool_limits(limits=2):
        run(parser.parse_args().phase)
