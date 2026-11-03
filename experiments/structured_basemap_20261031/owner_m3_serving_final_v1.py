"""Saved M3 final serving tolerances and canonical-placement latency profiles."""
from pathlib import Path
import gc
import resource
import sys
import time
import traceback
import types
from .durable_common import bind, checked, read, write
from .owner_m3_final_projection_v1 import completed


def run(spec, out, np, torch):
    from .m3_serving_v1 import load, project
    from . import m3_incumbent_v1 as incumbent
    from . import m3_components_batched_v1 as reference
    from .m3_fast_qualification_v6 import features64, norm_record
    from .owner_r4_truth_v1 import bundle
    data, data_binding = completed(**spec['evaluation_source'])
    science = read(checked(spec['scientific']))
    maps = {}
    for producer in spec['projections']:
        result, binding = completed(**producer)
        for record in result['records'].values():
            if record['dataset'] == spec['dataset']:
                maps[record['arm']] = dict(record, projection_result=binding)
    if set(maps) != {'O6', 'A2', 'M256', 'F0'}:
        raise ValueError('Original four final maps required')
    cal = np.load(checked(data['roles']['calibration']['canonical']), allow_pickle=False)
    if cal.shape != (8192,768):
        raise ValueError('Original calibration8192 required')
    device = 'cuda:0' if spec['gpu'] else 'cpu'
    records = {}
    for arm in ('F0', 'O6', 'A2', 'M256'):
        record = maps[arm]
        if record['evaluation_source'] != data_binding:
            raise ValueError('Final model calibration identity differs')
        folder = out/'retained'/arm
        folder.mkdir()
        expected = np.load(checked(record['coordinates']['calibration']), allow_pickle=False)
        placement = incumbent.project if arm == 'F0' else project
        def loader():
            return (incumbent.load(science['incumbents'][spec['dataset']],spec['dataset'],device=device)
                    if arm == 'F0' else load(record['model'],arm,device=device))
        if spec['gpu']:
            torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        model = loader()
        if spec['gpu']:
            torch.cuda.synchronize()
        load_seconds = time.monotonic()-started
        started = time.monotonic()
        actual = placement(model, cal)
        first8192_seconds = time.monotonic()-started
        checks = {}
        if spec['gpu']:
            checks['saved_CUDA_exact'] = dict(passed=np.array_equal(actual,expected), rows=8192)
        else:
            x = torch.from_numpy(cal[:64].copy())
            if arm == 'F0':
                oracle = incumbent.load(science['incumbents'][spec['dataset']],spec['dataset'],device='cpu').double()
                padded = torch.zeros((4096,768), dtype=torch.float64)
                padded[:64] = x.double()
                with torch.no_grad():
                    oracle_y = oracle(padded)[:64].clone()
                del padded
            else:
                saved = torch.load(checked(record['model']), map_location='cpu', weights_only=False)
                oracle = reference.PrivateMemoryMap(arm).double().eval()
                oracle.load_state_dict(saved['model'], strict=True)
                oracle.common.features = types.MethodType(features64, oracle.common)
                with torch.no_grad(), reference.batch_checks():
                    oracle_y = oracle(x.double(), trunk_amp=False)
                del saved
            cpu, cuda = torch.from_numpy(actual[:64]), torch.from_numpy(expected[:64])
            for name, got, target in [('CPU_to_FP64_reference',cpu,oracle_y),
                                      ('saved_CUDA_to_FP64_reference',cuda,oracle_y),
                                      ('CPU_to_saved_CUDA',cpu,cuda)]:
                check = norm_record(got,target,arm+'/'+name)
                check['maximum_absolute_error'] = float((got.double()-target.double()).abs().max())
                check['maximum_row_L2_error'] = float(torch.linalg.vector_norm(got.double()-target.double(),dim=1).max())
                checks[name] = check
            write(folder/'reference-coordinates.json',bundle(folder/'reference-coordinates.npz',
                dict(canonical_input=cal[:64], CPU=actual[:64], saved_CUDA=expected[:64],
                     FP64_reference=oracle_y.numpy())))
            del oracle, oracle_y, x, cpu, cuda
            gc.collect()
        compositions = [
            ('empty',cal[:0],actual[:0]),
            ('reverse64',cal[:64][::-1].copy(),actual[:64][::-1].copy()),
            ('duplicates',cal[[0,0,7,7,4095,4095]],actual[[0,0,7,7,4095,4095]]),
            ('cross4096',cal[4094:4099],actual[4094:4099]),
            ('inserted_prefix',np.concatenate((cal[8191:8192],cal[:4096])),
                               np.concatenate((actual[8191:8192],actual[:4096]))),
        ]
        for label, values, target in compositions:
            observed = placement(model,values)
            checks['composition_'+label] = dict(passed=np.array_equal(observed,target),rows=len(values),
                maximum_absolute_error=float(np.max(np.abs(observed.astype(np.float64)-target))) if len(values) else 0.)
        singleton = np.empty(32,np.float64)
        singletons_exact = True
        for row in range(32):
            started = time.monotonic()
            observed = placement(model,cal[row:row+1])
            singleton[row] = time.monotonic()-started
            singletons_exact = singletons_exact and np.array_equal(observed,actual[row:row+1])
        checks['singletons'] = dict(passed=singletons_exact,rows=32)
        batch = np.empty(3,np.float64)
        batches_exact = True
        for i in range(len(batch)):
            started = time.monotonic()
            observed = placement(model,cal)
            batch[i] = time.monotonic()-started
            batches_exact = batches_exact and np.array_equal(observed,actual)
        checks['repeated_batch'] = dict(passed=batches_exact,rows=8192,repetitions=3)
        memory = dict(worker_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        if spec['gpu']:
            memory.update(torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          torch_peak_reserved_bytes=torch.cuda.max_memory_reserved())
        del model
        gc.collect()
        if spec['gpu']:
            torch.cuda.empty_cache()
        model = loader()
        reloaded = placement(model,cal[:64])
        checks['exact_saved_reload'] = dict(passed=np.array_equal(reloaded,actual[:64]),rows=64)
        del model
        gc.collect()
        if spec['gpu']:
            torch.cuda.empty_cache()
        write(folder/'timings.json',bundle(folder/'timings.npz',dict(singleton_seconds=singleton,
            batch8192_seconds=batch, singleton_calibration_positions=np.arange(32))))
        records[arm] = dict(model=record['model'], projection_result=record['projection_result'],
            calibration=data['roles']['calibration'], device=device, checks=checks,
            all_checks_passed=all(v['passed'] for v in checks.values()),
            model_load_seconds=load_seconds, first8192_seconds=first8192_seconds,
            timings=bind(folder/'timings.json'), singleton_repetitions=32,
            singleton_seconds_quantiles={str(q):float(np.quantile(singleton,q,method='linear')) for q in (.5,.95,.99,1.)},
            warmed_batch8192_repetitions=3, warmed_batch_rows_per_second=8192/float(batch.mean()),
            memory=memory, canonical_boundary='FP32 CPU-resident768D input to returned CPU FP32 3D coordinates; fixed4096 serving blocks and padding included.',
            cost_scope='Warm32 different fixed calibration singletons and3 repeated8192 batches. Includes canonical placement copies and synchronization; source/PCA, model load and compile are outside warm timing. First8192 includes initial compile/warmup and is reported separately. Saved full1M throughput and one fresh stored-source/PCA interpreter-inclusive observation remain in projection results. OS caches uncontrolled; no browser/network or encoder latency.')
        write(out/'progress.json',dict(completed_maps=list(records),records=records))
    return dict(dataset=spec['dataset'], scientific=spec['scientific'], device=device,
        records=records, all_checks_passed=all(v['all_checks_passed'] for v in records.values()),
        CPU_reference_scope=None if spec['gpu'] else dict(rows=64,
            tolerance='Existing full-model L2 bound1e-4*norm(reference)+2e-6*sqrt(elements), unchanged from m3_fast_qualification_v6. Maximum absolute/row errors also reported. CPU/CUDA forward only on these final64 calibration points; not a renewed full derivative qualification or every-input guarantee.',
            independent_oracle='CPUFP64 unchanged batched finite operator or authenticF0 neural model; same savedFP32 parameters. Candidates retain canonicalFP16 roundtrip before FP64 trunk. No tolerance tuning from final outcomes.'),
        scope='All four saved final maps on this source. Consumer completion and per-map validity findings are separate; a failed serving check does not cancel training or reject an architecture family.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    start = time.monotonic()
    from .owner_m3_fast_cost_v9 import configure
    configure(out)
    try:
        from .owner_p4_worker_v1 import environment
        np, torch, guard = environment(spec)
        torch.use_deterministic_algorithms(True,warn_only=False)
        torch._dynamo.config.recompile_limit = 64
        torch._dynamo.config.fail_on_recompile_limit_hit = True
        result = run(spec,out,np,torch)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),
            scientific_rejection=False,elapsed_seconds=time.monotonic()-start))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
