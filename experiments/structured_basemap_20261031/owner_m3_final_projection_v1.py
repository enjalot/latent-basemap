"""Original M3 final canonical maps, fixed calibration diagnostics and serving.

Consumes completed scientific fits. It does not train, select an endpoint or
score candidate quality. Authentic F0 can run before candidate fits complete.
"""
from pathlib import Path
import gc
import os
import resource
import subprocess
import sys
import time
import traceback
from .durable_common import ROOT, bind, checked, read, write


def completed(task, expected_path):
    receipt = read(ROOT/'owner-execution/jobs'/task/'receipt.json')
    if receipt['status'] != 'complete' or receipt['result']['path'] != expected_path:
        raise ValueError('Expected completed producer: '+task)
    result = read(checked(receipt['result']))
    if result['status'] != 'complete':
        raise ValueError('Producer result is incomplete: '+task)
    return result['result'], receipt['result']


def run(spec, spec_path, out, np, torch):
    from .owner_r4_assets_v1 import save_array
    from .owner_r4_truth_v1 import CanonicalRows, bundle
    from .m3_serving_v1 import load, project
    from . import m3_incumbent_v1 as incumbent
    from .m3_diagnostics_v1 import mechanism
    science = read(checked(spec['scientific']))
    adoption = read(checked(spec['production_admission']))
    if not adoption['production_authorized']:
        raise ValueError('Complete original comparison admission required')
    selected = adoption['selected_successful_updates']
    results = {}
    for item in spec['maps']:
        dataset, arm = item['dataset'], item['arm']
        key = dataset+'-'+arm
        data, source_binding = completed(**spec['evaluation_sources'][dataset])
        if data['dataset'] != dataset or data['scientific'] != spec['scientific']:
            raise ValueError('Evaluation population identity differs')
        fit, fit_binding = None, None
        if arm == 'F0':
            model_binding = science['incumbents'][dataset]['model']
            def loader():
                return incumbent.load(science['incumbents'][dataset], dataset)
            placement = incumbent.project
        else:
            fit, fit_binding = completed(**item['fit'])
            if (not fit['training_complete'] or fit['successful_updates'] != selected
                    or fit['dataset'] != dataset or fit['arm'] != arm
                    or fit['identity']['scientific'] != spec['scientific']
                    or fit['identity']['numerical_identity'] != adoption['numerical_identity']):
                raise ValueError('Original completed fit identity differs')
            model_binding = fit['exports'][str(selected)]['model']
            def loader():
                return load(model_binding, arm)
            placement = project
        folder = out/'retained'/key
        folder.mkdir()
        torch.cuda.reset_peak_memory_stats()
        t = time.monotonic()
        model = loader()
        torch.cuda.synchronize()
        load_seconds = time.monotonic()-t
        coordinates, timings = {}, {}
        for role in ('calibration', 'dev', 'fitted_A', 'reference_clean', 'train_A_1000000'):
            source = CanonicalRows(data['roles'][role]['canonical'])
            try:
                t = time.monotonic()
                y = placement(model, source)
                torch.cuda.synchronize()
                timings[role] = time.monotonic()-t
            finally:
                source.close()
            if y.shape != (data['roles'][role]['rows'], 3) or not np.isfinite(y).all():
                raise ValueError('Incomplete finite original 3D population: '+role)
            if fit is not None and role == 'train_A_1000000':
                inherited = np.load(checked(fit['exports'][str(selected)]['training_coordinates']),
                                    mmap_mode='r', allow_pickle=False)
                try:
                    if not np.array_equal(y, inherited):
                        raise AssertionError('Final model and fit canonical coordinates differ')
                finally:
                    inherited._mmap.close()
            coordinates[role] = save_array(folder/(role+'-coordinates.npy'), y)
            del y
            write(out/'progress.json', dict(map=key, completed_roles=list(coordinates),
                                            completed_maps=list(results)))
        cal = np.load(checked(data['roles']['calibration']['canonical']), allow_pickle=False)
        cy = np.load(checked(coordinates['calibration']), allow_pickle=False)
        dev = np.load(checked(data['roles']['dev']['canonical']), allow_pickle=False)
        dy = np.load(checked(coordinates['dev']), allow_pickle=False)
        cases = [
            ('singleton', cal[:1], cy[:1]),
            ('empty', cal[:0], cy[:0]),
            ('reverse64', cal[:64][::-1].copy(), cy[:64][::-1].copy()),
            ('duplicates', cal[[0, 0, 7, 7, 4095, 4095]], cy[[0, 0, 7, 7, 4095, 4095]]),
            ('mixed_roles', np.concatenate((cal[:32], dev[:32])), np.concatenate((cy[:32], dy[:32]))),
            ('cross4096', cal[4094:4099], cy[4094:4099]),
            ('inserted_prefix', np.concatenate((dev[:1], cal[:4096])), np.concatenate((dy[:1], cy[:4096]))),
            ('reverse8192', cal[::-1].copy(), cy[::-1].copy()),
        ]
        checks = {}
        t = time.monotonic()
        for label, x, expected in cases:
            actual = placement(model, x)
            error = float(np.max(np.abs(actual.astype(np.float64)-expected))) if len(x) else 0.
            checks[label] = dict(rows=len(x), exact=np.array_equal(actual, expected),
                                 maximum_absolute_error=error)
            if not checks[label]['exact']:
                raise AssertionError('Registered canonical point composition differs: '+label)
        composition_seconds = time.monotonic()-t
        diagnostics = None
        if arm != 'F0':
            t = time.monotonic()
            observed = mechanism(model, cal, np, torch)
            torch.cuda.synchronize()
            mechanism_seconds = time.monotonic()-t
            arrays = observed.pop('arrays')
            if not np.array_equal(arrays['coordinates'], cy):
                raise AssertionError('Mechanism observation changed canonical placement')
            write(folder/'mechanism-arrays.json', bundle(folder/'mechanism-arrays.npz', arrays))
            write(folder/'mechanism.json', observed)
            diagnostics = dict(seconds=mechanism_seconds, summary=bind(folder/'mechanism.json'),
                               arrays=bind(folder/'mechanism-arrays.json'), rows=8192)
            del observed, arrays
        allocated, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
        del model
        gc.collect()
        torch.cuda.empty_cache()
        t = time.monotonic()
        model = loader()
        reloaded = placement(model, cal[:64])
        if not np.array_equal(reloaded, cy[:64]):
            raise AssertionError('Exact saved-model reload differs')
        reload_seconds = time.monotonic()-t
        del model
        gc.collect()
        torch.cuda.empty_cache()
        expected = save_array(folder/'calibration32.npy', cy[:32])
        request, response = folder/'fresh-request.json', folder/'fresh-result.json'
        write(request, dict(spec=str(spec_path), dataset=dataset, arm=arm,
                            model=model_binding, expected=expected, result=str(response)))
        before = time.monotonic_ns()
        with (folder/'fresh.log').open('w') as log:
            subprocess.run([sys.executable, '-B', '-m', spec['worker_module'], '--child', str(request)],
                stdout=log, stderr=subprocess.STDOUT, check=True, timeout=90,
                pass_fds=(int(os.environ['BASEMAP_GPU_LEASE_FD']),))
        after = time.monotonic_ns()
        fresh = read(response)
        results[key] = dict(dataset=dataset, arm=arm, model=model_binding, fit=fit_binding,
            evaluation_source=source_binding, coordinates=coordinates, placement_seconds=timings,
            model_load_seconds=load_seconds, point_composition=checks,
            composition_seconds=composition_seconds, saved_reload_exact=True,
            saved_reload_seconds=reload_seconds, fit_training_coordinates_exact=fit is not None,
            mechanism=diagnostics, fresh=bind(response),
            inclusive_first_checked_seconds=(fresh['first_checked_monotonic_ns']-before)/1e9,
            entire_child_seconds=(after-before)/1e9,
            peak_allocated_bytes=allocated, peak_reserved_bytes=reserved,
            host_process_maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        write(out/'progress.json', dict(completed_maps=list(results), records=results))
        del cal, cy, dev, dy, cases, data, fit
        gc.collect()
    return dict(records=results, scientific=spec['scientific'],
        scope='Original saved final 3D maps on calibration8192/dev4096/fitted512 and both full1M references; no quality selection or fitting. Canonical composition and saved/fresh CUDA reload checked. CPU/CUDA tolerance, full scientific profiles, collisions, payload and independent scientific review remain separate consumers.',
        fresh_scope='One parent-launch-to-first-checked stored-source/PCA placement per map. OS page cache uncontrolled; compiled kernel cache inherited from parent. Not a latency distribution.')


def main(path):
    spec_path = Path(path).resolve()
    spec = read(spec_path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    start = time.monotonic()
    from .owner_m3_fast_cost_v9 import configure
    configure(out)
    try:
        from .owner_p4_worker_v1 import environment
        np, torch, guard = environment(spec)
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch._dynamo.config.recompile_limit = 64
        torch._dynamo.config.fail_on_recompile_limit_hit = True
        result = run(spec, spec_path, out, np, torch)
        write(out/'result.json', dict(status='complete', result=result,
                                      elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
                                      scientific_rejection=False, elapsed_seconds=time.monotonic()-start))
        raise


if __name__ == '__main__':
    if sys.argv[1] == '--child':
        from .owner_m3_serving_cost_v1 import child
        child(sys.argv[2])
    else:
        main(sys.argv[1])
