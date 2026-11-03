"""Fresh immutable R3 release, canonical placement and inclusive serving costs."""
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from .durable_common import bind, checked, read, write, PYTHON, MODULE


def child(manifest_path, destination, launch):
    entered = time.monotonic()
    manifest = read(manifest_path)
    from .owner_p4_worker_v1 import environment
    np, torch, guard = environment(dict(gpu=True, device_gib=4))
    from . import p1r3_components_v1 as model
    from .p1r3_serving_components_v1 import CompiledHadd
    from .p1_pipeline_v1 import clamp_known_import_effects
    from basemap.pumap.parametric_umap.models.mlp import ResidualBottleneckMLP
    clamp_known_import_effects()
    loading = time.monotonic()

    def load():
        root = ResidualBottleneckMLP(768, 1024, 3, num_layers=3, neck_fraction=.75).to('cuda:0')
        root.load_state_dict(torch.load(checked(manifest['files']['root']), map_location='cpu', weights_only=False)['model_state_dict'])
        encoder, router = model.Encoder().to('cuda:0'), model.Router().to('cuda:0')
        route = torch.load(checked(manifest['files']['route']), map_location='cpu', weights_only=False)
        encoder.load_state_dict(route['encoder'])
        router.load_state_dict(route['router'])
        head = CompiledHadd().to('cuda:0')
        head.load_state_dict(torch.load(checked(manifest['files']['head']), map_location='cpu', weights_only=False)['model'])
        for value in (root, encoder, router, head):
            value.eval().requires_grad_(False)
        center, basis, scale = [torch.as_tensor(np.load(checked(manifest['files'][key]), allow_pickle=False), device='cuda:0')
                                for key in ('center_fp32', 'basis_fp32', 'scale_fp32')]
        return root, encoder, router, head, center, basis, scale

    state = load()
    torch.cuda.synchronize()
    load_seconds = time.monotonic() - loading

    def project(raw, root_only=False, include_diagnostics=False):
        root, encoder, router, head, center, basis, scale = state
        results = {}
        with torch.no_grad():
            for first in range(0, len(raw), 4096):
                n = min(4096, len(raw) - first)
                x = torch.zeros((4096, 768), dtype=torch.float32, device='cuda:0')
                x[:n] = torch.as_tensor(np.array(raw[first:first + n], copy=True), device='cuda:0')
                y = root(x)
                values = dict(root=y)
                if not root_only:
                    t = (x - center) @ basis / scale
                    z = encoder(t)
                    path, logits = router.hard(z)
                    values.update(path=path, compiled=head(t, y, path))
                    if include_diagnostics:
                        values.update(t=t, code=z)
                for key, value in values.items():
                    results.setdefault(key, []).append(value[:n].cpu().numpy())
        return {key: np.concatenate(value) for key, value in results.items()}

    def compare(observed, expected, positions):
        for key, value in observed.items():
            target = expected[key][positions]
            if value.shape != target.shape or value.dtype != target.dtype or value.tobytes() != target.tobytes():
                raise AssertionError('Fresh immutable point output differs: ' + key)
            if value.dtype.kind == 'f' and not np.isfinite(value).all():
                raise FloatingPointError('Nonfinite served output: ' + key)

    cases = {}
    saved_inputs = {}
    first_checked = None
    for role in ('qualification_train', 'calibration'):
        with np.load(checked(manifest['fixtures'][role]), allow_pickle=False) as stored:
            values = {k: stored[k] for k in stored.files}
        raw = values.pop('canonical')
        n = len(raw)
        saved_inputs[role] = (raw, values)
        positions = np.arange(min(32, n))
        initial = time.monotonic()
        compare(project(raw[positions]), values, positions)
        torch.cuda.synchronize()
        if first_checked is None:
            first_checked = dict(rows=len(positions), first_projection_and_check_seconds=time.monotonic() - initial,
                parent_launch_to_first_checked_output_seconds=time.monotonic() - float(launch),
                child_entry_to_first_checked_output_seconds=time.monotonic() - entered)
        orders = {'full': np.arange(n), 'reverse_all': np.arange(n - 1, -1, -1),
                  'mixed_duplicate': np.asarray([n - 1, 0, n // 2, 0, n - 1, min(4095, n - 1)])}
        orders.update({'singleton_' + str(i): np.asarray([i]) for i in sorted({0, n - 1, n // 2, min(4095, n - 1)})})
        for label, positions in orders.items():
            compare(project(raw[positions], include_diagnostics=True), values, positions)
        cases[role] = dict(rows=n, exact_all_prefix_coordinate_path_and_PCA=True,
            cases={k: len(v) for k, v in orders.items()}, eligibility='Exact path preserves named-prefix membership against every fixed reference path; source-family eligibility is unchanged.')
    del state
    state = load()
    raw, expected = saved_inputs['calibration']
    compare(project(raw), expected, np.arange(len(raw)))
    timings = {}
    raw, expected = saved_inputs['qualification_train']
    for root_only in (True, False):
        for n in (1, 1024):
            project(raw[:n], root_only)
            samples = []
            for repeat in range(20):
                torch.cuda.synchronize()
                started = time.perf_counter()
                result = project(raw[:n], root_only)
                torch.cuda.synchronize()
                samples.append(time.perf_counter() - started)
            label = ('resident_native_root' if root_only else 'all_four_prefixes') + '-n' + str(n)
            timings[label] = dict(seconds=samples, median_seconds=float(np.median(samples)),
                p95_seconds=float(np.quantile(samples, .95)), output_logical_bytes=sum(v.nbytes for v in result.values()),
                coordinate_bytes=result['root' if root_only else 'compiled'].nbytes,
                path_bytes=0 if root_only else result['path'].nbytes)
            compare(result, expected, np.arange(n))
    write(Path(destination), dict(status='complete', release=bind(manifest_path), arm=manifest['arm'], endpoint=manifest['endpoint'],
        load_seconds=load_seconds, first_checked_output=first_checked, qualification=cases, exact_reload=True,
        timings=timings, compiled_qualified=manifest['compiled_qualified'],
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(), peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
        input_boundary='Canonical FP32 768D source embedding supplied in host memory; no normalization repeated. Includes host-to-device, fixed4096 padding, root/PCA/encoder/gates/compiled all-prefix heads and returned host arrays. Native root uses the same input boundary.',
        release_scope='Copied immutable model/PCA states only. No training graph, reference-coordinate lookup, refit or arrival quota. Qualification fixtures and expected outputs are outside the placement function. Shared code imports remain hash-bound by the queue.',
        timing_scope='Fresh interpreter, no pre-first-call warmup. Inclusive startup includes import/authentication/model/fixture loading and first32 checked outputs. Warm samples are20 repetitions after one explicit warmup; OS cache uncontrolled. No index/network/browser time.',
        elapsed_seconds=time.monotonic() - entered))


def main(path):
    from .owner_p1r3_fit_v1 import resolve_producers
    import numpy as np
    from threadpoolctl import threadpool_limits
    guard = threadpool_limits(1)
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    (out / 'scratch').mkdir(exist_ok=True)
    started = time.monotonic()
    try:
        resolve_producers(spec)
        base = read(checked(spec['base_result']))['result']
        routes = read(checked(spec['route_result']))['result']['arms'][spec['arm']]
        heads = read(checked(spec['head_result']))['result']
        if not heads.get('endpoints'):
            write(out / 'result.json', dict(status='complete', result=dict(status='undefined_original_head_prerequisite', producer=spec['head_result'], scientific_rejection=False)))
            return
        prep = read(checked(spec['pca_result']))['result']
        records = {}
        for endpoint in ('40960', '81920'):
            head = heads['endpoints'][endpoint]
            folder = out / 'retained' / ('u' + endpoint)
            release = folder / 'release'
            release.mkdir(parents=True)
            originals = dict(root=base['root'], route=routes['deployment'], head=head['compiled_deployment'],
                **{k: prep['arrays'][k] for k in ('center_fp32', 'basis_fp32', 'scale_fp32')})
            copied = {}
            for key, binding in originals.items():
                source = Path(checked(binding))
                destination = release / (key + source.suffix)
                shutil.copyfile(source, destination)
                destination.chmod(0o444)
                copied[key] = bind(destination)
                if copied[key]['sha256'] != binding['sha256']:
                    raise AssertionError('Immutable copy differs: ' + key)
            fixtures = {}
            for role in ('qualification_train', 'calibration'):
                source = base['roles'][role]
                n = source['rows']
                with_data = {'canonical': source['canonical'], 't': source['t'], 'root': source['root'],
                    'code': routes['roles'][role]['code'], 'path': routes['roles'][role]['path'],
                    'compiled': head['roles'][role]['compiled']}
                values = {}
                for key, binding in with_data.items():
                    mm = np.load(checked(binding), mmap_mode='r', allow_pickle=False)
                    values[key] = np.array(mm[:n], copy=True)
                    mm._mmap.close()
                fixture = folder / (role + '.npz')
                np.savez(fixture, **values)
                fixture.chmod(0o444)
                fixtures[role] = bind(fixture)
            manifest = release / 'release.json'
            write(manifest, dict(arm=spec['arm'], endpoint=int(endpoint), files=copied, originals=originals, fixtures=fixtures,
                compiled_qualified=head['compiled_qualified'], scientific=spec['scientific'],
                model_and_PCA_file_bytes=sum(Path(v['path']).stat().st_size for v in copied.values()),
                runtime_sources=spec['sources'], input_dimension=768, prefix_dimensions=[3, 3, 3, 3]))
            manifest.chmod(0o444)
            result = folder / 'serving.json'
            with (folder / 'child.log').open('w') as log:
                subprocess.run([PYTHON, '-B', '-m', MODULE + '.owner_p1r3_serving_v1', 'child', str(manifest), str(result), str(time.monotonic())],
                    stdout=log, stderr=subprocess.STDOUT, check=True)
            records[endpoint] = bind(result)
            write(out / 'progress.json', dict(arm=spec['arm'], completed_endpoints=list(records)))
        write(out / 'result.json', dict(status='complete', result=dict(arm=spec['arm'], endpoints=records,
            scope='Original half/final immutable compiled releases, fresh canonical qualification and full-dependency placement costs. Index/payload and whole information-union accounting remain separate consumers.'), elapsed_seconds=time.monotonic() - started))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(), scientific_rejection=False,
            elapsed_seconds=time.monotonic() - started))
        raise


if __name__ == '__main__':
    if sys.argv[1] == 'child':
        child(*sys.argv[2:])
    else:
        main(sys.argv[1])
