"""Original R3 canonical source, route and both head graphs on frozen roles."""
from pathlib import Path
import gc
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def array(binding, np, mmap=None):
    return np.load(checked(binding), mmap_mode=mmap, allow_pickle=False)


def exact(left, right, np):
    return left.shape == right.shape and left.dtype == right.dtype and left.tobytes() == right.tobytes()


def saved_map(path, value, np):
    value.flush()
    result = dict(**bind(path), shape=list(value.shape), dtype=str(value.dtype), logical_bytes=value.nbytes)
    value._mmap.close()
    return result


def base(spec, out, np, torch):
    from .owner_r4_assets_v1 import save_array
    from .sources import Source
    from .p1_pipeline_v1 import clamp_known_import_effects
    from basemap.pumap.parametric_umap.models.mlp import ResidualBottleneckMLP
    science = read(checked(spec['scientific']))
    cached = read(checked(science['source']['canonical_cache']))['result']
    prep = read(checked(spec['pca_result']))['result']
    cost = read(checked(spec['cost_result']))['result']
    center, basis, scale = [torch.as_tensor(array(prep['arrays'][k], np), device='cuda:0')
                            for k in ('center_fp32', 'basis_fp32', 'scale_fp32')]
    root = ResidualBottleneckMLP(768, 1024, 3, num_layers=3, neck_fraction=.75).to('cuda:0')
    clamp_known_import_effects()
    root.load_state_dict(torch.load(checked(science['source']['root']['model']), map_location='cpu', weights_only=False)['model_state_dict'])
    root.eval().requires_grad_(False)
    if sum(p.numel() for p in root.parameters()) != 3546371:
        raise ValueError('Original native 3D parent constructor required')
    roles = {}
    train = dict(cached['roles']['train_A_1000000'])
    train.update(canonical=cached['canonical']['train_A_1000000'], **cost['canonical_source'])
    roles['train_A_1000000'] = train
    definitions = [('reference_clean', 1000000), ('dev', 2048), ('fitted_A', 512), ('qualification_train', 4097), ('calibration', 128)]
    source = None
    checks = {}
    try:
        for role, n in definitions:
            folder = out / 'retained' / role
            folder.mkdir()
            source_role = 'train_A_1000000' if role == 'qualification_train' else role
            if role == 'calibration':
                source = Source('openalex')
                clamp_known_import_effects()
                raw = source.role(role, n)
                components = array(science['source']['identity']['components'], np, 'r')
                ids = save_array(folder / 'ids.npy', np.asarray(raw.ids, np.int64))
                families = save_array(folder / 'families.npy', np.asarray(components[raw.rows], np.int64))
                components._mmap.close()
                canonical = save_array(folder / 'canonical.npy', np.ascontiguousarray(raw[:]))
                raw = array(canonical, np, 'r')
            else:
                canonical = cached['canonical'][source_role]
                raw = array(canonical, np, 'r')
                ids, families = [cached['roles'][source_role][k] for k in ('ids', 'families')]
                if role == 'qualification_train':
                    ids = save_array(folder / 'ids.npy', array(ids, np)[:n])
                    families = save_array(folder / 'families.npy', array(families, np)[:n])
            paths = {key: folder / (key + '.npy') for key in ('t', 'root')}
            outputs = {key: np.lib.format.open_memmap(paths[key], mode='w+', dtype=np.float32,
                       shape=(n, width)) for key, width in [('t', 64), ('root', 3)]}
            with torch.no_grad():
                for first in range(0, n, 4096):
                    count = min(4096, n - first)
                    x = torch.zeros((4096, 768), device='cuda:0')
                    x[:count] = torch.as_tensor(np.array(raw[first:first + count], copy=True), device='cuda:0')
                    outputs['t'][first:first + count] = ((x - center) @ basis / scale)[:count].cpu().numpy()
                    outputs['root'][first:first + count] = root(x)[:count].cpu().numpy()
            entry = dict(rows=n, ids=ids, families=families, canonical=canonical,
                         canonical_prefix_rows=n, **{k: saved_map(paths[k], v, np) for k, v in outputs.items()})
            if role == 'qualification_train':
                for key in ('t', 'root'):
                    original = array(cost['canonical_source'][key], np, 'r')
                    checks[key + '_training4097_exact'] = exact(array(entry[key], np), np.asarray(original[:n]), np)
                    original._mmap.close()
                    if not checks[key + '_training4097_exact']:
                        raise AssertionError('Frozen training source/root export differs')
            roles[role] = entry
            raw._mmap.close()
            write(out / 'progress.json', dict(completed_roles=list(roles)))
    finally:
        if source is not None:
            source.close()
    return dict(roles=roles, checks=checks, scientific=spec['scientific'], pca=spec['pca_result'],
                root=science['source']['root']['model'], training_source=cost['canonical_source'],
                scope='Original fixed4096 CUDA FP32 PCA64 and inherited root3D. Reuses only parameter-independent canonical training caches from cost work; no pilot learned state. Original full reference1M/dev2048/fitted512 and declared train4097/cal128 qualification roles. No quality outcomes or protected roles.')


def evaluate_chunks(project, t, root, paths, np, torch):
    result = {}
    with torch.no_grad():
        for first in range(0, len(t), 4096):
            count = min(4096, len(t) - first)
            tx = torch.zeros((4096, 64), device='cuda:0')
            tx[:count] = torch.as_tensor(np.array(t[first:first + count], copy=True), device='cuda:0')
            ry = None
            if root is not None:
                ry = torch.zeros((4096, 3), device='cuda:0')
                ry[:count] = torch.as_tensor(np.array(root[first:first + count], copy=True), device='cuda:0')
            route = None
            if paths is not None:
                route = torch.as_tensor(np.tile(np.array([1, 3, 7, 15], np.int64), (4096, 1)), device='cuda:0')
                route[:count] = torch.as_tensor(np.array(paths[first:first + count], copy=True), device='cuda:0')
            for key, value in project(tx, ry, route).items():
                result.setdefault(key, []).append(value[:count].cpu().numpy())
    return {k: np.concatenate(v) for k, v in result.items()}


def point_checks(project, t, root, paths, expected, np, torch):
    """All declared rows reordered; named singleton and mixed/duplicate probes."""
    n = len(t)
    cases = {'reverse_all': np.arange(n - 1, -1, -1),
             'mixed_duplicate': np.asarray([n - 1, 0, n // 2, 0, n - 1, min(4095, n - 1)], np.int64)}
    for i in sorted({0, n - 1, n // 2, min(4095, n - 1)}):
        cases['singleton_' + str(i)] = np.asarray([i], np.int64)
    for name, positions in cases.items():
        observed = evaluate_chunks(project, t[positions], None if root is None else root[positions],
                                   None if paths is None else paths[positions], np, torch)
        for key, value in observed.items():
            if not exact(value, expected[key][positions], np):
                raise AssertionError('Canonical point output changed: ' + name + '/' + key)
    return dict(rows=n, cases={k: v.tolist() if len(v) <= 10 else dict(all_rows=n, order='reverse') for k, v in cases.items()},
                exact=True, scope='Full qualification roster reverse and mixed/duplicate/named singleton cases. Fresh-process serving is a separate consumer.')


def project_roles(spec, out, base_result, project, training, np, torch):
    roles, qualifications = {'train_A_1000000': training}, {}
    for role in ('reference_clean', 'dev', 'fitted_A', 'qualification_train', 'calibration'):
        source = base_result['roles'][role]
        t = array(source['t'], np, 'r')
        root = array(source['root'], np, 'r')
        path = None
        if spec.get('head_paths') is not None:
            path = array(spec['head_paths'][role], np, 'r')
        folder = out / 'retained' / role
        folder.mkdir(parents=True)
        first = evaluate_chunks(project, t[:min(4096, len(t))], root[:min(4096, len(t))],
                                None if path is None else path[:min(4096, len(t))], np, torch)
        destinations = {k: folder / (k + '.npy') for k in first}
        buffers = {k: np.lib.format.open_memmap(destinations[k], mode='w+', dtype=v.dtype,
                   shape=(len(t),) + v.shape[1:]) for k, v in first.items()}
        for key, value in first.items():
            buffers[key][:len(value)] = value
        for start in range(4096, len(t), 4096):
            end = min(start + 4096, len(t))
            block = evaluate_chunks(project, t[start:end], root[start:end], None if path is None else path[start:end], np, torch)
            for key, value in block.items():
                buffers[key][start:end] = value
        if role in ('qualification_train', 'calibration'):
            expected = {k: np.array(v, copy=True) for k, v in buffers.items()}
            qualifications[role] = point_checks(project, t, root, path, expected, np, torch)
            if role == 'qualification_train':
                for key, binding in training.items():
                    if key not in expected:
                        continue
                    old = array(binding, np, 'r')
                    if not exact(expected[key], np.asarray(old[:len(t)]), np):
                        raise AssertionError('Full-fit canonical training export differs: ' + key)
                    old._mmap.close()
        for key, value in buffers.items():
            if value.dtype.kind == 'f' and not np.isfinite(value).all():
                raise FloatingPointError('Nonfinite saved point output: ' + role + '/' + key)
        roles[role] = {k: saved_map(destinations[k], v, np) for k, v in buffers.items()}
        t._mmap.close()
        root._mmap.close()
        if path is not None:
            path._mmap.close()
        write(out / 'progress.json', dict(completed_roles=list(roles), arm=spec.get('arm'), endpoint=spec.get('endpoint')))
    return roles, qualifications


def routes(spec, out, np, torch):
    from . import p1r3_components_v1 as model
    from .p1r3_serving_components_v1 import route_block
    from .p4_training_v5 import atomic_torch_save
    base_result = read(checked(spec['base_result']))['result']
    fit = read(checked(spec['fit_result']))['result']
    if not fit['complete_fit'] or fit['stage'] != 'route' or fit['successful_updates_each'] != spec['endpoint']:
        raise ValueError('Original full half/final paired routing fit required')
    saved = torch.load(checked(fit['checkpoint']), map_location='cpu', weights_only=False)
    records = {}
    for arm in ('beta0', 'beta025'):
        encoder, router = model.Encoder().to('cuda:0'), model.Router().to('cuda:0')
        encoder.load_state_dict(saved['encoders'][arm])
        router.load_state_dict(saved['routers'][arm])
        encoder.eval().requires_grad_(False)
        router.eval().requires_grad_(False)
        folder = out / 'retained' / arm
        folder.mkdir()
        deployment = folder / 'route-state.pt'
        atomic_torch_save(deployment, dict(encoder={k: v.cpu() for k, v in encoder.state_dict().items()},
            router={k: v.cpu() for k, v in router.state_dict().items()}, scientific=spec['scientific'], fit=spec['fit_result'], arm=arm))
        def project(t, root, path):
            return route_block(encoder, router, t)
        training = {k: fit['exports'][arm][k] for k in ('code', 'path', 'soft', 'logits')}
        local = dict(spec, arm=arm)
        roles, qualification = project_roles(local, folder, base_result, project, training, np, torch)
        reloaded = torch.load(checked(bind(deployment)), map_location='cpu', weights_only=False)
        encoder.load_state_dict(reloaded['encoder'])
        router.load_state_dict(reloaded['router'])
        t = array(base_result['roles']['calibration']['t'], np)
        observed = evaluate_chunks(project, t, None, None, np, torch)
        if any(not exact(v, array(roles['calibration'][k], np), np) for k, v in observed.items()):
            raise AssertionError('Disk-restored routing output differs')
        records[arm] = dict(roles=roles, qualification=qualification, disk_reload_exact=True, deployment=bind(deployment))
        del encoder, router, reloaded
        gc.collect()
    return dict(arms=records, updates=spec['endpoint'], fit=spec['fit_result'], base=spec['base_result'],
                scientific=spec['scientific'], scope='Actual saved half/final routes and code outputs; full reference1M, original query roles and declared point checks. Training outputs reused from exact completed producer. Hard-tree population validity remains the separate original probe result.')


def heads(spec, out, np, torch):
    from . import p1r3_components_v1 as model
    from .p1r3_serving_components_v1 import CompiledHadd
    from .p4_training_v5 import atomic_torch_save
    base_result = read(checked(spec['base_result']))['result']
    fit = read(checked(spec['fit_result']))['result']
    if not fit.get('complete_fit'):
        return dict(status='undefined_original_hard_tree_prerequisite', producer=spec['fit_result'],
                    reason=fit, scientific_rejection=False, scope='Only dependent head observations are undefined; routing investigation remains independent.')
    route = read(checked(spec['route_projection_result']))['result']['arms'][spec['arm']]
    paths = {role: entry['path'] for role, entry in route['roles'].items()}
    records = {}
    for endpoint in (40960, 81920):
        saved = torch.load(checked(fit['checkpoints'][str(endpoint)]), map_location='cpu', weights_only=False)
        original = model.Hadd().to('cuda:0')
        original.load_state_dict(saved['head'])
        original.eval().requires_grad_(False)
        compiled = CompiledHadd(original).to('cuda:0').eval()
        if sum(p.numel() for p in compiled.parameters()) != 67520:
            raise AssertionError('Actual compiled state has wrong parameter count')
        del saved
        folder = out / 'retained' / ('u' + str(endpoint))
        folder.mkdir()
        deployment = folder / 'compiled-state.pt'
        atomic_torch_save(deployment, dict(model={k: v.cpu() for k, v in compiled.state_dict().items()},
            scientific=spec['scientific'], fit=spec['fit_result'], endpoint=endpoint, arm=spec['arm']))
        def project(t, root, path):
            return dict(raw=original(t, root, path, canonical=True), compiled=compiled(t, root, path))
        local = dict(spec, endpoint=endpoint, head_paths=paths)
        training = {k: fit['exports'][str(endpoint)][k] for k in ('raw', 'compiled')}
        roles, qualification = project_roles(local, folder, base_result, project, training, np, torch)
        compilation = {}
        for role, entry in roles.items():
            raw, comp = [array(entry[k], np, 'r') for k in ('raw', 'compiled')]
            maximum = delta = 0.
            for first in range(0, len(raw), 8192):
                a = raw[first:first + 8192].astype(np.float64)
                b = comp[first:first + 8192].astype(np.float64)
                maximum = max(maximum, float(np.abs(a).max()))
                delta = max(delta, float(np.abs(a - b).max()))
            tolerance = 1e-5 * max(1., maximum)
            compilation[role] = dict(max_difference=delta, tolerance=tolerance, qualified=delta <= tolerance)
            raw._mmap.close()
            comp._mmap.close()
        reloaded = CompiledHadd().to('cuda:0').eval()
        reloaded.load_state_dict(torch.load(checked(bind(deployment)), map_location='cpu', weights_only=False)['model'])
        def reload_project(t, root, path):
            return dict(compiled=reloaded(t, root, path))
        cal = base_result['roles']['calibration']
        observed = evaluate_chunks(reload_project, array(cal['t'], np), array(cal['root'], np), array(paths['calibration'], np), np, torch)
        if not exact(observed['compiled'], array(roles['calibration']['compiled'], np), np):
            raise AssertionError('Standalone compiled disk restore differs')
        records[str(endpoint)] = dict(roles=roles, qualification=qualification, compilation=compilation,
            compiled_qualified=all(v['qualified'] for v in compilation.values()), disk_reload_exact=True,
            compiled_deployment=bind(deployment), compiled_parameters=67520,
            original_checkpoint=fit['checkpoints'][str(endpoint)])
        del original, compiled, reloaded
        gc.collect()
    return dict(arm=spec['arm'], endpoints=records, fit=spec['fit_result'], route_projection=spec['route_projection_result'],
                base=spec['base_result'], scientific=spec['scientific'],
                scope='Both original head endpoints and all four actual prefix coordinates, raw and compiled. Compiled release stores C once and has67520 values. All profiles remain required; failed compiled tolerance makes its decision endpoints unresolved, preserving raw geometry-only diagnostics.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    (out / 'scratch').mkdir(exist_ok=True)
    started = time.monotonic()
    try:
        from .owner_p1r3_fit_v1 import resolve_producers
        from .owner_p4_worker_v1 import environment
        resolve_producers(spec)
        np, torch, guard = environment(spec)
        result = globals()[spec['mode']](spec, out, np, torch)
        write(out / 'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic() - started))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
              scientific_rejection=False, elapsed_seconds=time.monotonic() - started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
