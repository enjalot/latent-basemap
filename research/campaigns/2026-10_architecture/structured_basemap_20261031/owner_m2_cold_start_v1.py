"""Missing original M2 R2 application measurement from frozen final products.

Nine fresh processes: C/A/U by requested level. No fitting or quality scoring.
The parent clock includes interpreter/imports, loading, construction and the
first canonical-input request. OS caches are uncontrolled, not disk-cold.
"""
from pathlib import Path
import hashlib
import resource
import subprocess
import sys
import time
import traceback

from .durable_common import MODULE, PYTHON, REPO, bind, checked, read, write


def child(path, arm, requested, destination, launch):
    spec = read(path)
    requested = int(requested)
    if arm not in ('C', 'A', 'U') or requested not in (1, 2, 3):
        raise ValueError('Original final product/level required')
    for binding in spec['input_bindings'].values():
        checked(binding)
    from .owner_p4_worker_v1 import environment
    np, torch, guard = environment(spec)
    from . import m2_components_v1 as components
    from .owner_m2_parents_v1 import parents, SingletonGraph, role_input
    from .owner_m2_projection_v3 import HeadGraph
    from .owner_m2_books_v1 import route
    from .owner_r4_assets_v1 import save_array

    torch.cuda.reset_peak_memory_stats()
    science = read(checked(spec['scientific']))
    source = read(checked(spec['input_bindings']['source']))['result']
    books = read(checked(spec['input_bindings']['books']))['result']
    fit = read(checked(spec['input_bindings']['fit']))['result']
    projection = read(checked(spec['input_bindings']['projection']))['result']
    if fit['pilot'] or fit['successful_updates_each'] != 65536:
        raise ValueError('Original completed 65536-update final models required')

    def array(binding):
        return np.load(checked(binding), allow_pickle=False)

    active = array(books['registries']['RQ']['active'])
    sigma = books['statistics']['sigma']
    book = array(books['books']['RQ'])
    mean_h = array(books['statistics']['mean_h'])
    denom_h = array(books['statistics']['denom_h'])
    mean_y = array(books['statistics']['mean_y'])
    load_start = time.monotonic()
    parent_models = parents(science, torch)
    parent = SingletonGraph(parent_models, torch)
    name = f'{arm}-u65536'
    model = components.ChartHead(2, torch.as_tensor(active), kind=arm)
    model.load_state_dict(torch.load(checked(fit['exports'][name]),
                                    map_location='cpu', weights_only=False)['model'])
    model = model.to('cuda:0').eval().requires_grad_(False)
    head = HeadGraph(model, sigma, torch)
    load_capture_seconds = time.monotonic() - load_start

    # Exact original 128-row calibration prefix; own bytes before mmap close.
    raw, positions = role_input(source['roles']['calibration'], np)
    selection = positions[:128] if positions is not None else slice(0, 128)
    canonical = np.array(raw[selection], copy=True, order='C')
    raw._mmap.close()
    if canonical.shape != (128, 768) or canonical.dtype != np.float32:
        raise ValueError('Original canonical-input panel differs')
    request_start = time.monotonic()
    pieces = {key: [] for key in parent_models}
    for first in range(0, len(canonical), 64):
        placed = parent(canonical[first:first + 64], np)
        for key in pieces:
            pieces[key].append(placed[key])
    root = np.concatenate(pieces['f0_2'])
    h = ((np.concatenate(pieces['g16']).astype(np.float64) - mean_h) / denom_h).astype(np.float32)
    yhat = ((root.astype(np.float64) - mean_y) / sigma).astype(np.float32)
    codes, paths, _, _ = route(h, book, 'shared')
    codes = codes.astype(np.int64)
    depth = np.zeros(len(canonical), np.int64)
    for level in range(requested):
        depth = np.where(active[paths[:, level]], level + 1, depth)
    output = []
    for first in range(0, len(canonical), 64):
        last = first + 64
        output.append(head(h[first:last], yhat[first:last], root[first:last],
                           codes[first:last], depth[first:last], np))
    output = np.concatenate(output)
    torch.cuda.synchronize()
    first_returned = time.monotonic()

    # All checks use already saved outputs; no new source-neighbor outcomes.
    for key, value in [('h', h), ('yhat', yhat), ('root', root)]:
        if not np.array_equal(value.view(np.uint32),
                              array(books['normalized']['calibration'][key])[:128].view(np.uint32)):
            raise AssertionError('Original parent/normalization bits differ: ' + key)
    for key, value in [('codes', codes), ('paths', paths)]:
        if not np.array_equal(value, array(books['routes']['RQ']['calibration'][key])[:128]):
            raise AssertionError('Original routing differs: ' + key)
    saved = array(projection['coordinates'][name]['calibration'])[:128]
    expected = root.copy()
    for level in (1, 2, 3):
        expected[depth == level] = saved[depth == level, level - 1]
    if not np.array_equal(output.view(np.uint32), expected.view(np.uint32)):
        raise AssertionError('Fresh-process output differs from original selected view')
    first_checked = time.monotonic()
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    write(destination / 'result.json', dict(
        status='complete', name=name, requested_level=requested, rows=128,
        role='calibration', ordered_input='First128 original canonical calibration rows',
        canonical_input_sha256=hashlib.sha256(canonical.tobytes()).hexdigest(),
        model=fit['exports'][name], parents={key: science['parents'][key]['reported_final_model']
                                          for key in ('f0_2', 'g16')},
        parent_launch_to_first_returned_output_seconds=first_returned - float(launch),
        parent_launch_to_first_checked_output_seconds=first_checked - float(launch),
        load_capture_component_seconds=load_capture_seconds,
        first_request_component_seconds=first_returned - request_start,
        qualification=dict(original_parent_normalization_bits=True,
                           original_codes_paths=True, saved_selected_view_bits=True),
        coordinates=save_array(destination / 'coordinates.npy', output),
        fallback_depth=save_array(destination / 'fallback-depth.npy', depth),
        resources=dict(numerical_child_host_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                       CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                       CUDA_peak_reserved_bytes=torch.cuda.max_memory_reserved()),
        timing_scope='One ordinary fresh process per final head/requested level. Parent pre-spawn clock includes interpreter/imports, identity checks, original parents/books/head loading, canonical graph construction, first routing compilation, canonical-input read and first128-row placement. Checked time also includes saved-output authentication/parity. OS cache uncontrolled. No raw-text encoder, network/browser, index/search or disk-cold claim. One observation is not p95 or an SLA.'))


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    (out / 'scratch').mkdir(exist_ok=True)
    started = time.monotonic()
    records = {}
    try:
        for arm in ('C', 'A', 'U'):
            for requested in (1, 2, 3):
                name = f'{arm}-u65536-level{requested}'
                destination = out / 'retained' / name
                with (out / 'retained' / (name + '.log')).open('w') as log:
                    launch = time.monotonic()
                    subprocess.run([PYTHON, '-B', '-m', MODULE + '.owner_m2_cold_start_v1',
                                    path, arm, str(requested), str(destination), repr(launch)],
                                   cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
                records[name] = bind(destination / 'result.json')
                write(out / 'progress.json', dict(completed=list(records)))
        write(out / 'result.json', dict(status='complete', result=dict(
            scientific=spec['scientific'], input_bindings=spec['input_bindings'],
            products=records, completed_fresh_processes=len(records),
            original_warm_serving=spec['original_warm_serving'],
            scope='Additive original cold-start measurement; final C/A/U by all3 requested levels, same128calibration prefix and canonical path. No fitting, quality selection or changed gate. Original warm/quarter validity results remain separate.'),
            elapsed_seconds=time.monotonic() - started))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc),
            traceback=traceback.format_exc(), completed=records,
            scientific_rejection=False, elapsed_seconds=time.monotonic() - started))
        raise


if __name__ == '__main__':
    if len(sys.argv) == 2:
        main(sys.argv[1])
    else:
        child(*sys.argv[1:])
