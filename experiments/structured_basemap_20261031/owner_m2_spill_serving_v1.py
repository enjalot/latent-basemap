"""Fresh-process serving qualification/cost for the three frozen overlap heads."""
from pathlib import Path
import resource
import subprocess
import sys
import time
from .durable_common import bind, checked, read, write, PYTHON, MODULE


def child(path, name, destination, launch):
    from .owner_p4_worker_v1 import environment
    spec = read(path)
    np, torch, guard = environment(spec)
    torch.cuda.reset_peak_memory_stats()
    from .m2_spill_serving_v1 import SpillMap
    from .owner_m2_parents_v1 import role_input
    from .sources import Source
    from .p1_pipeline_v1 import clamp_known_import_effects
    prepared = read(spec['preparation_result'])['result']
    fit = read(spec['fit_result'])['result']
    source_record = read(checked(prepared['source']))['result']
    arm = name.split('-')[0]
    start = time.monotonic()
    product = SpillMap(spec['scientific'], bind(spec['preparation_result']), fit['exports'][name], arm, np, torch)
    load = time.monotonic()-start
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    source = Source('openalex')
    guard2, _ = clamp_known_import_effects()
    science = read(checked(spec['scientific']))
    if bind(source.role_path) != {key: science['roles']['roles_manifest'][key] for key in ('path', 'sha256')}:
        raise ValueError('Source role manifest differs')
    def array(b):
        return np.load(checked(b), allow_pickle=False)
    panels = {}
    for role in ('train', 'calibration'):
        raw, positions = role_input(source_record['roles'][role], np)
        index = positions[:128] if positions is not None else slice(0, 128)
        panels[role] = np.array(raw[index], copy=True, order='C')
        raw._mmap.close()
    projected = read(spec['projection_result'])['result'] if spec.get('projection_result') else None
    checks = []
    switches = {}
    first_checked = None
    try:
        for role, raw in panels.items():
            ordinary, encoded = product.project(raw, product.release)
            for key in ('h', 'yhat', 'root'):
                if not np.array_equal(encoded[key].view(np.uint32), array(prepared['normalized'][role][key])[:128].view(np.uint32)):
                    raise AssertionError('Complete parent/normalization differs: '+role+'/'+key)
            for key in ('raw_owner', 'gamma', 'core'):
                if not np.array_equal(encoded[key], array(prepared['routes'][role][key])[:128]):
                    raise AssertionError('Fresh membership differs: '+key)
            expected_aux = np.full(128, -1) if arm == 'B' else array(prepared['routes'][role]['auxiliary_TON'])[:128, ('T', 'O').index(arm)]
            if not np.array_equal(encoded['auxiliary'], expected_aux):
                raise AssertionError('Fresh auxiliary differs')
            if role == 'train' and fit['pilot']:
                target = array(fit['canonical_training_coordinates'][arm])
            elif projected is not None and not fit['pilot']:
                target = array(projected['coordinates'][name][role])[:128, 0]
            else:
                target = ordinary.copy()
            if not np.array_equal(ordinary.view(np.uint32), target.view(np.uint32)):
                raise AssertionError('Saved default coordinate differs')
            if first_checked is None:
                first_checked = time.monotonic()
            for count in (1, 2, 17, 63, 64, 65, 127, 128, 257):
                index = ((np.arange(count)*17) % 128)[::-1].copy()
                actual, value = product.project(raw[index], product.release)
                if not np.array_equal(actual.view(np.uint32), ordinary[index].view(np.uint32)):
                    raise AssertionError('Staged/reordered/duplicate placement differs')
                if not np.array_equal(value['core'], encoded['core'][index]) or not np.array_equal(value['auxiliary'], encoded['auxiliary'][index]):
                    raise AssertionError('Reordered memberships differ')
            root = product.place(encoded, np.full(128, -1, np.int64), product.release)
            if not np.array_equal(root.view(np.uint32), encoded['root'].view(np.uint32)):
                raise AssertionError('Explicit overview state differs')
            auxiliary_views = np.where(encoded['auxiliary'] >= 0, encoded['auxiliary'], -1)
            switched = product.place(encoded, auxiliary_views, product.release)
            returned = product.place(encoded, release=product.release)
            if not np.array_equal(returned.view(np.uint32), ordinary.view(np.uint32)):
                raise AssertionError('Default-to-aux-to-default changed release')
            prefix = {key: value[:32] if isinstance(value, np.ndarray) else value
                      for key, value in encoded.items()}
            sequences = {'default-root-default': [None, np.full(32, -1, np.int64), None]}
            if arm != 'B':
                sequences['default-aux-default'] = [None, auxiliary_views[:32], None]
            switches[role] = {}
            for label, views in sequences.items():
                trials = []
                for repeat in range(5):
                    times = []
                    for view in views:
                        begun = time.monotonic()
                        placed = product.place(prefix, view, product.release)
                        torch.cuda.synchronize()
                        times.append(time.monotonic()-begun)
                    if not np.array_equal(placed.view(np.uint32), ordinary[:32].view(np.uint32)):
                        raise AssertionError('Timed switch changed default coordinates')
                    trials.append(times)
                switches[role][label] = dict(rows=32, trials_seconds=trials,
                    median_total_seconds=float(np.median(np.sum(trials, axis=1))),
                    scope='Three production point-place calls on already encoded fixed rows; no reference/index or source-reader switch cost.')
            if projected is not None and not fit['pilot'] and arm != 'B':
                expected = array(projected['coordinates'][name][role])[:128, 1]
                if not np.array_equal(switched.view(np.uint32), expected.view(np.uint32)):
                    raise AssertionError('Saved auxiliary coordinate differs')
            invalid = np.full(128, 255, np.int64)
            for row in range(128):
                invalid[row] = next(i for i in range(256) if i not in (encoded['core'][row], encoded['auxiliary'][row]))
            try:
                product.place(encoded, invalid, product.release)
                raise AssertionError('Unavailable view accepted')
            except ValueError:
                pass
            checks.append(dict(role=role, rows=128, parents_memberships_bits=True, reorder_duplicate_crossblock_bits=True,
                               overview_bits=True, default_aux_default_bits=True, unavailable_view_rejected=True))
        for value, release in [(np.full((1, 768), np.nan, np.float32), product.release),
                               (np.zeros((1, 767), np.float32), product.release),
                               (panels['train'][:1], 'different-release')]:
            try:
                product.project(value, release)
                raise AssertionError('Invalid input/release accepted')
            except ValueError:
                pass
        calibration = source.role('calibration', 1024)
        expected_input = array(source_record['roles']['calibration']['canonical_parent'])
        timings = {}
        for count in (1, 32, 256, 1024):
            trials = []
            for repeat in range(5):
                begun = time.monotonic()
                raw = np.ascontiguousarray(calibration[:count])
                input_seconds = time.monotonic()-begun
                begun = time.monotonic()
                actual, encoded = product.project(raw, product.release)
                torch.cuda.synchronize()
                pipeline_seconds = time.monotonic()-begun
                if not np.array_equal(raw.view(np.uint32), expected_input[:count].view(np.uint32)):
                    raise AssertionError('Original embedding reader canonicalization differs')
                if projected is not None and not fit['pilot']:
                    expected_output = array(projected['coordinates'][name]['calibration'])[:count, 0]
                    if not np.array_equal(actual.view(np.uint32), expected_output.view(np.uint32)):
                        raise AssertionError('Full warm calibration projection differs')
                trials.append(dict(input_seconds=input_seconds, pipeline_seconds=pipeline_seconds,
                                   total_seconds=input_seconds+pipeline_seconds))
            timings[str(count)] = dict(trials=trials, median_seconds=float(np.median([v['total_seconds'] for v in trials])))
        write(destination/'result.json', dict(status='complete', name=name, pilot=fit['pilot'], model=fit['exports'][name],
            release=product.release, load_capture_seconds=load,
            parent_launch_to_first_checked128_training_output_seconds=first_checked-float(launch),
            qualification=checks, warm_embedding_to_output=timings, discrete_switch_costs=switches,
            head_state_tensor_bytes=sum(v.numel()*v.element_size() for v in product.model.state_dict().values()),
            serialized_head_file_bytes=Path(checked(fit['exports'][name])).stat().st_size,
            resources=dict(numerical_child_host_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(), CUDA_peak_reserved_bytes=torch.cuda.max_memory_reserved()),
            scope='Complete existing embedding source reader/canonicalization, both frozen parents, normalization, default/aux memberships and one named2D head. Fresh process includes imports and first routing compilation. T/O prototype computes all three auxiliary scores before selecting its fixed rule; cost is unpruned implementation, not minimum O/T arithmetic. No reference data or query-time neighbors enter placement. Discrete switches are API semantics, not seamless camera warps. No controlled disk-cold, network, browser or raw-text encoder measurement.'))
    finally:
        source.close()


def main(path):
    spec = read(path)
    fit = read(spec['fit_result'])['result']
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    start = time.monotonic()
    names = ['B', 'T', 'O'] if fit['pilot'] else [f'{a}-u{u}' for u in ([16384, 65536] if fit['successful_updates_each'] == 65536 else [16384]) for a in ('B', 'T', 'O')]
    results = {}
    for name in names:
        destination = out/'retained'/name
        with (out/'retained'/(name+'.log')).open('w') as log:
            launch = time.monotonic()
            subprocess.run([PYTHON, '-B', '-m', MODULE+'.owner_m2_spill_serving_v1', path, name, str(destination), repr(launch)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        results[name] = bind(destination/'result.json')
        write(out/'progress.json', dict(completed=list(results)))
    write(out/'result.json', dict(status='complete', result=dict(scientific=spec['scientific'], models=results,
        pilot=fit['pilot'], elapsed_seconds=time.monotonic()-start, scope='Original3arms, every saved endpoint; serving validity/cost only. No development quality or horizon selection.')))


if __name__ == '__main__':
    if len(sys.argv) == 2:
        main(sys.argv[1])
    else:
        child(*sys.argv[1:])
