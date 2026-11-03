"""Fresh canonical M1 serving: three roots and four explicit/automatic heads."""
from pathlib import Path
import hashlib, subprocess, sys, time, traceback
from .durable_common import bind, checked, read, write, PYTHON, MODULE


def child(path):
    started = time.monotonic()
    spec = read(path)
    from .owner_r4_worker_v2 import environment
    np, torch, guard = environment(True)
    from . import m1_components_v1 as components, m1_geometry_batched_v1 as g
    from .owner_p3_serving_v1 import tensor_digest
    components.geometry = g
    for b in spec['implementation'].values(): checked(b)
    package = torch.load(checked(spec['deployment']), map_location='cpu', weights_only=False)
    arm, head_name = package['arm'], package['head']
    load_start = time.monotonic()
    models = {}
    for name, state in package['roots'].items():
        m = components.CurvedRoot(name)
        m.load_state_dict(state)
        models[name] = m.to('cuda:0').eval().requires_grad_(False)
    head = None
    if head_name:
        head = components.ChartDecoder()
        head.load_state_dict(package['head_state'])
        head.to('cuda:0').eval().requires_grad_(False)
    order = np.argsort(package['prototype_ids'], kind='stable')
    protos = {name: {k: torch.as_tensor(v, device='cuda:0').double() for k, v in data.items()}
              for name, data in package['prototypes'].items()}
    torch.cuda.synchronize()
    load_seconds = time.monotonic() - load_start
    with np.load(checked(spec['payload']), allow_pickle=False) as data:
        inputs = np.array(data['inputs'], copy=True)
        expected = {k: np.array(data[k], copy=True) for k in data.files if k != 'inputs'}
    input_hash = hashlib.sha256(inputs.tobytes()).hexdigest()
    def state_hashes():
        d = {k: tensor_digest(m.state_dict()) for k, m in models.items()}
        if head is not None: d['head'] = tensor_digest(head.state_dict())
        return d
    initial_hashes = state_hashes()

    def project(values, chart_ids=None, diagnostic=True):
        result = {}
        def add(k, v): result.setdefault(k, []).append(np.array(v, copy=True))
        with torch.no_grad():
            for first in range(0, len(values), 4096):
                n = min(4096, len(values) - first)
                padded = np.zeros((4096, 768), np.float32)
                padded[:n] = values[first:first+n]
                x = torch.from_numpy(padded).to('cuda:0')
                with g.batch_checks(): y, e, v, scalar, raw = models[arm](x, body_amp=False)
                if diagnostic:
                    add('root', y[:n].cpu().numpy()); add('e', e[:n].float().cpu().numpy())
                    add('v', v[:n].cpu().numpy()); add('raw', raw[:n].cpu().numpy())
                if head is None:
                    if not diagnostic: add('root', y[:n].cpu().numpy())
                    continue
                if chart_ids is None:
                    if arm == 'E32-scale': re, rv, rs = e, v, scalar
                    else:
                        with g.batch_checks(): _, re, rv, rs, _ = models['E32-scale'](x, body_amp=False)
                    pe = protos['E32-scale']['e'][order]
                    pv = protos['E32-scale']['v'][order]
                    de = re[:, None, :] - pe[None, :, :]
                    dv = rv[:, None, :] - pv[None, :, :]
                    d = g.dot(de, de) + rs * rs * g.dot(dv, dv)
                    rank = torch.argsort(d, dim=1, stable=True)
                    membership = torch.as_tensor(order, device='cuda:0')[rank[:, 0]]
                else:
                    c = np.zeros(4096, np.int64)
                    c[:n] = chart_ids[first:first+n]
                    if np.any((c < 0) | (c >= 16)): raise ValueError('Invalid explicit chart')
                    membership = torch.as_tensor(c, device='cuda:0')
                p = protos[arm]
                with g.batch_checks():
                    feature = g.chart_feature(e, v, p['e'][membership], p['v'][membership], scalar, arm,
                                              tangent_control=head_name == 'H_tangent')
                    raw_head = head(feature.float(), membership)
                raw_cpu = raw_head[:n].cpu().numpy()
                c = membership[:n].cpu().numpy().astype(np.int32)
                framed = np.empty_like(raw_cpu)
                for j in range(16):
                    pos = np.flatnonzero(c == j)
                    f = package['frames'][j]
                    framed[pos] = (f[0] * (raw_cpu[pos].astype(np.float64) @ f[1:10].reshape(3, 3)) + f[10:13]).astype(np.float32)
                add('chart', c); add('head_raw', raw_cpu); add('display', framed)
                if diagnostic:
                    add('feature', feature[:n].float().cpu().numpy())
                    add('feature_FP64', feature[:n].cpu().numpy())
                    if arm == 'E16xH16':
                        with g.batch_checks(): radius2, _ = g.stable_geometry(p['v'][membership], v, scalar)
                        add('radius_scaled', torch.sqrt(scalar * radius2[:n]).cpu().numpy())
                        add('radius_gt_one', (scalar * radius2[:n] > 1).cpu().numpy())
        torch.cuda.synchronize()
        return {k: np.concatenate(v) for k, v in result.items()}

    def compare(observed, target, pos):
        for key, value in observed.items():
            if key not in target: continue
            expected_value = target[key][pos]
            if value.dtype != expected_value.dtype or value.shape != expected_value.shape or value.tobytes() != expected_value.tobytes():
                raise AssertionError('M1 canonical persistence/parity: ' + key)

    first = time.monotonic()
    check = project(inputs[:32])
    compare(check, expected, slice(0, 32))
    first_seconds = time.monotonic() - first
    process_first = time.monotonic() - started
    full = project(inputs)
    compare(full, expected, slice(None))
    explicit = (np.arange(len(inputs), dtype=np.int64) * 7 + 3) % 16 if head is not None else None
    explicit_full = project(inputs, explicit) if head is not None else None
    checks = []
    for count in (1, 2, 17, 127, 128, 511, 512, 513, 4095, 4096, 4097):
        pos = ((np.arange(count, dtype=np.int64) * 17) % 4097)[::-1].copy()
        compare(project(inputs[pos]), full, pos)
        if head is not None: compare(project(inputs[pos], explicit[pos]), explicit_full, pos)
        checks.append(dict(rows=count, exact=True))
    # All valid named charts, including nonmembers, are evaluated without fallback.
    if head is not None:
        if set(explicit.tolist()) != set(range(16)): raise AssertionError('All explicit chart IDs required')
        nonmember = int(np.count_nonzero(explicit != full['chart']))
        if nonmember == 0: raise AssertionError('Explicit test omitted nonmember charts')
    else: nonmember = None
    again = torch.load(checked(spec['deployment']), map_location='cpu', weights_only=False)
    for k, m in models.items(): m.load_state_dict(again['roots'][k])
    if head is not None: head.load_state_dict(again['head_state'])
    compare(project(inputs[-128:]), full, slice(-128, None))
    warm = {}
    for mode in ('automatic', 'explicit') if head is not None else ('root',):
        warm[mode] = {}
        for count in (1, 32, 256, 1024):
            clocks = []
            for _ in range(5):
                begin = time.monotonic()
                output = project(inputs[:count], explicit[:count] if mode == 'explicit' else None, False)
                clocks.append(time.monotonic() - begin)
                compare(output, explicit_full if mode == 'explicit' else full, slice(0, count))
            warm[mode][str(count)] = dict(repeats_seconds=clocks, median_seconds=float(np.median(clocks)),
                p95_seconds=float(np.quantile(clocks, .95, method='inverted_cdf')))
    if initial_hashes != state_hashes() or input_hash != hashlib.sha256(inputs.tobytes()).hexdigest():
        raise AssertionError('M1 serving changed input or model')
    write(Path(spec['result']), dict(status='complete', arm=arm, head=head_name,
        exact_saved_auto_outputs=True, exact_partition_order_duplicate_reload=True,
        all_explicit_charts=head is not None, explicit_nonmember_queries=nonmember,
        explicit_radius_gt_one=None if head is None or arm != 'E16xH16' else int(explicit_full['radius_gt_one'].sum()),
        checks=checks, tested_rows=len(inputs), tensor_state_hashes=initial_hashes,
        construction_transfer_seconds=load_seconds, loaded_first32_seconds=first_seconds,
        fresh_process_to_first_checked_output_seconds=process_first, warm=warm,
        deployment=spec['deployment'], serialized_bytes=Path(checked(spec['deployment'])).stat().st_size,
        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(), cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        runtime=dict(torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(0)),
        scope='Fresh interpreter per root or head package. Canonical MONET FP32 768 input, fixed4096 body/head padding, native FP64 features and actual CPU FP64 similarity frame to FP32 output. Automatic radial/H uses E routing and its own encoder; explicit requests execute only own encoder. Timed calls include host copy/transfer, cap, routing when automatic, feature, head, frame, host outputs and synchronization. Root artifact has no corpus dependency. Head artifact has 16 prototypes/frames plus required root(s). Raw encoder/PCA, isolated alternate routers, indexes and disk-cold state remain separately measured; page cache uncontrolled. Radius flags are diagnostic and never gate valid explicit outputs.',
        elapsed_seconds=time.monotonic() - started))


def main(path):
    started = time.monotonic()
    spec = read(path); out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True); (out / 'scratch').mkdir(exist_ok=True)
    from .owner_r4_worker_v2 import environment
    np, torch, guard = environment(False)
    def array(b): return np.load(checked(b), allow_pickle=False)
    try:
        source = read(spec['source_result'])['result']
        evaluation_source = read(spec['evaluation_source_result'])['result']
        training = read(spec['training_projection_result'])['result']
        projection = read(spec['evaluation_projection_result'])['result']
        fit = read(spec['heads_result'])['result']
        if fit['successful_updates_each'] != 16384: raise ValueError('Complete original head fits required')
        inputs = np.concatenate([array(evaluation_source['roles'][role]['canonical_parent']) for role in ('dev', 'fitted_A')])
        if inputs.shape != (4608, 768) or inputs.dtype != np.float32: raise ValueError('Original M1 serving roster required')
        root_states = {arm: torch.load(checked(record['model']), map_location='cpu', weights_only=False)['model']
                       for arm, record in training['projection'].items()}
        prototypes = {arm: {k: array(v) for k, v in record.items() if k in ('e', 'v')}
                      for arm, record in training['prototypes'].items()}
        roster = [(arm, None) for arm in ('E32-scale', 'E32-radial', 'E16xH16')]
        roster += [('E32-scale', 'E_scale'), ('E32-radial', 'E_radial'), ('E16xH16', 'H_log'), ('E16xH16', 'H_tangent')]
        results = {}
        for arm, head in roster:
            key = head or arm
            package = dict(arm=arm, head=head, roots={arm: root_states[arm]}, prototypes={},
                           prototype_ids=array(source['prototypes']['ids']), canonical_block=4096)
            if head:
                package['roots']['E32-scale'] = root_states['E32-scale']
                package.update(prototypes={k: prototypes[k] for k in package['roots']},
                    head_state=torch.load(checked(fit['exports'][head]['model']), map_location='cpu', weights_only=False)['model'],
                    frames=array(fit['frames'][head]))
            deployment = out / 'retained' / (key + '.pt')
            with deployment.open('xb') as f: torch.save(package, f)
            payload = dict(inputs=inputs)
            for field in ('root', 'e', 'v', 'raw'):
                payload[field] = np.concatenate([array(projection['roles'][role]['projection'][arm][field]) for role in ('dev', 'fitted_A')])
            if head:
                for field, lookup in [('chart', 'charts'), ('feature', 'features'), ('feature_FP64', 'features_FP64')]:
                    payload[field] = np.concatenate([array(projection['roles'][role][lookup] if field == 'chart' else projection['roles'][role][lookup][head]) for role in ('dev', 'fitted_A')])
                for field, lookup in [('head_raw', 'raw'), ('display', 'display')]:
                    payload[field] = np.concatenate([array(fit['displayed'][role][head][lookup]) for role in ('dev', 'fitted_A')])
            payload_path = out / 'scratch' / (key + '.npz')
            with payload_path.open('xb') as f: np.savez(f, **payload)
            cp = out / 'retained' / (key + '-request.json'); cr = out / 'retained' / (key + '-result.json')
            write(cp, dict(deployment=bind(deployment), payload=bind(payload_path), result=str(cr),
                implementation={k: spec['sources'][k] for k in ('m1_components_v1', 'm1_geometry_batched_v1', 'owner_m1_serving_v1')}))
            with (out / 'retained' / (key + '.log')).open('w') as log:
                subprocess.run([PYTHON, '-B', '-m', MODULE + '.owner_m1_serving_v1', '--child', str(cp)], stdout=log, stderr=subprocess.STDOUT, check=True)
            results[key] = dict(result=bind(cr), deployment=bind(deployment))
            write(out / 'progress.json', dict(completed=list(results), elapsed_seconds=time.monotonic() - started))
        write(out / 'result.json', dict(status='complete', result=dict(products=results, scientific=spec['scientific'],
            projection=bind(spec['evaluation_projection_result']), heads=bind(spec['heads_result']),
            scope='Actual saved final roots and four heads; all automatic exports and unrestricted explicit charts, no new fits. Raw preprocessing and isolated-router/index cost accounting remain separate.'), elapsed_seconds=time.monotonic() - started))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(), scientific_rejection=False, elapsed_seconds=time.monotonic() - started)); raise


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--child': child(sys.argv[2])
    else: main(sys.argv[1])
