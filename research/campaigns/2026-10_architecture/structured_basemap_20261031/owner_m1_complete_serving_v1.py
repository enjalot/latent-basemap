"""Complete supplied-embedding M1 serving and isolated router products."""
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
    from .owner_m1_raw_source_v1 import preprocess
    from .owner_m1_routing_v2 import tree_route
    components.geometry = g
    for b in spec['implementation'].values(): checked(b)
    package = torch.load(checked(spec['deployment']), map_location='cpu', weights_only=False)
    with np.load(checked(spec['preprocessing']),allow_pickle=False) as values:
        mean=np.array(values['mean'],copy=True);components_pca=np.array(values['components'],copy=True)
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
        values=preprocess(values,mean,components_pca,np)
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
                    metric=package.get('router_metric')
                    if metric=='E-root-tree':
                        add('chart',tree_route(y[:n].cpu().numpy(),package['tree']['nodes']))
                    elif metric:
                        router_arm=package['router_arm']
                        if router_arm==arm:re,rv,rs=e,v,scalar
                        else:
                            with g.batch_checks():_,re,rv,rs,_=models[router_arm](x,body_amp=False)
                        p=protos[router_arm];dist=torch.empty((4096,16),dtype=torch.float64,device='cuda:0')
                        override=1. if metric=='H-flat' else package['gamma'] if metric=='H-scaled' else None
                        rs=rs if override is None else torch.tensor(override,dtype=torch.float64,device='cuda:0')
                        for col,j in enumerate(order):
                            with g.batch_checks():
                                dd,_=g.hidden_squared(re,rv,p['e'][j].expand(4096,16),p['v'][j].expand(4096,16),rs,router_arm if override is None else 'E32-scale')
                            dist[:,col]=dd
                        rank=torch.argsort(dist,dim=1,stable=True)[:,:3]
                        labels=torch.as_tensor(order,device='cuda:0')[rank]
                        add('chart',labels[:n,0].cpu().numpy().astype(np.int32))
                        add('top3',labels[:n].cpu().numpy().astype(np.int32))
                        add('nearest3',torch.sqrt(dist.gather(1,rank))[:n].cpu().numpy())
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
        router_metric=package.get('router_metric'),preprocessing=spec['preprocessing'],
        scope='Fresh interpreter per exact supplied-FP32-1536-embedding product. Original fixed20000 PCA/FP16canonical/FP32normalization, fixed4096 body/head, native FP64 geometry and actual CPU FP64 frame to FP32 output. Timed calls include PCA, host copy/transfer, all required body passes, routing, features/head/frame and host outputs. Automatic common-E radial/H and isolated E-root/radial-or-H router products use two encoders; explicit head calls execute only their own encoder, but this loaded automatic-capable package still contains both states. No reference/graph/source-neighbor lookup. Raw-content encoder, cached index/search, network/browser and controlled disk-cold state excluded. Radius flags never gate valid explicit outputs.',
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
        routes=read(spec['routing_result'])['result']
        raw_source=read(spec['raw_source_result'])['result']
        fit = read(spec['heads_result'])['result']
        if fit['successful_updates_each'] != 16384: raise ValueError('Complete original head fits required')
        inputs=array(raw_source['raw_input'])
        if inputs.shape != (4608, 1536) or inputs.dtype != np.float32: raise ValueError('Original M1 raw serving roster required')
        root_states = {arm: torch.load(checked(record['model']), map_location='cpu', weights_only=False)['model']
                       for arm, record in training['projection'].items()}
        prototypes = {arm: {k: array(v) for k, v in record.items() if k in ('e', 'v')}
                      for arm, record in training['prototypes'].items()}
        roster = [(arm,None,None) for arm in ('E32-scale','E32-radial','E16xH16')]
        roster += [('E32-scale','E_scale',None),('E32-radial','E_radial',None),('E16xH16','H_log',None),('E16xH16','H_tangent',None)]
        roster += [('E32-scale',None,'E-native'),('E32-radial',None,'radial-native'),('E16xH16',None,'H-native')]
        roster += [('E32-scale',None,metric) for metric in ('radial-native','H-native','H-flat','H-scaled','E-root-tree')]
        results = {}
        for arm, head, metric in roster:
            key = head or (arm if metric is None else arm+'-with-'+metric)
            package = dict(arm=arm, head=head, roots={arm: root_states[arm]}, prototypes={},
                           prototype_ids=array(source['prototypes']['ids']), canonical_block=4096)
            package['router_metric']=metric
            if metric:
                if metric=='E-root-tree':package['tree']=read(checked(routes['tree']))
                else:
                    router_arm={'E-native':'E32-scale','radial-native':'E32-radial'}.get(metric,'E16xH16')
                    package.update(router_arm=router_arm,gamma=routes['gamma']['gamma'])
                    package['roots'][router_arm]=root_states[router_arm];package['prototypes'][router_arm]=prototypes[router_arm]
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
            if metric:
                top=np.concatenate([array(routes['routes'][role][metric]['top3']) for role in ('dev','fitted_A')])
                payload['chart']=top[:,0]
                if metric!='E-root-tree':payload['top3']=top
            if head:
                for field, lookup in [('chart', 'charts'), ('feature', 'features'), ('feature_FP64', 'features_FP64')]:
                    payload[field] = np.concatenate([array(projection['roles'][role][lookup] if field == 'chart' else projection['roles'][role][lookup][head]) for role in ('dev', 'fitted_A')])
                for field, lookup in [('head_raw', 'raw'), ('display', 'display')]:
                    payload[field] = np.concatenate([array(fit['displayed'][role][head][lookup]) for role in ('dev', 'fitted_A')])
            payload_path = out / 'scratch' / (key + '.npz')
            with payload_path.open('xb') as f: np.savez(f, **payload)
            cp = out / 'retained' / (key + '-request.json'); cr = out / 'retained' / (key + '-result.json')
            write(cp, dict(deployment=bind(deployment), payload=bind(payload_path), result=str(cr),preprocessing=raw_source['preprocessing'],
                implementation={k: spec['sources'][k] for k in ('m1_components_v1', 'm1_geometry_batched_v1', 'owner_m1_complete_serving_v1','owner_m1_raw_source_v1','owner_m1_routing_v2')}))
            with (out / 'retained' / (key + '.log')).open('w') as log:
                subprocess.run([PYTHON, '-B', '-m', MODULE + '.owner_m1_complete_serving_v1', '--child', str(cp)], stdout=log, stderr=subprocess.STDOUT, check=True)
            results[key] = dict(result=bind(cr), deployment=bind(deployment))
            write(out / 'progress.json', dict(completed=list(results), elapsed_seconds=time.monotonic() - started))
        write(out / 'result.json', dict(status='complete', result=dict(products=results, scientific=spec['scientific'],
            projection=bind(spec['evaluation_projection_result']), heads=bind(spec['heads_result']),
            scope='All15 actual final root/common-head/native-router/fixed-E-root router products, supplied raw MONET1536 embeddings through original preprocessing. Four heads include automatic and unrestricted explicit paths. All saved root/chart/top3 memberships verified on original4608rows and partition/reorder/duplicate/reload cases. No new fits, source lookup or reference-index work. Full deployment accounting joins exact product files, common inherited preprocessing and separately measured indexes.'), elapsed_seconds=time.monotonic() - started))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(), scientific_rejection=False, elapsed_seconds=time.monotonic() - started)); raise


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--child': child(sys.argv[2])
    else: main(sys.argv[1])
