"""Additive launch and discrete-state timings from frozen M1 deployments."""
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
    inclusive_first = time.monotonic() - spec['parent_launch_monotonic']
    switch_records=[]
    if head is not None:
        with np.load(checked(spec['common_root_payload']),allow_pickle=False) as data:
            root_expected=np.array(data['root'][:32],copy=True)
            if not np.array_equal(data['inputs'][:32],inputs[:32]):raise AssertionError('Common overview input roster differs')
        named={str(i):np.full(32,i,np.int64) for i in (3,11)}
        canonical={name:project(inputs[:32],chart,False) for name,chart in named.items()}
        saved_head,saved_arm=head,arm
        for sequence in [('root','3','root'),('3','11','3')]:
            repeats=[]
            for repeat in range(5):
                observed=[];clocks=[]
                for state in sequence:
                    before=time.monotonic()
                    if state=='root':
                        head=None;arm='E32-scale'
                        try:output=project(inputs[:32],diagnostic=False)
                        finally:head=saved_head;arm=saved_arm
                    else:output=project(inputs[:32],named[state],False)
                    clocks.append(time.monotonic()-before)
                    compare(output,{'root':root_expected} if state=='root' else canonical[state],slice(None))
                    observed.append(output)
                compare(observed[2],observed[0],slice(None))
                repeats.append(dict(call_seconds=clocks,total_seconds=sum(clocks),exact_roundtrip=True))
            switch_records.append(dict(sequence=sequence,rows=32,repeats=repeats,median_total_seconds=float(np.median([v['total_seconds'] for v in repeats]))))
    if initial_hashes != state_hashes() or input_hash != hashlib.sha256(inputs.tobytes()).hexdigest():raise AssertionError('M1 cost changed input/model')
    import resource
    write(Path(spec['result']),dict(status='complete',arm=package['arm'],head=head_name,exact_first32_saved_output=True,
        parent_launch_to_first_checked_output_seconds=inclusive_first,child_entry_to_first_checked_output_seconds=process_first,
        loaded_first32_seconds=first_seconds,state_switches=switch_records,
        host_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        deployment=spec['deployment'],preprocessing=spec['preprocessing'],
        scope='Parent monotonic timestamp before child launch through synchronized first32 saved-coordinate check. Includes interpreter and numerical imports, actual1536D Source/PCA, state load, point placement and host return within child; excludes delivery to parent and controlled disk-cold storage. Switches use common E32-scale overview and explicit fixed named3/11 charts on32raw1536 input rows, including Source/PCA, models, feature/head/frame and host outputs. Exact return to original state, five trials. Discrete point API only; no camera interpolation, reference/index replacement or network. Eleven root/router-only products have no named-chart switch and are N/A.',
        elapsed_seconds=time.monotonic()-started))


def main(path):
    start=time.monotonic();spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True)
    try:
        source=read(checked(spec['complete_serving_binding']))['result'];source_dir=Path(spec['complete_serving_binding']['path']).parent;records={}
        root_request=read(source_dir/'retained/E32-scale-request.json')
        for key,entry in source['products'].items():
            request=read(source_dir/'retained'/(key+'-request.json'));request['result']=str(out/'retained'/(key+'-result.json'))
            request['implementation']['owner_m1_inclusive_switch_v1']=spec['sources']['owner_m1_inclusive_switch_v1']
            request['common_root_payload']=root_request['payload'];request['parent_launch_monotonic']=time.monotonic()
            req=out/'retained'/(key+'-request.json');write(req,request)
            with (out/'retained'/(key+'.log')).open('w') as log:
                subprocess.run([PYTHON,'-B','-m',MODULE+'.owner_m1_inclusive_switch_v1','--child',str(req)],stdout=log,stderr=subprocess.STDOUT,check=True)
            records[key]=dict(result=bind(request['result']),deployment=entry['deployment'])
            write(out/'progress.json',dict(completed=list(records),elapsed_seconds=time.monotonic()-start))
        write(out/'result.json',dict(status='complete',result=dict(products=records,source=spec['complete_serving_binding'],scientific=spec['scientific'],scope='Additive timing observations on all15 original actual products and all4 named-chart products; original scientific gates unchanged.'),elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--child':child(sys.argv[2])
    else:main(sys.argv[1])
