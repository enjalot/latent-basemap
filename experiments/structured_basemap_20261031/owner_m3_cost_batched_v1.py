"""Bounded original six-arm M3 cost study; no development quality or fit selection."""
from pathlib import Path
import copy
import hashlib
import os
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def cost(spec, out, np, torch):
    from . import m3_components_batched_v1 as components
    from .m3_qualification_v1 import qualify
    from .p4_training_v5 import atomic_torch_save
    from .p2_training_v4 import clone_tree
    from .owner_r4_assets_v1 import save_array
    from basemap.pumap.parametric_umap.datasets.edge_list_dataset import DeviceEdgeSampler
    started = time.monotonic()
    prepared = read(spec['source_result'])['result']
    from . import m3_qualification_v1 as fixture
    fixture.model=components
    native = qualify(torch.device('cuda:0'))
    write(out/'retained/native-cuda.json', native)
    records = {}
    device = torch.device('cuda:0')
    os.environ['ENDPOINT_REUSE'] = '1'
    os.environ['GROUPED_NEGATIVES'] = '0'
    os.environ['PER_BATCH_EDGE_THRESHOLD'] = '400000000'

    class ResidentRows:
        def __init__(self, value): self.value = value
        def index_select(self, indices): return self.value.index_select(0, indices).float()

    def canonical(model, resident):
        coordinates = torch.empty((len(resident), 3), device=device)
        model.eval()
        with torch.no_grad():
            for first in range(0, len(resident), 4096):
                x = resident[first:first+4096].float()
                if len(x) < 4096:
                    x = torch.cat((x, x[-1:].expand(4096-len(x), -1)))
                with components.batch_checks():value = model(x, trunk_amp=False)
                coordinates[first:first+4096] = value[:min(4096, len(resident)-first)]
        model.train()
        return coordinates

    for dataset in ('openalex', 'monet'):
        source = prepared['datasets'][dataset]
        load_start = time.monotonic()
        canonical_input = np.load(checked(source['canonical_input']), mmap_mode='r', allow_pickle=False)
        resident = torch.empty((1000000, 768), device=device, dtype=torch.float16)
        for first in range(0, 1000000, 4096):
            resident[first:first+4096].copy_(torch.as_tensor(np.array(canonical_input[first:first+4096], copy=True), device=device).half())
        canonical_input._mmap.close()
        graph = {k: np.load(checked(v), mmap_mode='r', allow_pickle=False) for k, v in source['graph_arrays'].items()}
        ids = np.load(checked(source['roles']['ids']), allow_pickle=False).astype(np.int64)
        source_load = time.monotonic()-load_start
        for arm in ('O6', 'A2', 'M256'):
            name = dataset+'-'+arm
            folder = out/'retained'/name
            folder.mkdir(exist_ok=True)
            model = components.PrivateMemoryMap(arm).to(device)
            model.load_state_dict(torch.load(checked(source['initializers'][arm]), map_location=device, weights_only=False)['model'])
            optimizer = components.optimizer(model)
            scaler = torch.amp.GradScaler('cuda', init_scale=65536., growth_factor=2., backoff_factor=.5, growth_interval=2000)
            sampler = DeviceEdgeSampler(ResidentRows(resident), graph['left'], graph['right'], graph['weight'], 1000000,
                pos_ratio=.1, batch_size=16384, shuffle=True, random_state=42, positive_target_mode='binary',
                weighted_edge_sampling=False, uniform_with_replacement=False, device=device)
            sampler._stash_ids = True
            sampler.configure_rank_negatives(250000, False)
            t = time.monotonic()
            coordinates = canonical(model, resident)
            direction_generator = torch.Generator(device=device).manual_seed(271028)
            direction = torch.randn(3, generator=direction_generator, device=device)
            direction = direction/direction.norm().clamp_min(1e-12)
            projection = coordinates[:, 0]*direction[0]
            projection = projection+coordinates[:, 1]*direction[1]
            projection = projection+coordinates[:, 2]*direction[2]
            order = torch.argsort(projection, stable=True)
            sampler.set_rank_order(order)
            torch.cuda.synchronize()
            rank_seconds = time.monotonic()-t
            initial_coordinates = save_array(folder/'training32-u0.npy', coordinates[:32].cpu().numpy())
            del coordinates, projection
            t = time.monotonic()
            iter(sampler)
            torch.cuda.synchronize()
            permutation_seconds = time.monotonic()-t
            edge_counts = np.zeros(source['graph_rows'], np.uint32)
            positive_counts = np.zeros(1000000, np.uint32)
            negative_counts = np.zeros(1000000, np.uint32)
            attempted = accepted = skips = 0
            chain = '0'*64
            trials = []
            name_bytes = dataset.encode()
            record = dict(source=source['producer'], initial_coordinates=initial_coordinates, source_load_seconds=source_load,
                full1M_initial_rank_projection_sort_seconds=rank_seconds, full_graph_permutation_seconds=permutation_seconds,
                precision='Trunk FP16 AMP, all other model/loss FP32; resident FP16 exactly mandatory neural-input roundtrip. Truth retains original canonical FP32.',
                complete80updates=False, trials=trials)
            records[name] = record
            write(out/'progress.json', dict(stage=name, records=records, elapsed_seconds=time.monotonic()-started))
            while accepted < 80:
                before = time.monotonic()
                if time.monotonic()-started > spec['seconds']-30:
                    record['unresolved'] = 'Finite cost ceiling reached; remaining arms/windows unmeasured, no scientific rejection.'
                    write(out/'retained/partial-costs.json', records)
                    return dict(records=records, native=native, complete_six_arm_cost=False, production_authorized=False,
                        unmeasured=[ds+'-'+a for ds in ('openalex', 'monet') for a in ('O6', 'A2', 'M256') if ds+'-'+a not in records], elapsed_seconds=time.monotonic()-started)
                cursor = sampler.pos_idx
                try:
                    x, inverse, count, labels = next(sampler)
                except StopIteration:
                    iter(sampler)
                    cursor = 0
                    x, inverse, count, labels = next(sampler)
                positives = count-14746
                edge_rows = sampler.perm[cursor:cursor+positives].cpu().numpy()
                left = sampler._last_all_src.cpu().numpy()
                right = sampler._last_all_dst.cpu().numpy()
                packed = np.empty(count, dtype=np.dtype([('left', '<i8'), ('right', '<i8'), ('edge', '<i8'), ('positive', 'u1')]))
                packed['left'] = ids[left]
                packed['right'] = ids[right]
                packed['edge'] = -1
                packed['edge'][:positives] = edge_rows
                packed['positive'] = labels.cpu().numpy().astype(np.uint8)
                digest = hashlib.sha256(b'M3-R2-events-v1\0'+len(name_bytes).to_bytes(8, 'little')+name_bytes+
                    np.asarray([attempted, accepted, 0, count], dtype='<u8').tobytes()+packed.tobytes()).hexdigest()
                optimizer.zero_grad(set_to_none=True)
                for group in optimizer.param_groups:
                    group['lr'] = components.learning_rate(accepted)
                with components.batch_checks():
                    y = model(x, trunk_amp=True)
                    loss, details = components.objective(y[inverse[:count]], y[inverse[count:]], labels.bool())
                    scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if any(p.grad is None for p in model.parameters()): raise FloatingPointError('Missing M3 parameter derivative')
                valid = bool(torch.stack([torch.isfinite(p.grad).all() for p in model.parameters()]).all())
                if valid: torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True, foreach=False)
                scaler.step(optimizer)
                scaler.update()
                attempted += 1
                if valid:
                    if not bool(torch.stack([torch.isfinite(p).all() for p in model.parameters()]).all()): raise FloatingPointError('Nonfinite saved M3 parameters')
                    np.add.at(edge_counts, edge_rows, 1)
                    np.add.at(positive_counts, np.r_[left[:positives], right[:positives]], 1)
                    np.add.at(negative_counts, np.r_[left[positives:], right[positives:]], 1)
                    chain = hashlib.sha256(bytes.fromhex(chain)+bytes.fromhex(digest)).hexdigest()
                    accepted += 1
                else: skips += 1
                torch.cuda.synchronize()
                trials.append(dict(attempted=attempted, successful=accepted, accepted=valid, seconds=time.monotonic()-before,
                    event_sha256=digest, rows=len(x), loss=float(loss), radius=float(details['radius']), fog_count=int(details['fog_negative_count'])))
                if attempted % 8 == 0:
                    write(out/'progress.json', dict(stage=name, successful_updates=accepted, attempts=attempted, records=records, elapsed_seconds=time.monotonic()-started))
                del x, y, loss, details, inverse, labels
            t = time.monotonic()
            state = dict(model=clone_tree(model.state_dict()), optimizer=clone_tree(optimizer.state_dict()), scaler=copy.deepcopy(scaler.state_dict()),
                attempted=attempted, successful=accepted, event_chain=chain, sampler_rng=sampler.gen.get_state().cpu(), positive_cursor=sampler.pos_idx,
                rank_direction=direction.cpu(), rank_order=sampler._node_at_rank.cpu(), permutation=sampler.perm.cpu(), scientific=spec['scientific'], cost_only=True)
            atomic_torch_save(folder/'restart.pt', state)
            atomic_torch_save(folder/'model.pt', dict(model=state['model'], successful_updates=accepted, cost_only=True, scientific=spec['scientific']))
            with torch.no_grad():
                fixed = resident[:4096].float()
                coords = model(fixed, trunk_amp=False)[:32].cpu().numpy()
            previous=read(checked(spec['original_cost_records'][name]))
            old=torch.load(checked(previous['checkpoint']),map_location='cpu',weights_only=False)
            def same(a,b):
                if isinstance(a,torch.Tensor):return torch.equal(a,b)
                if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
                if isinstance(a,(list,tuple)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
                return a==b
            parity={key:same(state[key],old[key]) for key in ('model','optimizer','scaler','attempted','successful','event_chain','sampler_rng','positive_cursor','rank_direction','rank_order','permutation')}
            write(folder/'original-parity.json',parity)
            record['original80update_parity']=parity
            record.update(complete80updates=True, attempts=attempted, skips=skips, successful_updates=accepted, event_chain=chain,
                checkpoint_seconds=time.monotonic()-t, checkpoint=bind(folder/'restart.pt'), model=bind(folder/'model.pt'), coordinates=save_array(folder/'training32-u80.npy', coords),
                positive_edge_counts=save_array(folder/'positive-edge-counts.npy', edge_counts), positive_endpoint_counts=save_array(folder/'positive-counts.npy', positive_counts),
                negative_endpoint_counts=save_array(folder/'negative-counts.npy', negative_counts), peak_reserved_bytes=torch.cuda.max_memory_reserved(), peak_allocated_bytes=torch.cuda.max_memory_allocated())
            # Include consumed overflow attempts in windows selected by successful cursor.
            record['steady32_seconds'] = [sum(t['seconds'] for t in trials if lo < t['successful'] <= hi)/32 for lo, hi in [(16, 48), (48, 80)]]
            write(folder/'complete.json', record)
            write(out/'progress.json', dict(completed=[n for n, v in records.items() if v.get('complete80updates')], records=records, elapsed_seconds=time.monotonic()-started))
            del model, optimizer, scaler, sampler, state, order, fixed
            torch.cuda.empty_cache()
        for value in graph.values(): value._mmap.close()
        del resident, graph
        torch.cuda.empty_cache()
    return dict(records=records, native=native, complete_six_arm_cost=all(v['complete80updates'] for v in records.values()),
        variable_seconds_per_successful_all_six=sum(max(v['steady32_seconds']) for v in records.values()), production_authorized=False,
        pending='Tail/stress, exact restart, late periodic rehearsal, full profiles/severity/uncertainty/serving/observer costs remain. No horizon selected or development quality opened.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    start = time.monotonic()
    try:
        np, torch, guard = environment(spec)
        result = cost(spec, out, np, torch)
        write(out/'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(), scientific_rejection=False, elapsed_seconds=time.monotonic()-start))
        raise


if __name__ == '__main__': main(sys.argv[1])
