"""Bounded owner M3 qualification and six-arm cost, never a scientific fit.

The unchanged scientific identities are in the queue. Every attempted update,
compile, checkpoint and replay is paid. Missing original consumer costs remain
explicit; this task cannot by itself authorize production.
"""
from pathlib import Path
import copy
import gc
import hashlib
import json
import os
import random
import resource
import subprocess
import sys
import time
import traceback

from .durable_common import bind, checked, read, write


def configure(out):
    for key in ('TORCHINDUCTOR_COMPILE_THREADS', 'MAX_JOBS'):
        os.environ[key] = '1'
    os.environ['TORCHINDUCTOR_CACHE_DIR'] = str(out/'scratch/inductor')
    os.environ['TRITON_CACHE_DIR'] = str(out/'scratch/triton')
    os.environ['ENDPOINT_REUSE'] = '1'
    os.environ['GROUPED_NEGATIVES'] = '0'
    os.environ['PER_BATCH_EDGE_THRESHOLD'] = '400000000'


def compile_counts():
    from torch._dynamo.utils import counters
    return {str(group): {str(key): int(value) for key, value in values.items()}
            for group, values in counters.items()}


def tensor_digest(value):
    import numpy as np
    import torch
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            array = item.detach().cpu().contiguous().numpy()
            digest.update(b'tensor'+str(item.dtype).encode()+str(tuple(item.shape)).encode())
            digest.update(memoryview(array).cast('B'))
        elif isinstance(item, np.ndarray):
            digest.update(b'array'+item.dtype.str.encode()+str(item.shape).encode())
            digest.update(memoryview(np.ascontiguousarray(item)).cast('B'))
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                digest.update(repr(key).encode()); visit(item[key])
        elif isinstance(item, (tuple, list)):
            digest.update(type(item).__name__.encode())
            for member in item: visit(member)
        else:
            digest.update(repr(item).encode())

    visit(value)
    return digest.hexdigest()


class Trial:
    """Actual original sampler, schedule, loss and full mutable state."""
    def __init__(self, source, arm, dataset, np, torch):
        from . import m3_components_fast_v5 as components
        from basemap.pumap.parametric_umap.datasets.edge_list_dataset import DeviceEdgeSampler
        self.np, self.torch, self.components = np, torch, components
        self.source, self.arm, self.dataset = source, arm, dataset
        self.device = torch.device('cuda:0')
        start = time.monotonic()
        values = np.load(checked(source['canonical_input']), mmap_mode='r', allow_pickle=False)
        self.resident = torch.empty((1000000, 768), device=self.device, dtype=torch.float16)
        for first in range(0, 1000000, 4096):
            self.resident[first:first+4096].copy_(torch.from_numpy(np.array(values[first:first+4096], copy=True)).to(self.device).half())
        values._mmap.close()
        graph = {key: np.load(checked(value), mmap_mode='r', allow_pickle=False)
                 for key, value in source['graph_arrays'].items()}
        self.ids = np.load(checked(source['roles']['ids']), allow_pickle=False).astype(np.int64)

        class Rows:
            def __init__(self, value): self.value = value
            def index_select(self, indices): return self.value.index_select(0, indices).float()

        self.sampler = DeviceEdgeSampler(Rows(self.resident), graph['left'], graph['right'], graph['weight'], 1000000,
            pos_ratio=.1, batch_size=16384, shuffle=True, random_state=42, positive_target_mode='binary',
            weighted_edge_sampling=False, uniform_with_replacement=False, device=self.device)
        self.sampler._stash_ids = True
        self.sampler.configure_rank_negatives(250000, False)
        for value in graph.values(): value._mmap.close()
        self.model = components.PrivateMemoryMap(arm).to(self.device)
        self.model.load_state_dict(torch.load(checked(source['initializers'][arm]), map_location=self.device, weights_only=False)['model'])
        self.optimizer = components.optimizer(self.model)
        self.scaler = torch.amp.GradScaler('cuda', init_scale=65536., growth_factor=2., backoff_factor=.5, growth_interval=2000)
        self.direction_generator = torch.Generator(device=self.device).manual_seed(271028)
        self.direction = None
        self.edge_counts = np.zeros(source['graph_rows'], np.uint32)
        self.positive_counts = np.zeros(1000000, np.uint32)
        self.negative_counts = np.zeros(1000000, np.uint32)
        self.attempted_edge_counts = np.zeros(source['graph_rows'], np.uint32)
        self.attempted_positive_counts = np.zeros(1000000, np.uint32)
        self.attempted_negative_counts = np.zeros(1000000, np.uint32)
        self.attempted = self.accepted = self.skips = self.rank_version = 0
        self.chain = '0'*64
        self.tape = []
        self.source_load_seconds = time.monotonic()-start

    def canonical(self, rows):
        torch = self.torch
        coordinates = torch.empty((len(rows), 3), device=self.device)
        self.model.eval()
        with torch.no_grad():
            for first in range(0, len(rows), 4096):
                x = rows[first:first+4096].float()
                count = len(x)
                if count < 4096:
                    x = torch.cat((x, x[-1:].expand(4096-count, -1)))
                with self.components.batch_checks():
                    y = self.model(x, trunk_amp=False)
                coordinates[first:first+count] = y[:count]
        self.model.train()
        return coordinates

    def rank(self):
        torch = self.torch
        start = time.monotonic()
        coordinates = self.canonical(self.resident)
        self.direction_generator.manual_seed(271028+self.rank_version)
        direction = torch.randn(3, generator=self.direction_generator, device=self.device)
        self.direction = direction/direction.norm().clamp_min(1e-12)
        projection = coordinates[:, 0]*self.direction[0]
        projection = projection+coordinates[:, 1]*self.direction[1]
        projection = projection+coordinates[:, 2]*self.direction[2]
        self.sampler.set_rank_order(torch.argsort(projection, stable=True))
        torch.cuda.synchronize()
        return time.monotonic()-start

    def step(self):
        np, torch = self.np, self.torch
        before = time.monotonic()
        cursor = self.sampler.pos_idx
        try:
            x, inverse, count, labels = next(self.sampler)
        except StopIteration:
            iter(self.sampler)
            cursor = 0
            x, inverse, count, labels = next(self.sampler)
        positives = count-14746
        edge_rows = self.sampler.perm[cursor:cursor+positives].cpu().numpy()
        left = self.sampler._last_all_src.cpu().numpy()
        right = self.sampler._last_all_dst.cpu().numpy()
        packed = np.empty(count, dtype=np.dtype([('left', '<i8'), ('right', '<i8'), ('edge', '<i8'), ('positive', 'u1')]))
        packed['left'], packed['right'], packed['edge'] = self.ids[left], self.ids[right], -1
        packed['edge'][:positives] = edge_rows
        packed['positive'] = labels.cpu().numpy().astype(np.uint8)
        name = self.dataset.encode()
        digest = hashlib.sha256(b'M3-R2-events-v1\0'+len(name).to_bytes(8, 'little')+name+
            np.asarray([self.attempted, self.accepted, self.rank_version, count], dtype='<u8').tobytes()+packed.tobytes()).hexdigest()
        accepted_before = self.accepted
        self.optimizer.zero_grad(set_to_none=True)
        for group in self.optimizer.param_groups:
            group['lr'] = self.components.learning_rate(self.accepted)
        with self.components.batch_checks():
            y = self.model(x, trunk_amp=True)
            loss, details = self.components.objective(y[inverse[:count]], y[inverse[count:]], labels.bool())
            self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        with torch.no_grad():
            distances = torch.linalg.vector_norm(y[inverse[:count]].detach()-y[inverse[count:]].detach(), dim=1)
            fog = (~labels.bool()) & (distances >= .1*details['radius']) & (distances <= .4*details['radius'])
            if int(fog.sum()) != int(details['fog_negative_count']):
                raise AssertionError('Recomputed observational fog differs')
            weights = torch.where(labels.bool(), torch.ones(count, device=self.device), torch.full((count,), .5**.75, device=self.device))+fog.float()
            weight_hash = hashlib.sha256(weights.cpu().numpy().astype('<f4', copy=False).tobytes()).hexdigest()
        np.add.at(self.attempted_edge_counts, edge_rows, 1)
        np.add.at(self.attempted_positive_counts, np.r_[left[:positives], right[:positives]], 1)
        np.add.at(self.attempted_negative_counts, np.r_[left[positives:], right[positives:]], 1)
        if any(p.grad is None for p in self.model.parameters()):
            raise FloatingPointError('Missing M3 derivative')
        valid = bool(torch.stack([torch.isfinite(p.grad).all() for p in self.model.parameters()]).all())
        gradient_norm = None
        if valid:
            gradient_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True, foreach=False))
        scale_before = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.attempted += 1
        if valid:
            if not bool(torch.stack([torch.isfinite(p).all() for p in self.model.parameters()]).all()):
                raise FloatingPointError('Nonfinite M3 saved parameters')
            np.add.at(self.edge_counts, edge_rows, 1)
            np.add.at(self.positive_counts, np.r_[left[:positives], right[:positives]], 1)
            np.add.at(self.negative_counts, np.r_[left[positives:], right[positives:]], 1)
            self.chain = hashlib.sha256(bytes.fromhex(self.chain)+bytes.fromhex(digest)).hexdigest()
            self.accepted += 1
        else:
            self.skips += 1
        torch.cuda.synchronize()
        event = dict(attempted=self.attempted, accepted_before=accepted_before, successful=self.accepted,
            accepted=valid, seconds=time.monotonic()-before, event_sha256=digest,
            rows=len(x), positives=positives, loss=float(loss), radius=float(details['radius']),
            fog_count=int(details['fog_negative_count']), effective_weights_fp32_sha256=weight_hash,
            gradient_norm=gradient_norm, learning_rate=self.optimizer.param_groups[0]['lr'],
            scaler_before=scale_before, scaler_after=self.scaler.get_scale())
        # Timing is observational and is excluded from exact replay state.
        self.tape.append({k: v for k, v in event.items() if k != 'seconds'})
        return event

    def state(self):
        from .p2_training_v4 import clone_tree
        torch = self.torch
        return dict(model=clone_tree(self.model.state_dict()), optimizer=clone_tree(self.optimizer.state_dict()),
            scaler=copy.deepcopy(self.scaler.state_dict()), attempted=self.attempted, accepted=self.accepted,
            skips=self.skips, chain=self.chain, tape=copy.deepcopy(self.tape), rank_version=self.rank_version,
            sampler_rng=self.sampler.gen.get_state().cpu(), sampler_inject_rng=self.sampler._inject_gen.get_state().cpu(),
            sampler_batch_no=self.sampler.batch_no, positive_cursor=self.sampler.pos_idx,
            permutation=self.sampler.perm.cpu(), rank_order=self.sampler._node_at_rank.cpu(),
            rank_direction=self.direction.cpu(), rank_rng=self.direction_generator.get_state().cpu(),
            edge_counts=self.edge_counts.copy(), positive_counts=self.positive_counts.copy(), negative_counts=self.negative_counts.copy(),
            attempted_edge_counts=self.attempted_edge_counts.copy(),
            attempted_positive_counts=self.attempted_positive_counts.copy(),
            attempted_negative_counts=self.attempted_negative_counts.copy(),
            torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(self.device),
            numpy_rng=self.np.random.get_state(), python_rng=random.getstate())

    def restore(self, state):
        torch = self.torch
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.scaler.load_state_dict(state['scaler'])
        for key in ('attempted', 'accepted', 'skips', 'chain', 'rank_version'):
            setattr(self, key, state[key])
        self.tape = copy.deepcopy(state['tape'])
        self.sampler.gen.set_state(state['sampler_rng'])
        self.sampler._inject_gen.set_state(state['sampler_inject_rng'])
        self.sampler.batch_no = state['sampler_batch_no']
        self.sampler.pos_idx = state['positive_cursor']
        self.sampler.perm = state['permutation'].to(self.device)
        self.sampler.set_rank_order(state['rank_order'].to(self.device))
        self.direction = state['rank_direction'].to(self.device)
        self.direction_generator.set_state(state['rank_rng'])
        for key in ('edge_counts', 'positive_counts', 'negative_counts',
                    'attempted_edge_counts', 'attempted_positive_counts', 'attempted_negative_counts'):
            setattr(self, key, state[key].copy())
        torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state(state['cuda_rng'], self.device)
        self.np.random.set_state(state['numpy_rng'])
        random.setstate(state['python_rng'])


def resume_child(request_path):
    request = read(request_path)
    spec = read(request['spec'])
    out = Path(spec['output'])
    configure(out)
    from .owner_p4_worker_v1 import environment
    np, torch, guard = environment(spec)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch._dynamo.config.recompile_limit = 64
    torch._dynamo.config.fail_on_recompile_limit_hit = True
    started = time.monotonic()
    source = read(spec['source_result'])['result']['datasets'][request['dataset']]
    trial = Trial(source, request['arm'], request['dataset'], np, torch)
    state = torch.load(checked(request['checkpoint']), map_location='cpu', weights_only=False)
    trial.restore(state)
    del state
    actual = trial.canonical(trial.resident[:4096])[:32].cpu().numpy()
    expected = np.load(checked(request['coordinates']), allow_pickle=False)
    if not np.array_equal(actual, expected):
        raise AssertionError('Fresh-process canonical checkpoint output differs')
    first_checked_ns = time.monotonic_ns()
    before = compile_counts()
    traces = []
    while trial.accepted < 72:
        traces.append(trial.step())
    state = trial.state()
    digest = tensor_digest(state)
    write(request['result'], dict(status='passed' if digest == request['expected72'] else 'failed',
        expected_candidate_full_state_digest=request['expected72'],
        complete_state_field_digests={k: tensor_digest(v) for k, v in state.items()},
        exact_candidate_full_state_digest=digest,
        first_checked_monotonic_ns=first_checked_ns, child_seconds=time.monotonic()-started,
        replay_trials=traces, compile_before=before, compile_after=compile_counts(),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        host_process_maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    if digest != request['expected72']:
        raise AssertionError('Fresh-process complete candidate replay differs; field digests persisted')


def cost(spec, spec_path, out, np, torch):
    from . import m3_components_fast_v5 as components
    from . import m3_qualification_v1 as fixture
    from .m3_fast_qualification_v6 import full_model_cases, detached_field_case
    from .p4_training_v5 import atomic_torch_save
    from .numpy_checkpoint_v1 import stream_arrays
    from .owner_r4_assets_v1 import save_array
    started = time.monotonic()
    fixture.model = components  # Fixture-local binding; original reference classes stay untouched.
    records, native, same_input = {}, {}, {}
    prepared = read(spec['source_result'])['result']
    device = torch.device('cuda:0')

    def progress(stage):
        write(out/'progress.json', dict(stage=stage, elapsed_seconds=time.monotonic()-started,
            records=records, native=native, same_input=same_input, compiler=compile_counts()))

    def remaining():
        return spec['seconds']-30-(time.monotonic()-started)

    def finish():
        complete = len(records) == 6 and all(v.get('complete160updates') and v.get('fresh_process_replay', {}).get('passed') and not v.get('fresh_process_replay_pending', False) for v in records.values())
        return dict(records=records, native=native, same_input=same_input,
            complete_six_arm_cost=complete,
            variable_seconds_per_successful_all_six=sum(max(v['steady64_seconds']) for v in records.values()) if complete else None,
            production_authorized=False, qualified_training_identity=False,
            unmeasured_original_paths=['Complete stored-source/PCA serving boundary and index/payload costs',
                'Original 24 full-reference profiles and 8 auxiliary panels, full tie/severity/inverse scoring and 65536-family-resample costs',
                'Late-size tape/checkpoint witness and complete scientific consumer forecast',
                'Any arm/path lacking an explicit complete record below'],
            elapsed_seconds=time.monotonic()-started,
            scope='Cost/qualification only; no horizon selected or development geometry opened.')

    cpu_result = read(checked(spec['native_cpu_result']))
    if cpu_result['status'] != 'complete' or cpu_result['result']['native']['status'] != 'passed':
        raise ValueError('Original native CPU qualification is incomplete')
    native['cpu'] = cpu_result['result']['native']
    for backend in ('cuda:0',):
        progress('native-'+backend)
        t = time.monotonic()
        native[backend] = (read(checked(spec['native_cuda_result'])) if spec.get('native_cuda_result')
                           else fixture.qualify(torch.device(backend)))
        if native[backend]['status'] != 'passed': raise ValueError('Native CUDA prerequisite failed')
        if spec.get('native_cuda_result'):
            native[backend]['reused_from'] = spec['native_cuda_result']
            native[backend]['new_binding_read_seconds'] = time.monotonic()-t
        else:
            native[backend]['seconds'] = time.monotonic()-t
        write(out/'retained'/('native-'+backend.replace(':', '-')+'.json'), native[backend])
        if remaining() < 60: return finish()
    for dataset in ('openalex', 'monet'):
        source = prepared['datasets'][dataset]
        progress('same-input-'+dataset)
        t = time.monotonic()
        if dataset in spec.get('same_input_results', {}):
            same_input[dataset] = read(checked(spec['same_input_results'][dataset]))
            if not all(item['passed'] for arm in same_input[dataset]['full_models'].values()
                       for item in arm['candidate32'].values()):
                raise ValueError('Saved same-input candidate gate failed')
            same_input[dataset]['reused_from'] = spec['same_input_results'][dataset]
        else:
            same_input[dataset] = dict(full_models=full_model_cases(source, device),
                seconds=time.monotonic()-t)
            write(out/'retained'/('same-input-'+dataset+'.json'), same_input[dataset])
            same_input[dataset]['detached_field'] = detached_field_case(source, device)
            same_input[dataset]['seconds'] = time.monotonic()-t
        write(out/'retained'/('same-input-'+dataset+'.json'), same_input[dataset])
        failed = [(arm, key) for arm, values in same_input[dataset]['full_models'].items()
                  for key, item in values['candidate32'].items() if not item['passed']]
        field_failed = [(name, key) for name, values in same_input[dataset]['detached_field'].items()
                        if name.startswith('candidate') for key, item in values.items() if not item['passed']]
        if failed or field_failed:
            raise AssertionError('Same-state gates failed; completed measurements persisted: '+repr(dict(full_model=failed, detached_field=field_failed)))
        gc.collect(); torch.cuda.empty_cache()
        if remaining() < 90: return finish()
        for arm in ('O6', 'A2', 'M256'):
            name = dataset+'-'+arm
            folder, scratch = out/'retained'/name, out/'scratch'/name
            folder.mkdir(exist_ok=True); scratch.mkdir(exist_ok=True)
            if name in spec.get('reuse_arm_records', {}):
                previous = spec['reuse_arm_records'][name]
                record = read(checked(previous['record']))
                if not record.get('complete160updates') or record.get('successful_updates') != 160:
                    raise ValueError('Cannot reuse incomplete original cost windows: '+name)
                if record['source'] != source['producer']:
                    raise ValueError('Reused cost source differs: '+name)
                record['reused_from'] = previous['record']
                records[name] = record
                if not record.get('fresh_process_replay', {}).get('passed'):
                    request = read(checked(previous['fresh_request']))
                    request.update(spec=str(spec_path), result=str(folder/'fresh-replay.json'))
                    write(folder/'fresh-request.json', request)
                    progress('reused-cost-fresh-replay-'+name)
                    parent_before = time.monotonic_ns()
                    with (folder/'fresh.log').open('w') as log:
                        subprocess.run([sys.executable, '-B', '-m', spec['worker_module'],
                            '--resume-child', str(folder/'fresh-request.json')], stdout=log, stderr=subprocess.STDOUT,
                            pass_fds=(int(os.environ['BASEMAP_GPU_LEASE_FD']),), check=True,
                            timeout=max(1, remaining()-15))
                    parent_after = time.monotonic_ns()
                    child = read(folder/'fresh-replay.json')
                    record['fresh_process_replay'] = dict(result=bind(folder/'fresh-replay.json'),
                        passed=child['exact_candidate_full_state_digest'] == request['expected72'],
                        parent_before_Popen_ns=parent_before, parent_after_exit_ns=parent_after,
                        inclusive_first_checked_seconds=(child['first_checked_monotonic_ns']-parent_before)/1e9,
                        entire_child_seconds=(parent_after-parent_before)/1e9)
                    if not record['fresh_process_replay']['passed']:
                        raise AssertionError('Reused checkpoint full-state replay differs: '+name)
                    record['fresh_process_replay_pending'] = False
                write(folder/'complete.json', record)
                progress('complete-reused-'+name)
                if remaining() < 90: return finish()
                continue
            record = dict(complete160updates=False, trials=[], source=source['producer'])
            records[name] = record
            progress('load-'+name)
            trial = Trial(source, arm, dataset, np, torch)
            record['source_load_seconds'] = trial.source_load_seconds
            record['full1M_initial_rank_seconds'] = trial.rank()
            t = time.monotonic(); iter(trial.sampler); torch.cuda.synchronize()
            record['full_graph_permutation_seconds'] = time.monotonic()-t
            record['compile_after_initial_rank'] = compile_counts()
            while trial.accepted < 160:
                if remaining() < 30:
                    record['unresolved'] = 'Bounded task ceiling; this is not a scientific finding.'
                    progress('bounded-partial-'+name)
                    return finish()
                record['trials'].append(trial.step())
                if trial.accepted == 64 and record['trials'][-1]['accepted']:
                    t = time.monotonic()
                    state64 = trial.state()
                    atomic_torch_save(scratch/'restart64.pt', stream_arrays(state64))
                    record['checkpoint64'] = bind(scratch/'restart64.pt')
                    record['checkpoint64_seconds'] = time.monotonic()-t
                    coords64 = save_array(folder/'canonical32-u64.npy', trial.canonical(trial.resident[:4096])[:32].cpu().numpy())
                    # Serving may trace a graph; candidate RNG state remains the saved training state.
                    trial.restore(state64)
                    del state64
                if trial.accepted == 72 and record['trials'][-1]['accepted']:
                    t = time.monotonic()
                    state72 = trial.state()
                    expected72 = tensor_digest(state72)
                    record['complete72_digest'] = expected72
                    record['complete72_field_digests'] = {k: tensor_digest(v) for k, v in state72.items()}
                    trial.restore(torch.load(scratch/'restart64.pt', map_location='cpu', weights_only=False))
                    replay = []
                    while trial.accepted < 72: replay.append(trial.step())
                    got = tensor_digest(trial.state())
                    if got != expected72:
                        write(folder/'same-process-replay-failure.json', dict(expected72=expected72, actual72=got,
                            expected_fields=record['complete72_field_digests'],
                            actual_fields={k: tensor_digest(v) for k, v in trial.state().items()}, trials=replay))
                        raise AssertionError('Recreated same-process candidate replay differs: '+name)
                    record['same_process_replay'] = dict(passed=True, digest=got, trials=replay, seconds=time.monotonic()-t)
                    # Keep the original continuous state; replay attempts are separately paid.
                    trial.restore(state72)
                    del state72
                    gc.collect(); torch.cuda.empty_cache()
                    request = dict(spec=str(spec_path), dataset=dataset, arm=arm, checkpoint=record['checkpoint64'],
                        coordinates=coords64, expected72=expected72, result=str(folder/'fresh-replay.json'))
                    write(folder/'fresh-request.json', request)
                    record['fresh_process_replay_pending'] = True
                if trial.attempted % 8 == 0: progress(name)
            record.update(complete160updates=True, attempts=trial.attempted, skipped=trial.skips,
                successful_updates=trial.accepted, event_chain=trial.chain)
            record['steady64_seconds'] = [sum(v['seconds'] for v in record['trials'] if lo <= v['accepted_before'] < hi)/64
                                           for lo, hi in ((32, 96), (96, 160))]
            atomic_torch_save(folder/'model-u160.pt', dict(model=trial.state()['model'], accepted=160,
                numerical_identity=spec['numerical_identity'], scientific=spec['scientific'], cost_only=True))
            record['model'] = bind(folder/'model-u160.pt')
            coords = trial.canonical(trial.resident[:4096]).cpu()
            record['coordinates'] = save_array(folder/'canonical4096-u160.npy', coords.numpy())
            checks = []
            for count in (1, 32, 1024, 4096):
                t = time.monotonic(); actual = trial.canonical(trial.resident[:count]).cpu()
                if not torch.equal(actual, coords[:count]): raise AssertionError('Canonical serving batch parity failed')
                checks.append(dict(rows=count, seconds=time.monotonic()-t, exact=True))
            record['serving'] = checks
            t = time.monotonic(); trial.rank_version += 1
            record['synthetic29813_rank_refresh_seconds'] = trial.rank()
            record['rank_refresh_scope'] = 'Actual full1M projection/sort using u160 weights, structural clock29813 rehearsal only.'
            iter(trial.sampler); torch.cuda.synchronize()
            record['permutation_refresh_seconds_including_rank'] = time.monotonic()-t
            tail = trial.sampler.n_pos % trial.sampler.num_pos
            trial.sampler.pos_idx = trial.sampler.n_pos-(tail or trial.sampler.num_pos)
            record['actual_graph_tail_trial'] = trial.step()
            if record['actual_graph_tail_trial']['positives'] != (tail or trial.sampler.num_pos):
                raise AssertionError('Actual graph tail not exercised')
            t = time.monotonic()
            trial.optimizer.zero_grad(set_to_none=True)
            with components.batch_checks():
                y = trial.model(trial.resident[:32768].float(), trunk_amp=True)
                labels = torch.arange(16384, device=device) < 1638
                loss, detail = components.objective(y[:16384], y[16384:], labels)
                trial.scaler.scale(loss).backward()
            trial.scaler.unscale_(trial.optimizer)
            finite = bool(torch.stack([torch.isfinite(p.grad).all() for p in trial.model.parameters()]).all())
            if finite: torch.nn.utils.clip_grad_norm_(trial.model.parameters(), 1., error_if_nonfinite=True, foreach=False)
            trial.scaler.step(trial.optimizer); trial.scaler.update(); torch.cuda.synchronize()
            record['synthetic32768_unique_endpoint_stress'] = dict(rows=32768, seconds=time.monotonic()-t,
                finite_gradients=finite, scope='Synthetic distinct endpoints, original1638/14746 occurrence loss; disposable cost state after ordinary160 updates and actual tail.')
            record.update(compile_after=compile_counts(), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(), host_process_maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
            write(folder/'complete.json', record)
            del y, loss, detail, trial, coords
            gc.collect(); torch.cuda.empty_cache()
            import ctypes
            ctypes.CDLL(None).malloc_trim(0)
            progress('fresh-replay-after-parent-release-'+name)
            fds = (int(os.environ['BASEMAP_GPU_LEASE_FD']),)
            parent_before = time.monotonic_ns()
            with (folder/'fresh.log').open('w') as log:
                subprocess.run([sys.executable, '-B', '-m', spec['worker_module'],
                    '--resume-child', str(folder/'fresh-request.json')], stdout=log, stderr=subprocess.STDOUT,
                    pass_fds=fds, check=True, timeout=max(1, remaining()-15))
            parent_after = time.monotonic_ns()
            child = read(folder/'fresh-replay.json')
            record['fresh_process_replay'] = dict(result=bind(folder/'fresh-replay.json'),
                passed=child['exact_candidate_full_state_digest'] == expected72,
                parent_before_Popen_ns=parent_before, parent_after_exit_ns=parent_after,
                inclusive_first_checked_seconds=(child['first_checked_monotonic_ns']-parent_before)/1e9,
                entire_child_seconds=(parent_after-parent_before)/1e9)
            record['compile_after_replay'] = compile_counts()
            record['fresh_process_replay_pending'] = False
            write(folder/'complete.json', record)
            progress('complete-'+name)
            if remaining() < 90: return finish()
    return finish()


def main(path):
    spec_path = Path(path).resolve()
    spec = read(spec_path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    configure(out)
    start = time.monotonic()
    try:
        from .owner_p4_worker_v1 import environment
        np, torch, guard = environment(spec)
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch._dynamo.config.recompile_limit = 64
        torch._dynamo.config.fail_on_recompile_limit_hit = True
        if spec['operation'] == 'native_cpu':
            from . import m3_components_fast_v5 as components
            from . import m3_qualification_v1 as fixture
            fixture.model = components
            native = fixture.qualify(torch.device('cpu'))
            write(out/'retained/native-cpu.json', native)
            result = dict(native=native, compiler=compile_counts(), production_authorized=False,
                host_process_maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        else:
            result = cost(spec, spec_path, out, np, torch)
        write(out/'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
            scientific_rejection=False, elapsed_seconds=time.monotonic()-start))
        raise


if __name__ == '__main__':
    if sys.argv[1] == '--resume-child': resume_child(sys.argv[2])
    else: main(sys.argv[1])
