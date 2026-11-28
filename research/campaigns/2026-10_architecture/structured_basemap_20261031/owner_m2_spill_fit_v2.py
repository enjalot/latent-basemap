"""Original three-head fit, including complete endpoint exports after a checkpoint resume.

Execution v2 changes only completion/export bookkeeping; the bound v1 pilot
remains the cost and update computation reference.
"""
from pathlib import Path
import copy
import hashlib
import json
import os
import resource
import signal
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def run(spec, out, np, torch):
    from .m2_spill_components_v1 import Head, objective, optimizer, learning_rate
    from .m2_spill_events_v1 import event
    from .owner_p1_training_v1 import atomic_torch_save
    from .owner_r4_assets_v1 import save_array
    start = time.monotonic()
    prepared = read(spec['preparation_result'])['result']
    if prepared['scientific'] != spec['scientific']:
        raise ValueError('Prepared overlap registration differs')
    source = read(checked(prepared['source']))['result']
    def array(binding): return np.load(checked(binding), allow_pickle=False)
    a, b = (array(source['graph'][k]) for k in ('a', 'b'))
    families = array(source['roles']['train']['families'])
    ids = array(source['roles']['train']['ids'])
    tables = {arm: {key: array(value) for key, value in rec['arrays'].items()}
              for arm, rec in prepared['tables'].items()}
    arms = ('B', 'T', 'O')
    if set(tables) != set(arms) or len(ids) != 1000000:
        raise ValueError('All three original full-support arms required')
    host = {key: array(prepared['normalized']['train'][key]) for key in ('h', 'yhat', 'root')}
    inputs = {key: torch.as_tensor(value, device='cuda:0') for key, value in host.items()}
    rho = torch.as_tensor(array(prepared['rho']).astype(np.float32), device='cuda:0')
    sigma = torch.tensor(prepared['statistics']['sigma'], dtype=torch.float32, device='cuda:0')
    initial = Head()
    if sum(p.numel() for p in initial.parameters()) != 21506:
        raise ValueError('Registered shared head parameter count differs')
    initial_state = {key: value.detach().clone() for key, value in initial.state_dict().items()}
    initializer_hashes = {key: hashlib.sha256(value.numpy().tobytes()).hexdigest()
                          for key, value in initial_state.items()}
    atomic_torch_save(out / 'retained/initializer.pt', dict(model=initial_state,
        scientific=spec['scientific'], tensor_sha256=initializer_hashes))
    models = {arm: copy.deepcopy(initial).to('cuda:0') for arm in arms}
    opts = {arm: optimizer(model) for arm, model in models.items()}
    positive = torch.arange(10240, device='cuda:0') < 1024
    pilot = spec['fit_mode'] == 'pilot'
    target = spec['successful_updates']
    if (pilot and not 33 <= target <= 2048) or (not pilot and target not in (16384, 65536)):
        raise ValueError('Registered pilot or common complete endpoint required')
    graph_keys = a.astype(np.int64) * len(ids) + b.astype(np.int64)
    state = {arm: dict(edge_seen=np.zeros(len(a), bool),
        expanded_event_seen=np.zeros(len(tables[arm]['edge_index']), bool),
        vertex_counts=np.zeros(len(ids), np.uint32), view_counts=np.zeros(256, np.uint64),
        statistics=dict(positive_events=0, negative_events=0, negative_attempts=0,
                        known_positive_negatives=0, same_family_negatives=0,
                        repeated_negative_occurrences_within_update=0),
        chain='0' * 64) for arm in arms}
    updates, history, exports = 0, [], {}
    stop = [False]
    signal.signal(signal.SIGTERM, lambda *args: stop.__setitem__(0, True))
    if spec.get('resume'):
        previous = torch.load(checked(spec['resume']), map_location='cpu', weights_only=False)
        if previous['scientific'] != spec['scientific'] or previous['target'] != target or previous['pilot'] != pilot or previous['preparation'] != bind(spec['preparation_result']):
            raise ValueError('Resume changed scientific identity or horizon')
        for arm in arms:
            models[arm].load_state_dict(previous['models'][arm])
            opts[arm].load_state_dict(previous['optimizers'][arm])
        updates, history, state = previous['updates'], previous['history'], previous['state']
        exports = previous.get('exports', {})
    compile_started = time.monotonic()
    def make_event(arm, cursor):
        t = tables[arm]
        return event(cursor, a, b, *(t[key] for key in
            ('edge_index', 'view', 'cdf', 'membership', 'postings', 'offsets', 'inverse')))
    make_event('B', 2**31)
    compile_seconds = time.monotonic() - compile_started
    prepare_seconds = time.monotonic() - start
    tapes = {arm: (out / 'retained' / (arm + '-accepted-packs.sha256')).open('xb', buffering=0) for arm in arms}
    fit_started = time.monotonic()
    checkpoint_seconds = 0.
    resume_parity = None
    step_times = []

    def one_step(model, opt, packed, update):
        left, right, view = packed[:3]
        indices = torch.as_tensor(np.r_[left, right], device='cuda:0')
        values = {key: value[indices] for key, value in inputs.items()}
        pair_views = torch.as_tensor(view, device='cuda:0')
        both_views = torch.cat((pair_views, pair_views))
        for group in opt.param_groups: group['lr'] = learning_rate(update)
        opt.zero_grad(set_to_none=True)
        coordinates = model(values['h'], values['yhat'], values['root'], both_views, sigma)
        loss, parts = objective(coordinates[:10240], coordinates[10240:],
            values['root'][:10240], values['root'][10240:], positive, rho[pair_views])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        return float(loss.detach()), float(norm.detach()), {key: float(value.detach()) for key, value in parts.items()}

    def checkpoint(label):
        nonlocal checkpoint_seconds
        t = time.monotonic()
        record = dict(models={arm: {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                               for arm, model in models.items()},
            optimizers={arm: copy.deepcopy(opt.state_dict()) for arm, opt in opts.items()},
            updates=updates, target=target, pilot=pilot, scientific=spec['scientific'],
            preparation=bind(spec['preparation_result']), state=state, history=history,
            exports=exports, next_event_cursor=updates)
        atomic_torch_save(out / 'retained' / (label + '.pt'), record)
        checkpoint_seconds += time.monotonic() - t

    def equal_nested(a, b):
        if isinstance(a, torch.Tensor): return torch.equal(a.detach().cpu(), b.detach().cpu())
        if isinstance(a, dict): return a.keys() == b.keys() and all(equal_nested(a[k], b[k]) for k in a)
        if isinstance(a, (tuple, list)): return len(a) == len(b) and all(equal_nested(x, y) for x, y in zip(a, b))
        return a == b

    start_update = updates
    try:
        for update in range(updates, target):
            if stop[0]:
                checkpoint('latest')
                raise InterruptedError('All three heads checkpointed at common successful cursor')
            begun = time.monotonic()
            counter = update + (2**31 if pilot else 0)
            observations = {}
            packed_for_resume = {}
            for arm in arms:
                packed = make_event(arm, counter)
                left, right, view, edge, selected_event, attempts = packed
                loss, norm, parts = one_step(models[arm], opts[arm], packed, update)
                observations[arm] = dict(loss=loss, gradient_norm=norm, **parts)
                digest = hashlib.sha256(left.tobytes() + right.tobytes() + view.tobytes()).digest()
                state[arm]['chain'] = hashlib.sha256(bytes.fromhex(state[arm]['chain']) + digest).hexdigest()
                tapes[arm].write(digest)
                state[arm]['edge_seen'][edge] = True
                state[arm]['expanded_event_seen'][selected_event] = True
                np.add.at(state[arm]['vertex_counts'], left[:1024], 1)
                np.add.at(state[arm]['vertex_counts'], right[:1024], 1)
                np.add.at(state[arm]['view_counts'], view[:1024], 1)
                low, high = np.minimum(left[1024:], right[1024:]), np.maximum(left[1024:], right[1024:])
                keys = low * len(ids) + high
                where = np.searchsorted(graph_keys, keys)
                valid = where < len(graph_keys)
                known = np.zeros(len(keys), bool)
                known[valid] = graph_keys[where[valid]] == keys[valid]
                stats = state[arm]['statistics']
                stats['positive_events'] += 1024
                stats['negative_events'] += 9216
                stats['negative_attempts'] += int(attempts)
                stats['known_positive_negatives'] += int(known.sum())
                stats['same_family_negatives'] += int((families[left[1024:]] == families[right[1024:]]).sum())
                stats['repeated_negative_occurrences_within_update'] += len(keys) - len(np.unique(left[1024:] * len(ids) + right[1024:]))
                if pilot and update == 32: packed_for_resume[arm] = packed
            torch.cuda.synchronize()
            updates = update + 1
            elapsed = time.monotonic() - begun
            step_times.append(elapsed)
            if pilot or updates <= 16 or updates % 1024 == 0:
                history.append(dict(update=updates, arms=observations, triple_step_seconds=elapsed,
                                    learning_rate=learning_rate(update)))
            if pilot and updates == 32:
                checkpoint('resume-probe-u32')
            if pilot and updates == 33:
                previous = torch.load(out / 'retained/resume-probe-u32.pt', map_location='cpu', weights_only=False)
                resume_parity = {}
                for arm in arms:
                    restored = Head().to('cuda:0')
                    restored.load_state_dict(previous['models'][arm])
                    restored_opt = optimizer(restored)
                    restored_opt.load_state_dict(previous['optimizers'][arm])
                    one_step(restored, restored_opt, packed_for_resume[arm], update)
                    same_model = equal_nested(restored.state_dict(), models[arm].state_dict())
                    same_optimizer = equal_nested(restored_opt.state_dict(), opts[arm].state_dict())
                    if not same_model or not same_optimizer:
                        raise AssertionError('Actual serialized32-to33 model/optimizer resume differs: ' + arm)
                    resume_parity[arm] = dict(model_exact=same_model, optimizer_exact=same_optimizer)
                    del restored, restored_opt
            if updates % 2048 == 0 or updates == target:
                checkpoint('latest')
                progress = dict(successful_updates_each=updates, required_updates_each=target,
                    elapsed_seconds=time.monotonic() - fit_started, last=history[-1], pid=os.getpid(),
                    skipped_updates=0, complete=updates == target)
                write(out / 'progress.json', progress)
                print(json.dumps(progress), flush=True)
            if not pilot and updates in (16384, 65536):
                for arm, model in models.items():
                    p = out / 'retained' / f'{arm}-u{updates}.pt'
                    atomic_torch_save(p, dict(model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        arm=arm, updates=updates, scientific=spec['scientific'], preparation=bind(spec['preparation_result'])))
                    exports[f'{arm}-u{updates}'] = bind(p)
                checkpoint('checkpoint-u' + str(updates))
        # A stop may occur after saving the endpoint cursor but before exporting
        # its named heads. Materialize that registered endpoint on completion,
        # including when a resume begins at the already completed cursor.
        if not pilot:
            for arm, model in models.items():
                name = f'{arm}-u{updates}'
                if name not in exports:
                    path = out / 'retained' / (name + '.pt')
                    atomic_torch_save(path, dict(model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        arm=arm, updates=updates, scientific=spec['scientific'], preparation=bind(spec['preparation_result'])))
                    exports[name] = bind(path)
        coordinates = {}
        core = array(prepared['routes']['train']['core'])
        for arm, model in models.items():
            if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
                raise FloatingPointError('Nonfinite exported head: ' + arm)
            p = out / 'retained' / (arm + '-model.pt')
            atomic_torch_save(p, dict(model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                arm=arm, updates=updates, scientific=spec['scientific'], preparation=bind(spec['preparation_result']), pilot=pilot))
            exports[arm] = bind(p)
            placed = host['root'][:128].copy()
            with torch.no_grad():
                for row in range(128):
                    if core[row] >= 0:
                        v = torch.tensor([int(core[row])], device='cuda:0', dtype=torch.int64)
                        placed[row] = model(inputs['h'][row:row + 1], inputs['yhat'][row:row + 1],
                            inputs['root'][row:row + 1], v, sigma).cpu().numpy()[0]
            if not np.isfinite(placed).all(): raise FloatingPointError('Nonfinite canonical exported coordinates')
            coordinates[arm] = save_array(out / 'retained' / (arm + '-canonical-train-first128.npy'), placed)
        exposures = {}
        for arm in arms:
            vertices = tables[arm]['eligible_endpoints']
            eligible = tables[arm]['eligible_unique_edges']
            exposures[arm] = dict(eligible_unique_edges=len(eligible), distinct_edges_seen=int(state[arm]['edge_seen'][eligible].sum()),
                expanded_edge_view_events=len(tables[arm]['edge_index']),
                distinct_expanded_events_seen=int(state[arm]['expanded_event_seen'].sum()),
                eligible_positive_vertices=len(vertices), positive_vertices_seen=int((state[arm]['vertex_counts'][vertices] > 0).sum()),
                positive_vertex_fraction=float((state[arm]['vertex_counts'][vertices] > 0).mean()), statistics=state[arm]['statistics'])
        checkpoint('latest')
        window = step_times[min(16, len(step_times) // 2):] if step_times else [record['triple_step_seconds'] for record in history]
        if not window:
            raise ValueError('No measured update history available in completed checkpoint')
        return dict(scientific=spec['scientific'], preparation=bind(spec['preparation_result']), pilot=pilot,
            successful_updates_each=updates, required_updates_each=target, skipped_updates=0,
            updates_this_invocation=updates-start_update, resumed_from=spec.get('resume'),
            timing_from_prior_checkpoint=not bool(step_times),
            initializer=bind(out / 'retained/initializer.pt'), initializer_tensor_hashes=initializer_hashes,
            trainable_parameters_each=21506, exports=exports, canonical_training_coordinates=coordinates,
            history=history, exposures=exposures, resume_parity=resume_parity,
            event_hash_chains={arm: state[arm]['chain'] for arm in arms},
            accepted_tapes={arm: bind(out / 'retained' / (arm + '-accepted-packs.sha256')) for arm in arms},
            latest=bind(out / 'retained/latest.pt'), prepare_seconds=prepare_seconds,
            compile_seconds=compile_seconds, fit_seconds=time.monotonic() - fit_started,
            checkpoint_seconds=checkpoint_seconds, triple_step_p90_seconds=float(np.quantile(window, .9, method='higher')),
            triple_step_mean_seconds=float(np.mean(window)),
            resources=dict(peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                           peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
                           max_host_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            scope='Separate B/T/O heads, same initializer and Philox variates but different eligible event tables. All original common horizons and65536cosine unchanged. Pilot state never initializes production; complete scoring/serving follow saved fits.')
    finally:
        for tape in tapes.values(): tape.close()


def main(path):
    from .owner_p4_worker_v1 import environment
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    (out / 'scratch').mkdir(exist_ok=True)
    start = time.monotonic()
    try:
        np, torch, guard = environment(spec)
        result = run(spec, out, np, torch)
        write(out / 'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic() - start))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
            scientific_rejection=False, elapsed_seconds=time.monotonic() - start))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
