"""Fresh R1 training-only anchors, frozen role selections and exact event port."""
from pathlib import Path
import hashlib, heapq, struct, subprocess, sys, time, traceback
from .durable_common import bind, checked, read, write


def main(path):
    from .owner_p4_worker_v1 import environment
    spec = read(path); out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True); (out/'scratch').mkdir(exist_ok=True)
    started = time.monotonic()
    try:
        np, torch, guard = environment(spec)
        from .p2r1_events_v1 import RootLaw, RootStream
        from .p2r1_native_events_v1 import RootLaw as Native
        from .p2r1_components_v1 import root_pair
        from .owner_r4_assets_v1 import save_array
        from .owner_p3_serving_v1 import tensor_digest
        source = read(spec['graph_result'])['result']
        cache = read(spec['source_cache_result'])['result']
        arrays = {k: np.load(checked(v), allow_pickle=False) for k, v in source['arrays'].items()}
        canonical = np.load(checked(cache['canonical']['train_A_1000000']), mmap_mode='r', allow_pickle=False)
        role_ids = np.load(checked(cache['roles']['train_A_1000000']['ids']), allow_pickle=False)
        if not np.array_equal(role_ids[arrays['role_order']], arrays['ids']): raise AssertionError('Stable-ID permutation changed')
        selections = {}
        for tag, n in [('anchor-initialization', 64), ('source-calibration', 16384), ('training-observers', 32768)]:
            encoded = tag.encode(); prefix = b'P2-R1-selection-v1\0' + struct.pack('<QH', 2026103005, len(encoded)) + encoded
            selected = heapq.nsmallest(n, ((hashlib.sha256(prefix+struct.pack('<Q', int(i))).digest(), int(i), pos)
                                         for pos, i in enumerate(arrays['ids'])))
            positions = np.array([v[2] for v in selected], np.int64)
            selections[tag] = dict(positions=save_array(out/'retained'/(tag+'-positions.npy'), positions),
                ids=save_array(out/'retained'/(tag+'-ids.npy'), arrays['ids'][positions]), rows=n)
        pos = np.load(checked(selections['anchor-initialization']['positions']), allow_pickle=False)
        anchor_input = np.array(canonical[arrays['role_order'][pos]], copy=True)
        anchor_binding = save_array(out/'retained/anchor-canonical-input.npy', anchor_input)
        roots = dict(zip(('A', 'B'), root_pair(torch.from_numpy(anchor_input))))
        states = {}
        for arm, model in roots.items():
            state = model.state_dict(); p = out/'retained'/(arm+'-initial.pt')
            with p.open('xb') as f: torch.save(dict(model=state, arm=arm, seed=2026103001, source_ids=selections['anchor-initialization']['ids']), f)
            states[arm] = dict(model=bind(p), tensor_state_sha256=tensor_digest(state),
                parameters=sum(v.numel() for v in model.parameters()),
                shared_tensor_sha256=tensor_digest({k: v for k, v in state.items() if not k.startswith('mixer.')}))
        if states['A']['shared_tensor_sha256'] != states['B']['shared_tensor_sha256']: raise AssertionError('Common initializer mismatch')
        del roots
        # Full emitted canonical stream is authenticated in sampler order.
        digest = hashlib.sha256()
        for first in range(0, len(role_ids), 20000): digest.update(np.ascontiguousarray(canonical[arrays['role_order'][first:first+20000]]).tobytes())
        canonical._mmap.close()
        library = out/'retained/p2r1-sha-events.so'
        command = ['cc', '-O3', '-shared', '-fPIC', '-fno-fast-math', '-ffp-contract=off',
                   str(checked(spec['sources']['p2r1_sha_events_v1'])), '-o', str(library), '-lcrypto']
        process = subprocess.run(command, capture_output=True, text=True, check=True)
        write(out/'retained/build.json', dict(command=command, stdout=process.stdout, stderr=process.stderr, library=bind(library)))
        args = [arrays[k] for k in ('ids', 'a', 'b', 'weights')]
        reference = RootLaw(*args, identity=source['identity'])
        native = Native(*args, identity=source['identity'], native_library=library)
        if reference.bindings != native.bindings or reference.bindings != source['law_bindings']:
            raise AssertionError('Original CDF/graph arrays changed')
        def equal(a, b):
            if a.keys() != b.keys(): raise AssertionError('R1 event field roster')
            for key in a:
                if not (np.array_equal(a[key], b[key]) if isinstance(a[key], np.ndarray) else a[key] == b[key]):
                    raise AssertionError('R1 event difference: '+key)
        witnesses = []
        for update in (0, 1, 31, 81919, 163839, 2**48, 2**48+31):
            a, b = reference.events(update), native.events(update); equal(a, b)
            witnesses.append(dict(update=update, event_sha256=a['event_sha256']))
        sa, sb = RootStream(reference), RootStream(native)
        for _ in range(2):
            a, b = sa.next(), sb.next(); equal(a, b); sa.commit(a); sb.commit(b)
        for key in ('successful_updates', 'positive_counts', 'edge_counts', 'negative_source_neighbor_count', 'uniform_word_attempts'):
            a, b = getattr(sa, key), getattr(sb, key)
            if not (np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b): raise AssertionError('Accepted R1 counter difference')
        if sa.tape_hash.hexdigest() != sb.tape_hash.hexdigest(): raise AssertionError('R1 tape differs')
        # Tiny original positive edge is preserved even if the finite CDF cannot address it.
        tiny_args = (np.array([17,101,999],np.uint64), np.array([0,0,1],np.uint32), np.array([1,2,2],np.uint32),
                     np.array([1.,np.nextafter(np.float32(0),np.float32(1)),1.],np.float32))
        tiny = RootLaw(*tiny_args, identity={'fixture':'finite-grid'})
        fast = Native(*tiny_args, identity={'fixture':'finite-grid'}, native_library=library)
        for update in (0, 1, 81919): equal(tiny.events(update), fast.events(update))
        if tiny.cdf_metadata['zero_finite_increments'] != 1: raise AssertionError('Tiny-edge domain fixture')
        write(out/'result.json', dict(status='complete', result=dict(selections=selections, initializers=states,
            anchor_canonical_input=anchor_binding, canonical_stream_sha256=digest.hexdigest(),
            canonical_cache=cache['canonical']['train_A_1000000'], sampler_permutation=source['arrays']['role_order'],
            native_library=bind(library), exact_event_fields_and_accepted_counters=True, witnesses=witnesses,
            source_graph=bind(spec['graph_result']), original_CDF=reference.cdf_metadata, scientific=spec['scientific'],
            scope='Fresh R1 shared initialization and seed3002 counter law, no fitted outcome. All role selections trainingonly, frozen before costs/quality. R2 graph/cache bytes reused, old fitted weights neverused. Native/Python parity and original finiteCDF/exposure denominators preserved.'), elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(), scientific_rejection=False, elapsed_seconds=time.monotonic()-started)); raise


if __name__ == '__main__': main(sys.argv[1])
