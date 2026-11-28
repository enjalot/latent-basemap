"""Full six-arm checkpoint size/cost at synthetic100000-event history length.

Weights, optimizer, sampler and exposure arrays are the actual saved64 states.
The long tape is a serialization witness only, never training or exposure data.
"""
from pathlib import Path
import gc
import hashlib
import resource
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def run(spec, out, torch):
    from .p4_training_v5 import atomic_torch_save
    from .numpy_checkpoint_v1 import stream_arrays
    from .owner_m3_fast_cost_v9 import tensor_digest
    cost = read(checked(spec['native_cost']))
    if cost['status'] != 'complete' or not cost['result']['complete_six_arm_cost']:
        raise ValueError('Completed original six-arm cost required')
    result = {}
    for name, record in sorted(cost['result']['records'].items()):
        t = time.monotonic()
        state = torch.load(checked(record['checkpoint64']), map_location='cpu', weights_only=False)
        source_read_seconds = time.monotonic()-t
        template = state['tape'][-1]
        t = time.monotonic()
        state['tape'] = [dict(template, attempted=i+1, accepted_before=i, successful=i+1,
            event_sha256=hashlib.sha256(('synthetic-late-history-'+str(i)).encode()).hexdigest())
            for i in range(100000)]
        construction_seconds = time.monotonic()-t
        # Label outside the mutable original state, to preserve exactly its
        # field set and serialization shape without pretending counters match.
        t = time.monotonic()
        expected = tensor_digest(state)
        digest_seconds = time.monotonic()-t
        path = out/'scratch'/(name+'-synthetic100000.pt')
        t = time.monotonic()
        atomic_torch_save(path, stream_arrays(state))
        write_seconds = time.monotonic()-t
        t = time.monotonic()
        loaded = torch.load(path, map_location='cpu', weights_only=False)
        read_seconds = time.monotonic()-t
        t = time.monotonic()
        actual = tensor_digest(loaded)
        reload_digest_seconds = time.monotonic()-t
        if actual != expected or len(loaded['tape']) != 100000:
            raise AssertionError('Full late-size serialization round trip differs')
        result[name] = dict(source_checkpoint=record['checkpoint64'],
            original_accepted_state=64, synthetic_history_rows=100000,
            source_load_seconds=source_read_seconds, history_construction_seconds=construction_seconds,
            digest_seconds=digest_seconds, atomic_write_seconds=write_seconds,
            reload_seconds=read_seconds, reload_digest_seconds=reload_digest_seconds,
            bytes=path.stat().st_size, checkpoint=bind(path), state_sha256=expected,
            exact_serialization_round_trip=True,
            host_process_maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        write(out/'progress.json', dict(completed=list(result)))
        del state, loaded
        gc.collect()
    return dict(records=result, production_authorized=False, scientific_training=False,
        scope='CPU-only late-history serialization of full real64 mutable state and synthetic100000 tape. Does not rehearse GPU-to-host snapshot extraction, which is separately measured at native64; does not certify100000 updates, exposure or long-horizon replay.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    start = time.monotonic()
    try:
        from .owner_p4_worker_v1 import environment
        np, torch, guard = environment(spec)
        result = run(spec, out, torch)
        write(out/'result.json', dict(status='complete', result=result,
            elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc),
            traceback=traceback.format_exc(), scientific_rejection=False,
            elapsed_seconds=time.monotonic()-start))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
