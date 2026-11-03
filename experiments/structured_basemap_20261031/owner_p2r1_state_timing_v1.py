"""Fixed E-L-L-E replay of saved original P2 cost states, without quality reads."""
from pathlib import Path
import gc
import hashlib
import math
import resource
import signal
import subprocess
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def state_digest(value, np, torch):
    """Typed, length-framed content digest, independent of pickle object IDs."""
    digest = hashlib.sha256()

    def frame(tag, payload):
        digest.update(tag.encode('ascii') + b':' + str(len(payload)).encode('ascii') + b':' + payload)

    def visit(item):
        if isinstance(item, torch.Tensor):
            frame('tensor', str(item.dtype).encode('ascii'))
            visit(tuple(item.shape))
            frame('bytes', item.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(item, np.ndarray):
            frame('ndarray', item.dtype.str.encode('ascii'))
            visit(tuple(item.shape))
            frame('bytes', np.ascontiguousarray(item).tobytes())
        elif isinstance(item, dict):
            frame('dict', str(len(item)).encode('ascii'))
            for key in sorted(item, key=lambda v: (type(v).__name__, repr(v))):
                visit(key)
                visit(item[key])
        elif isinstance(item, (tuple, list)):
            frame(type(item).__name__, str(len(item)).encode('ascii'))
            for entry in item:
                visit(entry)
        elif item is None:
            frame('none', b'')
        elif isinstance(item, bool):
            frame('bool', str(item).encode('ascii'))
        elif isinstance(item, int):
            frame('int', str(item).encode('ascii'))
        elif isinstance(item, float):
            frame('float', item.hex().encode('ascii'))
        elif isinstance(item, str):
            frame('str', item.encode('utf8'))
        elif isinstance(item, bytes):
            frame('bytes', item)
        elif isinstance(item, np.generic):
            visit(np.asarray(item))
        else:
            raise TypeError('Unregistered checkpoint digest type: ' + str(type(item)))

    visit(value)
    return digest.hexdigest()


def telemetry():
    fields = ['timestamp', 'utilization.gpu', 'utilization.memory', 'memory.used',
              'clocks.current.graphics', 'clocks.current.sm', 'clocks.current.memory',
              'power.draw', 'temperature.gpu', 'pstate']
    result = {}
    for label, selected in [('device', fields), ('throttle', ['clocks_throttle_reasons.active'])]:
        try:
            value = subprocess.run(['nvidia-smi', '--query-gpu=' + ','.join(selected),
                                    '--format=csv,noheader,nounits'],
                                   capture_output=True, text=True, timeout=2)
            result[label] = dict(fields=selected, exit_code=value.returncode,
                                 stdout=value.stdout.strip(), stderr=value.stderr.strip())
        except (OSError, subprocess.TimeoutExpired) as exc:
            result[label] = dict(unavailable=str(exc))
    return result


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    (out / 'scratch').mkdir(exist_ok=True)
    started = time.monotonic()
    stop = [False]
    signal.signal(signal.SIGTERM, lambda *args: stop.__setitem__(0, True))
    blocks, terminal, events = [], {}, {}
    try:
        from .owner_p4_worker_v1 import environment
        np, torch, guard = environment(spec)
        from .owner_p2r1_long_cost_v1 import load
        from .p2r1_training_v2 import PairedRoot, exact
        if spec['block_order'] != ['E', 'L', 'L', 'E'] or spec['paired_steps_per_block'] != 24:
            raise ValueError('Only the prospectively fixed E-L-L-E96-update diagnostic is allowed')
        if spec['seconds'] != 75:
            raise ValueError('Original75-second work bound required')
        for key, field in [('prepared_binding', 'preparation_result'), ('graph_binding', 'graph_result')]:
            if str(checked(spec[key])) != spec[field]:
                raise ValueError('Original source result binding differs')
        previous = read(checked(spec['long_cost_result']))['result']
        if not previous['complete_qualification'] or previous['successful_paired_updates'] != 4608:
            raise ValueError('The completed original long cost measurement is required')
        if spec['checkpoints']['L'] != previous['checkpoint']:
            raise ValueError('Original late checkpoint identity differs')
        saved = {key: torch.load(checked(value), map_location='cpu', weights_only=False)
                 for key, value in spec['checkpoints'].items()}
        for key, count in [('E', 32), ('L', 4608)]:
            if saved[key]['accepted_steps'] != count or saved[key]['slice_size'] != 8192:
                raise ValueError('Original saved state/counter/slice differs')
            if saved[key]['identity']['scientific'] != spec['scientific']:
                raise ValueError('Original scientific identity differs')
        exact(saved['E']['identity'], saved['L']['identity'], 'same original pilot identity')
        originals = {key: state_digest(value, np, torch) for key, value in saved.items()}
        prepared, arrays, law, resident, reader, anchor, loading = load(spec, np, torch)
        complete = True
        torch.cuda.reset_peak_memory_stats()
        for index, label in enumerate(spec['block_order']):
            if stop[0] or time.monotonic() - started > spec['seconds'] - 15:
                complete = False
                break
            begin = time.monotonic()
            engine = PairedRoot(law, reader, device='cuda:0', slice_size=8192,
                                identity=saved[label]['identity'], anchor_inputs=anchor)
            engine.restore(saved[label])
            restore_seconds = time.monotonic() - begin
            before = telemetry()
            cpu_start = time.process_time()
            records = []
            for step in range(24):
                if stop[0] or time.monotonic() - started > spec['seconds'] - 8:
                    complete = False
                    break
                begin = time.monotonic()
                record = engine.step(witness=False)
                record['outer_complete_step_seconds'] = time.monotonic() - begin
                records.append(record)
            cpu_seconds = time.process_time() - cpu_start
            after = telemetry()
            current = engine.state_dict()
            current_digest = state_digest(current, np, torch)
            current_events = [r['event_sha256'] for r in records]
            repeat_exact = None
            if label in terminal and complete:
                exact(current, terminal[label], 'repeat ' + label + ' complete terminal state')
                if current_events != events[label]:
                    raise AssertionError('Repeated original event sequence differs')
                repeat_exact = True
            elif complete:
                terminal[label], events[label] = current, current_events
            if state_digest(saved[label], np, torch) != originals[label]:
                raise AssertionError('Replay mutated its immutable caller checkpoint')
            blocks.append(dict(index=index, label=label, start_accepted=saved[label]['accepted_steps'],
                               end_accepted=current['accepted_steps'], complete_steps=len(records),
                               restore_seconds=restore_seconds, steps=records,
                               pair_mean_seconds=math.fsum(r['outer_complete_step_seconds'] for r in records) / len(records) if records else None,
                               host_step_CPU_seconds=cpu_seconds, telemetry_before=before, telemetry_after=after,
                               terminal_state_sha256=current_digest, repeated_state_and_events_exact=repeat_exact,
                               replay_attempts=current['replay_attempts'] - saved[label]['replay_attempts']))
            write(out / 'progress.json', dict(blocks=blocks, elapsed_seconds=time.monotonic() - started))
            del engine, current
            gc.collect()
            if not complete:
                break
        complete = complete and len(blocks) == 4 and all(v['complete_steps'] == 24 for v in blocks)
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        result = dict(complete_diagnostic=complete, blocks=blocks, checkpoints=spec['checkpoints'],
                      input_state_digests=originals, loading=loading,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                      telemetry_children_CPU_seconds=usage.ru_utime + usage.ru_stime,
                      scientific=spec['scientific'], diagnostic=spec['diagnostic'],
                      original_cost_forecast=previous['variable_GPU_seconds_with_1p25_headroom'],
                      production_authorized=False, quality_observed=False,
                      scope='Fixed saved-state and event-span timing replay only. E/L differ in state, LR and event span. Exact repetition does not separate those causes. Short replay never automatically replaces the original max2048 forecast or changes a resource ceiling.')
        write(out / 'result.json', dict(status='complete', result=result,
                                       elapsed_seconds=time.monotonic() - started))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
                                       completed_blocks=blocks, scientific_rejection=False,
                                       elapsed_seconds=time.monotonic() - started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
