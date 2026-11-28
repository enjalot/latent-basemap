"""Fresh-process serving of frozen P3 effective artifacts after complete fits.

The child needs only the effective artifact and a test payload of already
registered canonical inputs. Source rows and training caches are not model
dependencies. Fixed4096 padding, including continued/clamped diagnostics, is
identical to the saved complete-reference projection path.
"""
from pathlib import Path
import hashlib
import subprocess
import sys
import time
import traceback
from .durable_common import bind, checked, read, write, PYTHON, MODULE


def tensor_digest(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        digest.update(name.encode() + b'\0')
        digest.update(str((str(value.dtype), tuple(value.shape))).encode() + b'\0')
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def child(spec_path):
    began = time.monotonic()
    spec = read(spec_path)
    from .owner_r4_worker_v2 import environment
    np, torch, guard = environment(True)
    from . import p3_stable_field_v1 as model
    for binding in spec['implementation'].values():
        checked(binding)
    checkpoint = torch.load(checked(spec['deployment']), map_location='cpu', weights_only=False)
    effective = checkpoint['effective']
    loading = time.monotonic()
    raw = model.initial_pair(effective['common.prototypes'], effective['common.temperatures'])[0 if spec['arm'] == 'L' else 1]
    release = raw.export_effective()
    release.load_state_dict(effective)
    release.to('cuda:0').eval().requires_grad_(False)
    del raw, effective
    torch.cuda.synchronize()
    construction_transfer_seconds = time.monotonic() - loading
    state_before = tensor_digest(release.state_dict())
    with np.load(checked(spec['payload']), allow_pickle=False) as payload:
        inputs = np.array(payload['inputs'], copy=True)
        expected = {key: np.array(payload[key], copy=True) for key in spec['transforms']}
    input_before = hashlib.sha256(inputs.tobytes()).hexdigest()

    def project(values, all_transforms=True):
        result = {key: [] for key in spec['transforms'] if all_transforms or key == 'ordinary'}
        with torch.no_grad():
            for first in range(0, len(values), 4096):
                count = min(4096, len(values) - first)
                padded = release.common.prototypes[0].expand(4096, -1).clone()
                padded[:count] = torch.from_numpy(np.array(values[first:first+count], copy=True)).to('cuda:0')
                with model.batch_checks():
                    distances = model.source_distances(padded, release.common.prototypes)
                    state, details = release(padded, distances=distances)
                result['ordinary'].append(state[:count].cpu().numpy())
                if all_transforms and spec['arm'] == 'L':
                    for step in (0, 2, 4):
                        key = 'path' + str(step)
                        if key in result:
                            result[key].append(details['path'][step][:count].cpu().numpy())
                    for intervention in ('clamp', 'continued'):
                        if intervention in result:
                            with model.batch_checks():
                                state, _ = release(padded, distances=distances, intervention=intervention)
                            result[intervention].append(state[:count].cpu().numpy())
        torch.cuda.synchronize()
        return {key: np.concatenate(value) for key, value in result.items()}

    def compare(observed, positions):
        for key, values in observed.items():
            target = expected[key][positions]
            if values.shape != target.shape or not np.array_equal(values.view(np.uint32), target.view(np.uint32)):
                raise ValueError('Fresh trained canonical state differs: ' + key)

    first = time.monotonic()
    observed = project(inputs[:32], False)
    compare(observed, slice(0, 32))
    first32_seconds = time.monotonic() - first
    first_checked_monotonic_ns = time.monotonic_ns()
    fresh_to_first = time.monotonic() - began
    full = project(inputs)
    compare(full, slice(None))
    checks = []
    for size in (1, 2, 17, 127, 128, 511, 512, 513, 4095, 4096, 4097):
        positions = ((np.arange(size, dtype=np.int64) * 17) % 4097)[::-1].copy()
        compare(project(inputs[positions]), positions)
        checks.append(dict(rows=size, distinct_rows=int(len(np.unique(positions))), exact=True))
    # Reload the serialized artifact after mixed arrivals, with no carried state.
    loaded = torch.load(checked(spec['deployment']), map_location='cpu', weights_only=False)
    release.load_state_dict(loaded['effective'])
    compare(project(inputs[-128:]), slice(-128, None))
    warm = {}
    if spec['update'] == 163840:
        for count in (1, 32, 256, 1024):
            repeats = []
            for _ in range(5):
                started = time.monotonic()
                values = project(inputs[:count], False)
                repeats.append(time.monotonic() - started)
                compare(values, slice(0, count))
            warm[str(count)] = dict(repeats_seconds=repeats, median_seconds=float(np.median(repeats)))
    if state_before != tensor_digest(release.state_dict()) or input_before != hashlib.sha256(inputs.tobytes()).hexdigest():
        raise ValueError('Serving mutated model or input state')
    tensor_bytes = sum(v.numel() * v.element_size() for v in loaded['effective'].values())
    write(Path(spec['result']), dict(status='complete', arm=spec['arm'], update=spec['update'],
        artifact=spec['deployment'], serialized_bytes=Path(checked(spec['deployment'])).stat().st_size,
        effective_tensor_bytes=tensor_bytes, effective_state_sha256=state_before,
        child_function_entry_to_first_checked_output_seconds=fresh_to_first,
        first_checked_monotonic_ns=first_checked_monotonic_ns,
        construction_and_transfer_seconds=construction_transfer_seconds, first32_seconds=first32_seconds,
        warm=warm, exact_saved_state_parity=True, exact_reload_parity=True,
        batch_reorder_duplicate_checks=checks, transforms=spec['transforms'],
        model_and_input_purity=True, tested_rows=4224,
        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        runtime=dict(torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(0)),
        scope='Fresh interpreter per half/final L/S effective artifact. Inputs are frozen dev4096 plus calibration128. Full35D exact state verification implies hidden32/display3 parity. Final warm latency includes host canonical768 input copy, transfer, fixed4096 pad, source-prototype distances, complete model, host35 output and synchronization. No reference lookup, batch adaptation or fitted per-request layout. Source encoder, source normalization, browser and disk-cold loading unmeasured; OS page cache uncontrolled.',
        elapsed_seconds=time.monotonic()-began))


def main(path):
    start = time.monotonic()
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    try:
        prior = read(checked(spec['prior_serving_result']))['result']
        results = {}
        for key, saved in prior['models'].items():
            original = Path(spec['prior_serving_result']['path']).parent/'retained'/(key+'-serving.json')
            request = read(original)
            if request['deployment'] != saved['deployment']:
                raise ValueError('Exact previously qualified effective artifact required')
            checked(request['payload'])
            checked(request['deployment'])
            result = out/'retained'/(key+'-child-result.json')
            request['result'] = str(result)
            request['implementation'] = dict(request['implementation'], owner_p3_inclusive_serving_v1=spec['sources']['owner_p3_inclusive_serving_v1'])
            child_spec = out/'retained'/(key+'-serving.json')
            write(child_spec, request)
            with (out/'retained'/(key+'.log')).open('w') as log:
                parent_before_Popen_ns = time.monotonic_ns()
                process = subprocess.Popen([PYTHON, '-B', '-m', MODULE+'.owner_p3_inclusive_serving_v1', '--child', str(child_spec)],
                                           stdout=log, stderr=subprocess.STDOUT)
                returncode = process.wait()
                parent_after_exit_ns = time.monotonic_ns()
            if returncode:
                raise RuntimeError('Fresh child failed: '+key+' returncode '+str(returncode))
            observed = read(result)
            checkpoint = observed['first_checked_monotonic_ns']
            if not parent_before_Popen_ns <= checkpoint <= parent_after_exit_ns or observed['status'] != 'complete':
                raise AssertionError('Shared host monotonic clock or complete child evidence invalid')
            results[key] = dict(child_result=bind(result), original_serving=saved['result'],
                deployment=saved['deployment'], original_request=bind(original), child_request=bind(child_spec),
                parent_before_Popen_ns=parent_before_Popen_ns, child_first_checked_monotonic_ns=checkpoint,
                parent_after_exit_ns=parent_after_exit_ns, child_pid=process.pid,
                inclusive_parent_launch_to_first_checked_output_seconds=(checkpoint-parent_before_Popen_ns)/1e9,
                entire_child_wall_seconds=(parent_after_exit_ns-parent_before_Popen_ns)/1e9,
                exact_qualified_payload_and_model=True)
            write(out/'progress.json', dict(complete_models=list(results)))
        if len(results) != 4:
            raise AssertionError('Both original arms and half/final artifacts required')
        write(out/'result.json', dict(status='complete', result=dict(models=results,
            original_serving=spec['prior_serving_result'],
            scope='Four fresh processes. Timer begins immediately before parent Popen and ends at the child first complete synchronized32-row output after exact expected-state comparison. Linux monotonic clock shared across processes. Includes interpreter/module initialization and input/model authentication, load, construction/transfer, canonical768 placement and checking. Original registered boundary unchanged; no source encoder/normalization, disk-cold OS cache, browser or latency-distribution claim. Original full batch/reorder/reload/purity checks repeated. No retraining.'),
            elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
            scientific_rejection=False, elapsed_seconds=time.monotonic()-start))
        raise


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--child':
        child(sys.argv[2])
    else:
        main(sys.argv[1])
