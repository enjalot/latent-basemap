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
        fresh_process_to_first_checked_output_seconds=fresh_to_first,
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
    from .owner_r4_worker_v2 import environment
    np, torch, guard = environment(False)
    try:
        projection = read(spec['projection_result'])['result']
        fit = read(spec['fit_result'])['result']
        if not fit['complete'] or fit['successful_updates_each'] != 163840:
            raise ValueError('Complete original production fits required')
        data = read(checked(spec['evaluation_source']))['result']
        parts = []
        for role in ('dev', 'calibration'):
            values = np.load(checked(data['roles'][role]['canonical_parent']), mmap_mode='r', allow_pickle=False)
            parts.append(np.array(values, copy=True))
            values._mmap.close()
        inputs = np.concatenate(parts)
        del parts
        if inputs.shape != (4224, 768) or inputs.dtype != np.float32:
            raise ValueError('Exact original serving input roster required')
        results = {}
        for update in (81920, 163840):
            for arm in ('L', 'S'):
                key = f'{arm}-u{update}'
                checkpoint = torch.load(checked(projection['models'][key]), map_location='cpu', weights_only=False)
                deployment = out/'retained'/f'{key}-effective.pt'
                if deployment.exists():
                    raise FileExistsError(deployment)
                torch.save(dict(effective=checkpoint['effective'], arm=arm, update=update,
                    arithmetic=spec['sources']['p3_stable_field_v1'], canonical_block_rows=4096,
                    canonical_padding='first frozen source prototype'), deployment)
                transforms = dict(ordinary=f'{key}-ordinary-t' + ('6' if arm == 'L' else 'None'))
                if arm == 'L' and update == 163840:
                    transforms.update({f'path{step}': f'{key}-ordinary-t{step}' for step in (0, 2, 4)})
                    transforms.update(clamp=f'{key}-clamp-t6', continued=f'{key}-continued-t64')
                arrays = dict(inputs=inputs)
                for name, state in transforms.items():
                    selected = []
                    for role in ('dev', 'calibration'):
                        value = np.load(checked(projection['projections'][role]['states'][state]), mmap_mode='r', allow_pickle=False)
                        selected.append(np.array(value, copy=True))
                        value._mmap.close()
                    arrays[name] = np.concatenate(selected)
                payload = out/'scratch'/f'{key}-test-payload.npz'
                with payload.open('xb') as handle:
                    np.savez(handle, **arrays)
                child_spec = out/'retained'/f'{key}-serving.json'
                result = out/'retained'/f'{key}-result.json'
                write(child_spec, dict(arm=arm, update=update, transforms=list(transforms),
                    deployment=bind(deployment), payload=bind(payload), result=str(result),
                    implementation={k: spec['sources'][k] for k in ('p3_stable_field_v1', 'p3_algebraic_v2', 'p3_components_v1', 'owner_p3_serving_v1')}))
                with (out/'retained'/f'{key}.log').open('w') as log:
                    subprocess.run([PYTHON, '-B', '-m', MODULE+'.owner_p3_serving_v1', '--child', str(child_spec)],
                        stdout=log, stderr=subprocess.STDOUT, check=True)
                results[key] = dict(result=bind(result), deployment=bind(deployment), original_checkpoint=projection['models'][key])
                write(out/'progress.json', dict(completed=list(results), elapsed_seconds=time.monotonic()-start))
        write(out/'result.json', dict(status='complete', result=dict(models=results,
            projection=bind(spec['projection_result']), scientific=spec['scientific'],
            scope='All four half/final effective artifacts in separate fresh interpreters, all available registered interventions and path states, unchanged full-reference saved coordinates. Cost measures final L/S only; no utility or promotion conclusion.'),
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
