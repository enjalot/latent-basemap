"""Checkpointed real-corpus native 2D/3D fit on a qualified directed k15 graph."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import time

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
import numpy as np
import torch

from common import ROOT, GIB, disk_guard, sha256, write_json
from gpu import GpuLease
import native


def normalized(values):
    x = np.array(values, dtype=np.float32, copy=True)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite model input')
    return x.astype(np.float16)


def save_checkpoint(path, payload):
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    with temporary.open('rb') as f:
        os.fsync(f.fileno())
    temporary.replace(path)


def run(root, rows, dimension, name=None, stop_after=None, arm='uniform'):
    graph_root = root / 'training' / f'{arm}-{rows}' / 'graph'
    graph = json.loads((graph_root / 'complete.json').read_text())
    if graph['status'] != 'passed' or graph['rows'] != rows:
        raise ValueError('A qualified graph is required')
    for filename in ['store_rows.u32.npy', 'neighbors.u32.npy']:
        if sha256(graph_root / filename) != graph['files'][filename]['sha256']:
            raise ValueError(f'Changed graph input: {filename}')
    if graph['qualified_selection_sha256'] != sha256(root / 'qualified-selection/complete.json'):
        raise ValueError('Graph selection changed')
    source = root / 'candidate-pool'
    if graph['vector_gather_sha256'] != sha256(source / 'complete.json'):
        raise ValueError('Vector gather manifest changed')
    gathered = json.loads((source / 'complete.json').read_text())
    if sha256(source / 'embeddings.f16.npy') != gathered['files']['embeddings.f16.npy']['sha256']:
        raise ValueError('Vector bytes changed since graph construction')
    updates = 15000 * rows // 2_000_000
    out = graph_root.parent / (name or f'native-{dimension}d')
    out.mkdir(exist_ok=True)
    binding = {'schema': 'openalex-native-fit-v1', 'dimension': dimension, 'rows': rows,
               'arm': arm, 'updates': updates, 'model_seed': 20261014, 'sampler_seed': 2026101401,
               'graph_complete_sha256': sha256(graph_root / 'complete.json'), 'recipe': native.CONFIG,
               'code_sha256': {p.name: sha256(p) for p in [Path(__file__), Path(native.__file__),
                   Path(native.__file__).resolve().parents[2] / 'basemap/pumap/parametric_umap/models/mlp.py']},
               'torch_version': torch.__version__, 'cuda_version': torch.version.cuda,
               'determinism': 'deterministic torch algorithms; TF32 disabled; cuBLAS :4096:8',
               'training_indices': 'graph/store_rows.u32.npy indexes shared candidate-pool vector store',
               'model_inputs': 'CPU numpy float32 L2 normalization, cast fp16; same conversion for inference',
               'final_projection_population': 125130657}
    contract_path = out / 'contract.json'
    if contract_path.exists():
        if json.loads(contract_path.read_text()) != binding:
            raise ValueError('Refusing resume under changed code, data, environment or recipe')
    else:
        write_json(contract_path, binding)
    if (out / 'complete.json').exists():
        return json.loads((out / 'complete.json').read_text())
    checkpoint_path = out / 'checkpoint.pt'
    disk_guard(root, GIB)
    stop_requested = False
    def stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    started = time.monotonic()
    history, successful, overflows, prior_fit_seconds = [], 0, 0, 0.
    input_store = np.load(source / 'embeddings.f16.npy', mmap_mode='r')
    ids = np.load(graph_root / 'store_rows.u32.npy', mmap_mode='r')
    with GpuLease(f'openalex-fit-{arm}-{rows}-{dimension}d', root) as lease:
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(.80)
        vectors = torch.empty((rows, 768), dtype=torch.float16, device='cuda')
        for start in range(0, rows, 32768):
            block = normalized(input_store[ids[start:start + 32768]])
            vectors[start:start + len(block)].copy_(torch.from_numpy(block))
            lease.check()
        neighbors = torch.from_numpy(np.array(np.load(graph_root / 'neighbors.u32.npy', mmap_mode='r'), dtype=np.int32)).cuda()
        model = native.make_model(dimension, binding['model_seed'])
        optimizer = native.optimizer_for(model)
        scaler = torch.amp.GradScaler('cuda', init_scale=1024)
        generator = torch.Generator(device='cuda').manual_seed(binding['sampler_seed'])
        if checkpoint_path.exists():
            saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            if saved['binding'] != binding:
                raise ValueError('Checkpoint input or recipe binding changed')
            model.load_state_dict(saved['model'])
            optimizer.load_state_dict(saved['optimizer'])
            scaler.load_state_dict(saved['scaler'])
            generator.set_state(saved['generator'])
            torch.set_rng_state(saved['cpu_rng'])
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
            successful, overflows = saved['successful_updates'], saved['overflow_retries']
            prior_fit_seconds = saved['fit_seconds']
        invocation_start_step = successful
        fit_started = time.monotonic()
        last_report = fit_started
        def checkpoint():
            torch.cuda.synchronize()
            save_checkpoint(checkpoint_path, {'binding': binding, 'model': model.state_dict(),
                'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(), 'generator': generator.get_state(),
                'cpu_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
                'successful_updates': successful, 'overflow_retries': overflows,
                'fit_seconds': prior_fit_seconds + time.monotonic() - fit_started})
        def progress(status, stats=None):
            lease.check(force=True)
            elapsed = time.monotonic() - fit_started
            speed = (successful - invocation_start_step) / max(elapsed, 1e-6)
            result = {'status': status, 'dimension': dimension, 'rows': rows, 'successful_updates': successful,
                      'target_updates': updates, 'overflow_retries': overflows,
                      'invocation_fit_seconds': elapsed, 'fit_seconds': prior_fit_seconds + elapsed,
                      'updates_per_second': speed, 'remaining_fit_seconds_at_current_speed': (updates - successful) / speed if speed else None,
                      'observed_device_peak_bytes': lease.peak_bytes, 'torch_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                      'free_disk_gib': disk_guard(root) / GIB, 'updated_utc': datetime.now(timezone.utc).isoformat()}
            if stats:
                result.update(stats)
            write_json(out / 'progress.json', result)
            with (out / 'history.jsonl').open('a') as f:
                f.write(json.dumps(result) + '\n')
            print(json.dumps(result), flush=True)
        progress('training')
        while successful < updates:
            if stop_requested or (stop_after is not None and successful >= stop_after):
                checkpoint()
                progress('checkpointed')
                return {'status': 'checkpointed', 'successful_updates': successful, 'path': str(out)}
            stats = native.step(model, optimizer, scaler, vectors, native.sample(neighbors, generator))
            successful += 1
            overflows += stats['overflow_retries']
            history.append(stats['loss'])
            if successful % 1000 == 0:
                checkpoint()
            if time.monotonic() - last_report >= 10 or successful == updates:
                progress('training', {**stats, 'mean_loss_since_report': float(np.mean(history))})
                history.clear()
                last_report = time.monotonic()
            lease.check()
        checkpoint()
        fit_seconds = prior_fit_seconds + time.monotonic() - fit_started
        model.eval()
        save_checkpoint(out / 'model.pt', {'binding': binding, 'model': {k: v.cpu() for k, v in model.state_dict().items()},
                                            'successful_updates': successful})
        projection_started = time.monotonic()
        projected = np.lib.format.open_memmap(out / 'evaluation.f32.npy', mode='w+', dtype='<f4', shape=(260_000, dimension))
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
            for start in range(0, len(projected), 16384):
                block = normalized(input_store[start:min(start + 16384, len(projected))])
                z = model(torch.from_numpy(block).cuda()).float().cpu().numpy()
                if not np.isfinite(z).all():
                    raise ValueError('Nonfinite held-out projection')
                projected[start:start + len(z)] = z
                lease.check()
        projected.flush()
        progress('complete')
        state_sha = native.state_hash(model)
    result = {**binding, 'status': 'complete', 'successful_updates': successful, 'overflow_retries': overflows,
              'fit_seconds': fit_seconds, 'invocation_wall_seconds': time.monotonic() - started,
              'evaluation_projection_seconds': time.monotonic() - projection_started,
              'evaluation_rows': 260000, 'projection_order': '250K reference, then 5K validation, then 5K sealed test; not scored here',
              'model_state_sha256': state_sha, 'observed_device_peak_bytes': lease.peak_bytes,
              'torch_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'files': {n: {'sha256': sha256(out / n), 'bytes': (out / n).stat().st_size} for n in ['model.pt', 'checkpoint.pt', 'evaluation.f32.npy']},
              'quality_status': 'unmeasured; held-out comparison and cluster-aware arm pending',
              'completed_utc': datetime.now(timezone.utc).isoformat()}
    write_json(out / 'complete.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--rows', type=int, default=2_000_000)
    p.add_argument('--dimension', type=int, choices=[2, 3], required=True)
    p.add_argument('--name')
    p.add_argument('--stop-after', type=int)
    a = p.parse_args()
    print(json.dumps(run(a.root, a.rows, a.dimension, a.name, a.stop_after)), flush=True)
