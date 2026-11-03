"""Matched 100K-to-200K cosine-rate branch; original constant-rate runs remain frozen."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import time
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
import numpy as np
import torch

from common import ROOT, disk_guard, sha256, write_json
from gpu import GpuLease
import native
from train import normalized, save_checkpoint

CAMPAIGN = ROOT / 'research/fidelity-20261017'


def run(dimension, target, name=None, stop_at=None, project=True):
    contract_path = CAMPAIGN / 'anneal-contract.json'
    campaign = json.loads(contract_path.read_text())
    deadline = datetime.fromisoformat(campaign['deadline_utc'].replace('Z', '+00:00')).timestamp()
    if not 100000 < target <= 200000 or dimension not in [2, 3]:
        raise ValueError('Invalid dose target')
    parent = CAMPAIGN / f'dose/constant-{dimension}d/u0100000'
    receipt = json.loads((parent / 'complete.json').read_text())
    if receipt['status'] != 'complete' or receipt['completed_total'] != 100000:
        raise ValueError('Unqualified 100K checkpoint')
    primary_code = json.loads((CAMPAIGN / 'code-v1/manifest.json').read_text())
    if receipt['worker_sha256'] != primary_code['campaign_dose.py'] or receipt['campaign_contract_sha256'] != sha256(CAMPAIGN / 'contract.json'):
        raise ValueError('Parent is not the registered constant-rate trajectory')
    if sha256(parent / 'checkpoint.pt') != receipt['files']['checkpoint.pt']:
        raise ValueError('Parent checkpoint changed')
    original = json.loads((ROOT / f'training/uniform-2000000/native-{dimension}d/complete.json').read_text())
    for filename in ['train.py', 'native.py']:
        if sha256(Path(__file__).with_name(filename)) != original['code_sha256'][filename]:
            raise ValueError('Original training code changed')
    model_source = Path('/home/enjalot/code/latent-basemap/basemap/pumap/parametric_umap/models/mlp.py')
    if sha256(model_source) != original['code_sha256']['mlp.py']:
        raise ValueError('Model architecture changed')
    graph = ROOT / 'training/uniform-2000000/graph'
    gr = json.loads((graph / 'complete.json').read_text())
    for filename in ['store_rows.u32.npy', 'neighbors.u32.npy']:
        if sha256(graph / filename) != gr['files'][filename]['sha256']:
            raise ValueError('Graph changed')
    source_path = ROOT / 'candidate-pool/embeddings.f16.npy'
    source_receipt = json.loads((ROOT / 'candidate-pool/complete.json').read_text())
    if sha256(source_path) != source_receipt['files']['embeddings.f16.npy']['sha256']:
        raise ValueError('Source vectors changed')
    out = CAMPAIGN / 'anneal' / (name or f'cosine-{dimension}d')
    out.mkdir(parents=True, exist_ok=True)
    binding = {'dimension': dimension, 'parent_total_updates': 100000,
               'maximum_total_updates': 200000, 'support_rows': 2000000,
               'campaign_contract_sha256': sha256(contract_path),
               'parent_checkpoint_sha256': receipt['files']['checkpoint.pt'],
               'graph_sha256': sha256(graph / 'complete.json'),
               'worker_sha256': sha256(Path(__file__)),
               'recipe': {**native.CONFIG, 'optimizer': 'AdamW cosine LR continuation; AMP fp16; clip gradient norm1'},
               'learning_rate_schedule': 'cosine3e-4 to3e-5 over100000 accepted updates; all other settings unchanged',
               'torch_version': torch.__version__, 'cuda_version': torch.version.cuda}
    if (out / 'contract.json').exists() and json.loads((out / 'contract.json').read_text()) != binding:
        raise ValueError('Continuation binding changed')
    write_json(out / 'contract.json', binding)
    snapshot = out / f'u{target:07d}'
    if (snapshot / 'complete.json').exists():
        return
    disk_guard(ROOT, 2**30)
    requested = False
    def stop(*args):
        nonlocal requested
        requested = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    source = np.load(source_path, mmap_mode='r')
    ids = np.load(graph / 'store_rows.u32.npy')
    started = time.monotonic()
    checkpoint = out / 'checkpoint.pt'
    with GpuLease(f'openalex-anneal-{out.name}-{target}', ROOT) as lease:
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(.8)
        vectors = torch.empty((2000000, 768), dtype=torch.float16, device='cuda')
        for begin in range(0, len(ids), 32768):
            end = min(begin + 32768, len(ids))
            vectors[begin:end] = torch.from_numpy(normalized(source[ids[begin:end]])).cuda()
        neighbors = torch.from_numpy(np.array(np.load(graph / 'neighbors.u32.npy'), dtype=np.int32)).cuda()
        model = native.make_model(dimension)
        optimizer = native.optimizer_for(model)
        scaler = torch.amp.GradScaler('cuda', init_scale=1024)
        generator = torch.Generator(device='cuda')
        own = checkpoint.exists()
        saved = torch.load(checkpoint if own else parent / 'checkpoint.pt', map_location='cpu', weights_only=False)
        if own and saved['binding'] != binding:
            raise ValueError('Checkpoint binding changed')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler'])
        generator.set_state(saved['generator'])
        torch.set_rng_state(saved['cpu_rng'])
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
        completed = saved['completed_total'] if own else 100000
        overflows = saved['overflow_retries']
        if completed > target:
            raise ValueError('Cannot recreate an older missing milestone')
        initial = completed
        del saved
        def save():
            torch.cuda.synchronize()
            save_checkpoint(checkpoint, {'binding': binding, 'model': model.state_dict(),
                'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(),
                'generator': generator.get_state(), 'cpu_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state_all(), 'completed_total': completed,
                'overflow_retries': overflows})
        last = fit_start = time.monotonic()
        while completed < target:
            if requested or time.time() >= deadline or (stop_at is not None and completed >= stop_at):
                save()
                write_json(out / 'progress.json', {'status': 'checkpointed', 'completed_total': completed,
                    'target': target, 'deadline_reached': time.time() >= deadline,
                    'updated_utc': datetime.now(timezone.utc).isoformat()})
                return
            phase = (completed - 100000) / 99999
            rate = 3e-5 + .5 * (3e-4 - 3e-5) * (1 + math.cos(math.pi * phase))
            if not 3e-5 <= rate <= 3e-4:
                raise ValueError('Invalid scheduled learning rate')
            for group in optimizer.param_groups:
                group['lr'] = rate
            stats = native.step(model, optimizer, scaler, vectors, native.sample(neighbors, generator))
            stats['learning_rate'] = rate
            completed += 1
            overflows += stats['overflow_retries']
            if completed % 5000 == 0:
                save()
            if time.monotonic() - last >= 15:
                progress = {'status': 'training', 'completed_total': completed, 'target': target,
                    'segment_updates': completed - initial, 'segment_seconds': time.monotonic() - fit_start,
                    'updates_per_second': (completed - initial) / (time.monotonic() - fit_start),
                    'overflow_retries_total': overflows, 'updated_utc': datetime.now(timezone.utc).isoformat(), **stats}
                write_json(out / 'progress.json', progress)
                print(json.dumps(progress), flush=True)
                last = time.monotonic()
            lease.check()
        save()
        fit_seconds = time.monotonic() - fit_start
        snapshot.mkdir(exist_ok=True)
        if (snapshot / 'checkpoint.pt').exists():
            raise ValueError('Unaccounted partial snapshot; preserve for audit')
        os.link(checkpoint, snapshot / 'checkpoint.pt')
        save_checkpoint(snapshot / 'model.pt', {'binding': binding, 'completed_total': completed,
            'model': {k: v.cpu() for k, v in model.state_dict().items()}})
        if project:
            model.eval()
            points = np.empty((255000, dimension), dtype=np.float32)
            with torch.inference_mode():
                for begin in range(0, len(points), 16384):
                    end = min(begin + 16384, len(points))
                    batch = normalized(source[begin:end]).astype(np.float32)
                    points[begin:end] = model(torch.from_numpy(batch).cuda()).cpu().numpy()
                    lease.check()
            if not np.isfinite(points).all():
                raise ValueError('Nonfinite validation coordinates')
            np.save(snapshot / 'evaluation.f32.npy', points)
        lease.check(force=True)
    result = {**binding, 'status': 'complete', 'completed_total': completed,
        'segment_start_updates': initial, 'segment_successful_updates': completed - initial,
        'fit_seconds': fit_seconds, 'total_segment_seconds': time.monotonic() - started,
        'overflow_retries_total': overflows, 'peak_device_bytes': lease.peak_bytes,
        'completed_utc': datetime.now(timezone.utc).isoformat(), 'final_test_queries_used': False,
        'files': {p.name: sha256(p) for p in snapshot.iterdir() if p.suffix in ['.pt', '.npy']}}
    write_json(snapshot / 'complete.json', result)
    write_json(out / 'progress.json', {'status': 'milestone_complete', 'completed_total': completed,
        'receipt': str(snapshot / 'complete.json'), 'updated_utc': result['completed_utc']})
    print(json.dumps({'status': 'milestone_complete', 'updates': completed,
                      'fit_seconds': fit_seconds, 'snapshot': str(snapshot)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dimension', type=int, choices=[2, 3], required=True)
    parser.add_argument('--target', type=int, required=True)
    parser.add_argument('--name')
    parser.add_argument('--stop-at', type=int)
    parser.add_argument('--no-project', action='store_true')
    args = parser.parse_args()
    run(args.dimension, args.target, args.name, args.stop_at, not args.no_project)
