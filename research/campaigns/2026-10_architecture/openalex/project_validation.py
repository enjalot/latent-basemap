"""Full-float32 inference on fixed evaluation inputs, preserving original AMP output."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from common import ROOT, sha256, write_json, disk_guard
from gpu import GpuLease
import native
from train import normalized


def run(root, arm, rows, dimension):
    fit = root / 'training' / f'{arm}-{rows}' / f'native-{dimension}d'
    receipt = json.loads((fit / 'complete.json').read_text())
    if receipt['status'] != 'complete' or sha256(fit / 'model.pt') != receipt['files']['model.pt']['sha256']:
        raise ValueError('Invalid model checkpoint')
    out = fit.parent / f'native-{dimension}d-fp32-projection'
    binding = {'parent_fit_sha256': sha256(fit / 'complete.json'), 'model_sha256': sha256(fit / 'model.pt'),
               'gather_sha256': sha256(root / 'candidate-pool/complete.json'), 'code_sha256': sha256(Path(__file__)),
               'representation': 'Same normalized fp16 inputs as training, promoted to fp32; all network operations fp32, TF32 disabled',
               'rows': 260000, 'dimension': dimension, 'evaluation_order': '250K reference, 5K validation, 5K sealed test; no scores computed',
               'reason': 'Avoid output-coordinate quantization from autocast fp16; weights and original AMP previews preserved'}
    if (out / 'complete.json').exists():
        previous = json.loads((out / 'complete.json').read_text())
        if any(previous[k] != v for k, v in binding.items()) or sha256(out / 'evaluation.f32.npy') != previous['sha256']:
            raise ValueError('Projection artifact changed')
        return previous
    out.mkdir(exist_ok=False)
    write_json(out / 'contract.json', binding)
    disk_guard(root, 2**30)
    store = np.load(root / 'candidate-pool/embeddings.f16.npy', mmap_mode='r')
    original = np.load(fit / 'evaluation.f32.npy', mmap_mode='r')
    if sha256(fit / 'evaluation.f32.npy') != receipt['files']['evaluation.f32.npy']['sha256']:
        raise ValueError('Changed original preview')
    saved = torch.load(fit / 'model.pt', map_location='cpu', weights_only=False)
    if saved['binding']['graph_complete_sha256'] != receipt['graph_complete_sha256']:
        raise ValueError('Model graph mismatch')
    started = time.monotonic()
    projected = np.lib.format.open_memmap(out / 'evaluation.f32.npy', mode='w+', dtype='<f4', shape=(260000, dimension))
    with GpuLease(f'openalex-fp32-preview-{arm}-{rows}-{dimension}d', root) as lease:
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        torch.cuda.set_per_process_memory_fraction(.5)
        model = native.make_model(dimension).eval()
        model.load_state_dict(saved['model'])
        with torch.inference_mode():
            for start in range(0, len(projected), 8192):
                block = normalized(store[start:min(start + 8192, len(projected))]).astype(np.float32)
                z = model(torch.from_numpy(block).cuda()).cpu().numpy()
                if not np.isfinite(z).all():
                    raise ValueError('Nonfinite projection')
                projected[start:start + len(z)] = z
                lease.check()
        lease.check(force=True)
    projected.flush()
    result = {**binding, 'status': 'complete', 'wall_seconds': time.monotonic() - started,
              'observed_device_peak_bytes': lease.peak_bytes, 'sha256': sha256(out / 'evaluation.f32.npy'),
              'original_amp_unique_reference_coordinates': len(np.unique(original[:250000], axis=0)),
              'fp32_unique_reference_coordinates': len(np.unique(projected[:250000], axis=0)),
              'rms_coordinate_shift': float(np.sqrt(np.mean((projected.astype(np.float64) - original)**2)))}
    write_json(out / 'complete.json', result)
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--arm', choices=['uniform', 'cluster'], default='uniform')
    p.add_argument('--rows', type=int, default=2_000_000)
    p.add_argument('--dimension', type=int, choices=[2, 3], required=True)
    a = p.parse_args()
    run(a.root, a.arm, a.rows, a.dimension)
