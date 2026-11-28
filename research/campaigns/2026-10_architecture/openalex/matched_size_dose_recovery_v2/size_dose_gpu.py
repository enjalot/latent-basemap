"""GPU-only helpers shared by the qualification and production worker."""
import numpy as np
import torch
from size_dose_common import *
from size_dose_state import digest
from train import normalized


def setup():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.8)


def load_training(lease, check):
    ids, rows = row_roles()
    source = np.load(SOURCE, mmap_mode='r')
    vectors = torch.empty((len(ids), 768), dtype=torch.float16, device='cuda')
    for begin in range(0, len(ids), 32768):
        check()
        vectors[begin:begin+32768].copy_(torch.from_numpy(normalized(source[ids[begin:begin+32768]])))
        lease.check()
    graph = np.load(GRAPH/'neighbors.u32.npy', mmap_mode='r')
    assert graph.shape == (12000000, 15) and graph.min() >= 0 and graph.max() < 12000000
    neighbors = torch.from_numpy(np.array(graph, dtype=np.int32)).cuda()
    return source, vectors, neighbors, rows


def infer(model, source, rows, check):
    model.eval()
    blocks = []
    with torch.inference_mode():
        for begin in range(0, len(rows), 16384):
            check()
            values = torch.from_numpy(normalized(source[rows[begin:begin+16384]]).astype(np.float32)).cuda()
            blocks.append(model(values).cpu().numpy())
    coordinates = np.concatenate(blocks)
    assert coordinates.shape[0] == len(rows) and coordinates.dtype == np.float32 and np.isfinite(coordinates).all()
    return coordinates


def project_with_witness(model, source, rows, check):
    rng_before = digest([torch.get_rng_state(), torch.cuda.get_rng_state_all()])
    points = infer(model, source, rows, check)
    indices = np.array([0, 271, 249999, 250000, 1000000, 1999999, 2000000, 2004999])
    with torch.inference_mode():
        expected = model(torch.from_numpy(normalized(source[rows[indices]]).astype(np.float32)).cuda()).cpu().numpy()
    np.testing.assert_allclose(points[indices], expected, atol=1e-5, rtol=1e-5)
    assert rng_before == digest([torch.get_rng_state(), torch.cuda.get_rng_state_all()])
    model.train()
    return points, {'rows': indices.tolist(), 'max_abs_difference': float(np.max(abs(points[indices]-expected))),
                    'global_RNG_unchanged': True, 'inference': 'FP32 on normalized-half inputs; TF32 disabled'}
