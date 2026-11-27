"""CPU qualification of row roles and the prospective production inference path."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
import ast
import json
import resource
import sys
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from affinity_study_common import (C, ROOT, checked, read, sha256, write_json, now,
    row_roles, original_projection, resource_check, cases)
from affinity_study_inference import infer_rows
import native

STUDY = C/'affinity-training-runtime-v1'


def run():
    started = time.monotonic()
    deadline = time.time()+120
    if (STUDY/'complete.json').exists() or (STUDY/'error.json').exists():
        raise FileExistsError('Preserve previous runtime qualification')
    plan = read(STUDY/'contract.json')
    manifest = Path(__file__).with_name('manifest.json')
    checked(manifest, plan['manifest_sha256'])
    for name, digest in read(manifest).items():
        checked(Path(__file__).with_name(name), digest)
        ast.parse(Path(__file__).with_name(name).read_text())
    for name, digest in plan['input_sha256'].items():
        resource_check(deadline, cpu_rss_gib=4)
        checked(Path(name), digest)
    torch.set_num_threads(4)
    if torch.cuda.is_initialized():
        raise ValueError('CPU qualification initialized CUDA')
    training, evaluation = row_roles()
    assert len(cases()) == 8 and len(set(cases())) == 8
    np.testing.assert_array_equal(original_projection(evaluation[:, None])[:, 0], np.arange(255000))
    chosen = np.array([0, 271, 249999, 250000, 1999999, 2000000, 2000271, 2004999])
    shared = np.array([0, 1, 2, 5, 6, 7])
    old_positions = np.array([0, 271, 249999, 250000, 250271, 254999])
    source = np.load(ROOT/'candidate-pool/embeddings.f16.npy', mmap_mode='r')
    results = {}
    for dimension in [2, 3]:
        resource_check(deadline, cpu_rss_gib=4)
        parent = C/f'dose/constant-{dimension}d/u0200000'
        receipt = read(parent/'complete.json')
        checked(parent/'checkpoint.pt', receipt['files']['checkpoint.pt'])
        checked(parent/'evaluation.f32.npy', receipt['files']['evaluation.f32.npy'])
        saved = torch.load(parent/'checkpoint.pt', map_location='cpu', weights_only=False)
        if saved['completed_total'] != 200000:
            raise ValueError('Wrong parent dose')
        model = native.make_model(dimension, device='cpu')
        model.load_state_dict(saved['model'])
        before = native.state_hash(model)
        points = infer_rows(model, source, evaluation[chosen], batch_size=8)
        rebatched = infer_rows(model, source, evaluation[chosen], batch_size=3)
        expected = np.load(parent/'evaluation.f32.npy', mmap_mode='r')[old_positions]
        np.testing.assert_allclose(points, rebatched, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(points[shared], expected, atol=1e-5, rtol=1e-5)
        if not model.training or native.state_hash(model) != before:
            raise ValueError('Inference changed model state or did not restore training mode')
        results[str(dimension)] = {'status': 'passed', 'dense_witness_rows': chosen.tolist(),
            'old_GPU_coordinate_witnesses': len(shared), 'rebatched_CPU_witnesses': len(chosen),
            'old_GPU_max_absolute_error': float(np.max(abs(points[shared]-expected))),
            'rebatched_CPU_max_absolute_error': float(np.max(abs(points-rebatched))),
            'model_state_unchanged': True, 'training_mode_restored': True,
            'parent_receipt_sha256': sha256(parent/'complete.json')}
        del model, saved
    if torch.cuda.is_initialized():
        raise ValueError('CPU qualification initialized CUDA')
    resource_check(deadline, cpu_rss_gib=4)
    write_json(STUDY/'complete.json', {'status': 'passed', 'completed_utc': now(),
        'contract_sha256': sha256(STUDY/'contract.json'), 'cases': results,
        'all_evaluation_training_roles_disjoint': True, 'old_prefix_query_reassembly_exact': True,
        'seconds': time.monotonic()-started, 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'CUDA_used': False, 'production_fit_registered': False, 'final_test_queries_used': False,
        'scope': 'CPU row-role and inference wrapper qualification; actualCUDA restart/residency/timing remains pending; no new fitted map.'})
    print(json.dumps(read(STUDY/'complete.json')), flush=True)


if __name__ == '__main__':
    try:
        with threadpool_limits(limits=4):
            run()
    except BaseException as exc:
        if not (STUDY/'error.json').exists():
            write_json(STUDY/'error.json', {'status': 'failed', 'error': repr(exc), 'updated_utc': now()})
        raise
