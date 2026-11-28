"""Matched-work continuation from an accepted common-recipe parent model."""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone
import numpy as np
from .bootstrap import ROOT, REPO, sha, write
from experiments.benchmark_20261019.parametric_fit import (
    NormalizedRole, _safe_roles, directory_sha, model_state_sha, content_sha)


def precision_probe(model, source, triplets):
    """Separate input-storage and forward precision on a fixed training sample."""
    import torch
    from .ranking import relative_ranking_loss
    selected = triplets[:4096]
    x = torch.from_numpy(source[selected.reshape(-1)]).cuda()
    modes = {}
    with torch.inference_mode():
        for name, features, amp in (('fp32_input_fp32_forward', x, False),
                                    ('fp16_input_fp32_forward', x.half().float(), False),
                                    ('fp16_input_amp_forward', x.half(), True)):
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=amp):
                coords = model(features).reshape(len(selected), 3, 2)
            coincident = (coords[:,0] == coords[:,1]).all(-1) & (coords[:,0] == coords[:,2]).all(-1)
            modes[name] = dict(coordinate_dtype=str(coords.dtype),
                coincident_triplet_fraction=float(coincident.float().mean().item()),
                relative_ranking_loss=float(relative_ranking_loss(coords[:,0],coords[:,1],coords[:,2]).item()))
    return dict(triplets=len(selected), selection='first 4096 frozen training-pool triplets',
                source_roles=['train'], inference_only=True, modes=modes)


def run(spec_path):
    from basemap.run_controller import require_active_lease
    lease = require_active_lease()
    started = time.monotonic()
    spec = json.loads(Path(spec_path).read_text())
    reg_path = ROOT / 'reports/flat-ranking-registration-v1.json'
    assert sha(reg_path) == spec['registration_sha256']
    registration = json.loads(reg_path.read_text())
    config = registration['training']
    assert spec['arm'] in registration['arm_names']
    for label in ('parent_fit', 'parent_review', 'parent_spec', 'triplet_receipt'):
        assert sha(spec[label]) == spec[label+'_sha256'], label
    parent, parent_review, base, mined = (json.loads(Path(spec[k]).read_text()) for k in
                                         ('parent_fit', 'parent_review', 'parent_spec', 'triplet_receipt'))
    assert parent['status'] == mined['status'] == 'complete' and parent_review['status'] == 'passed'
    assert parent['model_sha256'] == mined['parent_model_sha256'] == sha(parent['model_path'])
    assert mined['roles_opened'] == ['train'] and not mined['development_opened']
    assert parent['binding']['role_manifest_sha256'] == mined['role_manifest_sha256'] == base['role_manifest_sha256']
    assert parent['binding']['recipe']['recipe_id'] == 'parametric-umap-image-map-champion-bs16k-v1'
    assert parent['realized_positive_lr_updates'] == parent['target_updates']
    out = Path(spec['output_dir'])
    assert not out.exists(), 'research output must be fresh'
    vendor = Path(base['umap_vendor_site'])
    assert directory_sha(vendor) == base['umap_vendor_site_sha256']
    sys.path.insert(0, str(vendor))
    os.environ.setdefault('NVIDIA_TF32_OVERRIDE', '0')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    from umap import __version__ as umap_version
    from experiments.benchmark_20261019.native_fit import audit_spec_contract
    from .ranking import experimental_class, RankingAuxiliary
    assert umap_version == '0.6.0'
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.8)
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(config['seed'])
    torch.cuda.manual_seed_all(config['seed'])
    role_contract = audit_spec_contract(base)
    assert role_contract == parent['binding']['source_store_identity']
    manifest = json.loads(Path(base['role_manifest_path']).read_text())
    roles = _safe_roles(base, manifest)
    n, input_dim = roles['train'].shape
    graph_root = Path(base['edges_path']).parent.parent
    gather_path = Path(mined.get('gather_receipt_path', graph_root / 'materialized/gather_receipt.json'))
    assert sha(gather_path) == mined['gather_receipt_sha256']
    gather = json.loads(gather_path.read_text())
    assert sha(gather['output']['path']) == gather['output']['sha256']
    assert gather['role_identity']['ordered_ids_sha256'] == role_contract['role_id_manifest_sha256']['train']
    assert gather['role_identity']['store_rows_sha256'] == role_contract['role_store_rows_manifest_sha256']['train']
    # A qualified materialized matrix removes random corpus-page reads during
    # the initial upload. Verify normalized values against the original source.
    x = NormalizedRole({}, {'vectors': gather['output']['path'], 'rows': n})
    sample = np.linspace(0, n-1, 256, dtype=np.int64)
    np.testing.assert_array_equal(x[sample], roles['train'][sample])
    roles['train'] = x
    edges = Path(base['edges_path'])
    assert sha(edges) == parent['binding']['edges_sha256']
    triplet_file = mined['artifacts']['triplets']
    assert sha(triplet_file['path']) == triplet_file['sha256']
    triplets = np.load(triplet_file['path'], allow_pickle=False)
    assert triplets.min() >= 0 and triplets.max() < n
    kwargs = dict(parent['binding']['constructor'])
    horizon = int(config['additional_updates'][str(n)])
    kwargs.update(learning_rate=config['learning_rate'], lr_schedule=config['lr_schedule'],
                  total_steps_estimate=horizon,
                  n_epochs=math.ceil(horizon*1638/parent['binding']['edge_count']))
    core = REPO / 'basemap/pumap/parametric_umap/core.py'
    out.mkdir(parents=True)
    cls = experimental_class(core, parent['binding']['core_source_sha256'], out / 'source/core_with_ranking_hook.py')
    model = cls(**kwargs)
    auxiliary = RankingAuxiliary(triplets, weight=config['auxiliary_weight'][spec['arm']],
                                 count=config['auxiliary_triplets_per_update'], seed=config['auxiliary_sampler_seed'],
                                 margin=config['margin'], temperature=config['temperature'])
    model._ranking_auxiliary = auxiliary
    initial = torch.load(parent['model_path'], map_location='cpu', weights_only=False)['model_state_dict']
    state_hash = hashlib.sha256()
    for name, tensor in sorted(initial.items()):
        state_hash.update(name.encode())
        state_hash.update(tensor.contiguous().numpy().tobytes())
    assert state_hash.hexdigest() == parent['trained_state_sha256']
    binding = dict(schema='relative-ranking-continuation-v1', dataset=spec['dataset'],
                   arm=spec['arm'], registration_sha256=spec['registration_sha256'],
                   parent_fit_sha256=spec['parent_fit_sha256'], parent_model_sha256=parent['model_sha256'],
                   parent_trained_state_sha256=parent['trained_state_sha256'],
                   triplet_receipt_sha256=spec['triplet_receipt_sha256'],
                   train_rows=n, input_dim=input_dim, dimension=2, constructor=kwargs,
                   role_manifest_path=base['role_manifest_path'], role_manifest_id=base['role_manifest_id'],
                   role_manifest_sha256=base['role_manifest_sha256'], source_store_identity=role_contract,
                   train_ids_sha256=parent['binding']['train_ids_sha256'],
                   core_source_sha256=sha(core), extended_core_sha256=sha(out / 'source/core_with_ranking_hook.py'),
                   runner_source_sha256=sha(Path(__file__)), auxiliary_source_sha256=sha(Path(__file__).with_name('ranking.py')),
                   edges_path=str(edges), edges_sha256=sha(edges),
                   normalized_gather_source_equality_rows=len(sample), seed=config['seed'],
                   additional_updates=horizon, optimizer_state='reset', auxiliary_weight=auxiliary.weight)
    write(out / 'fit_binding.json', binding)
    fit_started = time.monotonic()
    model.fit(x, precomputed_edges_path=str(edges), random_state=config['seed'],
              warm_start_state=initial, verbose=False)
    torch.cuda.synchronize()
    fit_seconds = time.monotonic()-fit_started
    require_active_lease()
    stats = model._train_stats
    assert stats['positive_lr_optimizer_steps'] == horizon
    model_path = out / 'model.pt'
    model.save(str(model_path))
    loaded = cls.load(str(model_path), device='cuda')
    loaded.model.eval()
    state = model_state_sha(model.model)
    assert model_state_sha(loaded.model) == state
    with torch.inference_mode():
        check_x = torch.from_numpy(roles['dev_queries'][:32]).cuda()
        before = model.model(check_x).float().cpu().numpy()
        after = loaded.model(check_x).float().cpu().numpy()
    assert np.array_equal(before, after)
    precision_diagnostic = precision_probe(loaded.model, roles['train'], triplets)
    with torch.inference_mode():
        latency_x = torch.from_numpy(roles['dev_queries'][:4096]).cuda()
        for _ in range(5):
            loaded.model(latency_x)
        timings = []
        for _ in range(20):
            begin_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin_event.record()
            loaded.model(latency_x)
            end_event.record()
            end_event.synchronize()
            timings.append(begin_event.elapsed_time(end_event))
    forward_benchmark = dict(rows=4096, warmup=5, repeats=20, precision='float32, no autocast, TF32 disabled',
                             median_milliseconds=float(np.median(timings)), p95_milliseconds=float(np.quantile(timings,.95)),
                             timings_milliseconds=timings, excludes_source_IO=True)
    inference = {}
    batch_size = int(base.get('inference_batch_size', 8192))
    for name, role in roles.items():
        projection_started = time.monotonic()
        cp = out / 'coords' / f'{name}.npy'
        cp.parent.mkdir(parents=True, exist_ok=True)
        coords = np.lib.format.open_memmap(cp, mode='w+', dtype='<f4', shape=(len(role), 2))
        order = np.argsort(role.selector, kind='stable') if role.selector is not None else np.arange(len(role))
        with torch.inference_mode():
            for start in range(0, len(role), batch_size):
                rows = order[start:start+batch_size]
                value = loaded.model(torch.from_numpy(role[rows]).cuda()).float().cpu().numpy()
                assert np.isfinite(value).all()
                coords[rows] = value
                require_active_lease()
        coords.flush()
        inference[name] = dict(coordinates=dict(path=str(cp), sha256=sha(cp), shape=list(coords.shape), dtype='float32'),
                               ids_path=base['roles'][name]['ids'], ids_sha256=sha(base['roles'][name]['ids']),
                               projection_seconds=time.monotonic()-projection_started,
                               coordinates_scattered_to_manifest_order=True,
                               physical_source_read_order_sha256=content_sha(order))
    result = dict(status='complete', binding=binding, spec=spec, spec_sha256=sha(spec_path),
                  realized_positive_lr_updates=horizon, target_updates=horizon, train_stats=stats,
                  auxiliary_calls=auxiliary.calls, auxiliary_mean=float(auxiliary.total.item()/auxiliary.calls),
                  auxiliary_coordinate_dtype=auxiliary.coordinate_dtype,
                  auxiliary_coincident_triplet_fraction=float(auxiliary.coincident_triplets.item()/(auxiliary.calls*auxiliary.count)),
                  training_pool_precision_probe=precision_diagnostic,
                  fit_seconds=fit_seconds, inference_roles=inference, model_path=str(model_path),
                  model_sha256=sha(model_path), trained_state_sha256=state,
                  saved_model_reload_validation=dict(passed=True, projection_bitwise_equal=True, rows=32),
                  forward_benchmark=forward_benchmark,
                  model_parameter_count=sum(p.numel() for p in loaded.model.parameters()),
                  torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  gpu_lease_controller_id=lease.get('controller_id'),
                  completed_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-started)
    write(out / 'fit_receipt.json', result)
    write(out / 'complete.json', result)
    print(json.dumps({k: result[k] for k in ('status', 'fit_seconds', 'elapsed_seconds', 'realized_positive_lr_updates')}))


if __name__ == '__main__':
    run(sys.argv[1])
