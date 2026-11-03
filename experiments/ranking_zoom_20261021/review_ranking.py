"""Independent saved-artifact, recipe, role, and work review of ranking arms."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from .bootstrap import ROOT, REPO, sha, write


def run(key):
    torch.set_num_threads(2)
    path = ROOT / 'research' / key / 'fit_receipt.json'
    fit = json.loads(path.read_text())
    job_path = ROOT / 'jobs' / key / 'receipt.json'
    job = json.loads(job_path.read_text())
    assert fit['status'] == job['status'] == 'complete' and job['returncode'] == 0
    spec = fit['spec']
    assert sha(ROOT / 'specs' / f'{key}.json') == fit['spec_sha256']
    for name in ('parent_fit', 'parent_review', 'parent_spec', 'triplet_receipt'):
        assert sha(spec[name]) == spec[name+'_sha256']
    parent = json.loads(Path(spec['parent_fit']).read_text())
    base = json.loads(Path(spec['parent_spec']).read_text())
    assert sha(ROOT / 'reports/flat-ranking-registration-v1.json') == spec['registration_sha256']
    registration = json.loads((ROOT / 'reports/flat-ranking-registration-v1.json').read_text())
    cfg, binding = registration['training'], fit['binding']
    n = binding['train_rows']
    horizon = cfg['additional_updates'][str(n)]
    assert fit['target_updates'] == fit['realized_positive_lr_updates'] == horizon
    stats = fit['train_stats']
    assert stats['budget_satisfied'] and stats['positive_lr_optimizer_steps'] == horizon
    assert fit['auxiliary_calls'] == stats['attempted_batches'] >= horizon
    assert stats['nonfinite_loss_skips'] == stats['nonfinite_gradient_skips'] == 0
    assert stats['amp_overflow_skips'] < .01 * horizon
    assert np.isfinite(fit['auxiliary_mean'])
    assert fit['auxiliary_coordinate_dtype'] == 'torch.float16'
    assert 0 <= fit['auxiliary_coincident_triplet_fraction'] <= 1
    probe = fit['training_pool_precision_probe']
    assert probe['triplets'] == 4096 and probe['source_roles'] == ['train'] and probe['inference_only']
    for mode in probe['modes'].values():
        assert 0 <= mode['coincident_triplet_fraction'] <= 1 and np.isfinite(mode['relative_ranking_loss'])
    assert binding['auxiliary_weight'] == cfg['auxiliary_weight'][spec['arm']]
    assert binding['seed'] == cfg['seed'] and binding['optimizer_state'] == 'reset'
    assert binding['parent_trained_state_sha256'] == parent['trained_state_sha256']
    assert binding['parent_model_sha256'] == parent['model_sha256']
    assert binding['source_store_identity'] == parent['binding']['source_store_identity']
    expected = dict(parent['binding']['constructor'])
    expected.update(learning_rate=cfg['learning_rate'], lr_schedule=cfg['lr_schedule'],
                    total_steps_estimate=horizon,
                    n_epochs=math.ceil(horizon*1638/parent['binding']['edge_count']))
    assert binding['constructor'] == expected
    assert sha(binding['role_manifest_path']) == binding['role_manifest_sha256'] == base['role_manifest_sha256']
    assert binding['train_ids_sha256'] == parent['binding']['train_ids_sha256']
    assert binding['normalized_gather_source_equality_rows'] == 256
    assert sha(fit['model_path']) == fit['model_sha256']
    saved = torch.load(fit['model_path'], map_location='cpu', weights_only=False)
    digest = hashlib.sha256()
    for name, tensor in sorted(saved['model_state_dict'].items()):
        values = tensor.contiguous().numpy()
        assert np.isfinite(values).all()
        digest.update(name.encode()); digest.update(values.tobytes())
    assert digest.hexdigest() == fit['trained_state_sha256'] != parent['trained_state_sha256']
    assert fit['saved_model_reload_validation']['projection_bitwise_equal']
    assert set(fit['inference_roles']) == {'train', 'dev_queries', 'ref_heldout', 'projection'}
    coordinates = {}
    for role, item in fit['inference_roles'].items():
        rec = item['coordinates']
        assert sha(rec['path']) == rec['sha256']
        coords = np.load(rec['path'], mmap_mode='r', allow_pickle=False)
        assert coords.shape == (base['roles'][role]['rows'], 2) and coords.dtype == np.float32
        assert np.isfinite(coords).all()
        assert sha(base['roles'][role]['ids']) == item['ids_sha256']
        assert item['coordinates_scattered_to_manifest_order']
        coordinates[role] = rec
    before, after = (json.loads(Path(job[f'source_snapshot_{when}']['path']).read_text())['files']
                     for when in ('before', 'after'))
    deps = [p for p in before if p.startswith('basemap/pumap/')]
    deps += ['basemap/run_controller.py']
    deps += [f'experiments/benchmark_20261019/{name}.py' for name in ('parametric_fit', 'native_fit', 'source_store')]
    deps += [f'experiments/ranking_zoom_20261021/{name}.py' for name in ('bootstrap', 'ranking', 'train_ranking')]
    assert all(before[p] == after[p] for p in deps), 'training dependencies changed'
    assert before['experiments/ranking_zoom_20261021/train_ranking.py'] == binding['runner_source_sha256']
    assert before['experiments/ranking_zoom_20261021/ranking.py'] == binding['auxiliary_source_sha256']
    core = REPO / 'basemap/pumap/parametric_umap/core.py'
    assert sha(core) == binding['core_source_sha256'] == parent['binding']['core_source_sha256']
    extension = path.parent / 'source/core_with_ranking_hook.py'
    assert sha(extension) == binding['extended_core_sha256']
    extra = ('                if hasattr(self, "_ranking_auxiliary"):\n'
             '                    loss = loss + self._ranking_auxiliary(self)\n\n')
    assert extension.read_text().count(extra) == 1
    assert extension.read_text().replace(extra, '') == core.read_text()
    out = ROOT / 'reports' / f'{key}-review.json'
    assert not out.exists()
    write(out, dict(status='passed', schema='ranking-saved-fit-review-v1', failures=[],
                    fit_receipt=dict(path=str(path), sha256=sha(path)),
                    job_receipt=dict(path=str(job_path), sha256=sha(job_path)),
                    coordinates=coordinates, additional_updates=horizon, auxiliary_weight=binding['auxiliary_weight'],
                    exact_base_trainer_plus_single_hook=True, execution_dependencies_unchanged=True,
                    source_vectors_read=False, sealed_test_opened=False))
    print(json.dumps({'status': 'passed', 'key': key, 'additional_updates': horizon}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('key'); a = p.parse_args()
    run(a.key)
