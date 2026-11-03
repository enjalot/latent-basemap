"""Audit a completed objective snapshot without changing scientific artifacts."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
FROZEN = C / 'priority-code-v1'
sys.path.insert(0, str(FROZEN))
from common import ROOT, sha256, write_json
from campaign_density_score import truth_arrays, exhaustive_witnesses
from continuity_validation import exhaustive_witnesses as continuity_witnesses


def read(path):
    return json.loads(path.read_text())


def checked(path, expected):
    if sha256(path) != expected:
        raise ValueError('Changed input: ' + str(path))


def run(dimension, arm, updates):
    started = time.monotonic()
    study = C / 'normalization-v1'
    plan = read(study / 'contract.json')
    if dimension not in plan['dimensions'] or arm not in plan['arms'] or updates not in plan['milestones_total_updates']:
        raise ValueError('Unregistered endpoint')
    snapshot = study / f'fits/{arm}-{dimension}d/u{updates:07d}'
    output = study / f'audits/{arm}-{dimension}d-u{updates:07d}.json'
    if output.exists():
        raise FileExistsError(output)
    fit, binding = read(snapshot / 'complete.json'), read(snapshot.parent / 'contract.json')
    score, cont, scored = [read(snapshot / name) for name in ['score.json', 'continuity.json', 'scoring-complete.json']]
    if any(x['status'] != 'complete' for x in [fit, score, cont, scored]):
        raise ValueError('Incomplete endpoint')
    if any(x['final_test_queries_used'] for x in [fit, score, cont]):
        raise ValueError('Final test touched')
    for key, value in binding.items():
        if fit[key] != value:
            raise ValueError('Changed fit binding')
    checked(study / 'contract.json', fit['campaign_contract_sha256'])
    checked(FROZEN / 'campaign_normalization.py', fit['worker_sha256'])
    checked(FROZEN / 'normalization_objective.py', fit['objective_sha256'])
    checked(study / 'gpu-window.json', fit['window_sha256'])
    parent = plan['parents'][str(dimension)]
    checked(Path(parent['directory']) / 'complete.json', parent['receipt_sha256'])
    checked(Path(parent['directory']) / 'checkpoint.pt', fit['parent_checkpoint_sha256'])
    checked(ROOT / 'training/uniform-2000000/graph/complete.json', fit['graph_sha256'])
    for name, digest in fit['files'].items():
        checked(snapshot / name, digest)
    checked(snapshot / 'score.json', scored['score_sha256'])
    checked(snapshot / 'continuity.json', scored['continuity_sha256'])
    checked(snapshot / 'recall.f64.npy', score['recall_sha256'])
    checked(snapshot / 'continuity.f64.npy', cont['values_sha256'])
    if score['binding'] != cont['binding'] or score['binding']['fit_receipt_sha256'] != sha256(snapshot / 'complete.json'):
        raise ValueError('Score belongs to another endpoint')
    if score['binding']['coordinates_sha256'] != fit['files']['evaluation.f32.npy']:
        raise ValueError('Coordinate binding mismatch')
    state = torch.load(snapshot / 'checkpoint.pt', map_location='cpu', weights_only=False)
    model = torch.load(snapshot / 'model.pt', map_location='cpu', weights_only=False)
    for saved in [state, model]:
        if saved['binding'] != binding or saved['completed_total'] != updates:
            raise ValueError('Wrong saved dose/binding')
        np.testing.assert_equal(float(saved['beta']), fit['beta'])
    if state['model'].keys() != model['model'].keys():
        raise ValueError('Model keys differ')
    for key in state['model']:
        torch.testing.assert_close(state['model'][key], model['model'][key], rtol=0, atol=0)
    groups = state['optimizer']['param_groups']
    if groups[0]['lr'] != .0003 or groups[0]['weight_decay'] != .01:
        raise ValueError('Changed model optimizer')
    if arm == 'learned_logit':
        if len(groups) != 2 or groups[1]['lr'] != .001 or groups[1]['weight_decay'] != 0:
            raise ValueError('Changed scalar optimizer')
        beta_state = state['optimizer']['state'][groups[1]['params'][0]]
        if int(beta_state['step']) != updates - 200000:
            raise ValueError('Wrong scalar successful-update count')
    elif len(groups) != 1 or fit['beta'] != 0:
        raise ValueError('Unexpected learned scalar')
    for param in groups[0]['params']:
        if int(state['optimizer']['state'][param]['step']) != updates:
            raise ValueError('Wrong model successful-update count')
    if state['overflow_retries'] != fit['overflow_retries_total']:
        raise ValueError('Overflow accounting mismatch')
    del state, model
    metadata_path = ROOT / 'validation/query-metadata.json'
    checked(metadata_path, 'b6ddeafa525fbe8cedd64165d572d11f4ed606dd2de56147383d94d64cf030a4')
    metadata = read(metadata_path)
    np.testing.assert_array_equal([r['store_row'] for r in metadata], np.arange(250000, 255000))
    source_rows = np.load(ROOT / 'candidate-pool/source_rows.u32.npy', mmap_mode='r')
    np.testing.assert_array_equal([r['row'] for r in metadata], source_rows[250000:255000])
    points = np.load(snapshot / 'evaluation.f32.npy')
    values = np.load(snapshot / 'recall.f64.npy')
    continuity = np.load(snapshot / 'continuity.f64.npy')
    if points.shape != (255000, dimension) or values.shape != (5000, 8) or continuity.shape != (5000,):
        raise ValueError('Wrong evaluation roles')
    if not all(np.isfinite(a).all() for a in [points, values, continuity]):
        raise ValueError('Nonfinite measurement')
    if len(np.unique(points[:250000], axis=0)) != score['unique_reference_positions']:
        raise ValueError('Unique position count mismatch')
    np.testing.assert_allclose(values.mean(axis=0), score['recall'], rtol=0, atol=1e-14)
    np.testing.assert_allclose(continuity.mean(), cont['mean'], rtol=0, atol=1e-14)
    for field in ['field', 'decade', 'type']:
        labels = np.array([row[field] or 'unknown' for row in metadata])
        groups = [labels == label for label in np.unique(labels) if np.count_nonzero(labels == label) >= 20]
        np.testing.assert_allclose(np.mean([values[g].mean(axis=0) for g in groups], axis=0), score['cohort_macro'][field], rtol=0, atol=1e-14)
        np.testing.assert_allclose(np.mean([continuity[g].mean() for g in groups]), cont['cohort_macro'][field], rtol=0, atol=1e-14)
    truth_path = ROOT / 'validation/source-truth'
    checked(truth_path / 'complete.json', score['truth_sha256'])
    if score['truth_sha256'] != cont['truth_sha256']:
        raise ValueError('Continuity truth mismatch')
    truth = truth_arrays(truth_path)
    recall_audit = exhaustive_witnesses(points[:250000], points[250000:], *truth, values, score['budgets'])
    continuity_audit = continuity_witnesses(points[:250000], points[250000:], *truth, continuity)
    result = {'status': 'passed', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'dimension': dimension, 'arm': arm, 'updates': updates, 'recall': score['recall'],
        'budgets': score['budgets'], 'continuity': cont['mean'], 'beta': fit['beta'],
        'fit_seconds': fit['fit_seconds'], 'fit_receipt_sha256': sha256(snapshot / 'complete.json'),
        'scoring_complete_sha256': sha256(snapshot / 'scoring-complete.json'),
        'score_sha256': sha256(snapshot / 'score.json'), 'continuity_sha256': sha256(snapshot / 'continuity.json'),
        'checkpoint_model_and_optimizer_dose': 'passed', 'query_source_identities': 'passed',
        'all_cohort_macros_recomputed': True, 'recall_witnesses': recall_audit,
        'continuity_witnesses': continuity_audit, 'seconds': time.monotonic()-started,
        'worker_sha256': sha256(Path(__file__)), 'final_test_queries_used': False,
        'interpretation': 'Interim checkpoint is descriptive; final selection remains the registered300K family.'}
    write_json(output, result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dimension', type=int, required=True)
    parser.add_argument('--arm', required=True)
    parser.add_argument('--updates', type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        run(args.dimension, args.arm, args.updates)
