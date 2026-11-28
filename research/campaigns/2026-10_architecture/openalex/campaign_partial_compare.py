"""Matched placement contrasts for the registered fixed-anchor refinement."""
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
from common import ROOT, sha256, write_json

CAMPAIGN = ROOT / 'research/fidelity-20261017'


def load_score(folder):
    score = json.loads((folder / 'score.json').read_text())
    if score['status'] != 'complete' or score['final_test_queries_used']:
        raise ValueError('Unqualified development score')
    if sha256(folder / 'recall.f64.npy') != score['recall_sha256']:
        raise ValueError('Changed per-query score')
    return score, np.load(folder / 'recall.f64.npy')


def run():
    contract = CAMPAIGN / 'partial-tsne-contract.json'
    plan = json.loads(contract.read_text())
    results, differences, names = {}, [], []
    budgets = [15, 250, 2000]
    for dimension in [2, 3]:
        parent = CAMPAIGN / f'tsne/p100-{dimension}d-s0/i00750/mode30_tau005_nojitter'
        parent_score, parent_values = load_score(parent)
        direct = CAMPAIGN / f'dose/constant-{dimension}d/u0100000'
        direct_score, direct_values = load_score(direct)
        for iterations in [50, 250]:
            folder = CAMPAIGN / f'partial-tsne/p100-{dimension}d-s0-i00750/i{iterations:05d}'
            score, values = load_score(folder)
            if score['binding']['contract_sha256'] != sha256(contract):
                raise ValueError('Candidate contract changed')
            if score['budgets'] != parent_score['budgets'] or score['budgets'] != direct_score['budgets']:
                raise ValueError('Mismatched scoring budgets')
            indices = [score['budgets'].index(k) for k in budgets]
            delta = values[:, indices] - parent_values[:, indices]
            name = f'{dimension}d-{iterations}'
            names.append(name); differences.append(delta)
            def retained(control):
                wide = all(score['recall'][i] - control['recall'][i] >= -.005 for i in indices[1:])
                cohorts = all(np.min(np.array(score['cohort_macro'][field])[indices] -
                    np.array(control['cohort_macro'][field])[indices]) >= -.01 for field in ['field', 'type', 'decade'])
                return {'B250_B2000_losses_le_0_5pp': wide, 'cohort_losses_le_1pp': cohorts, 'retained': wide and cohorts}
            results[name] = {'dimension': dimension, 'iterations': iterations, 'budgets': budgets,
                'recall': np.array(score['recall'])[indices].tolist(),
                'mode_initialization_recall': np.array(parent_score['recall'])[indices].tolist(),
                'native2m_100k_recall': np.array(direct_score['recall'])[indices].tolist(),
                'difference_from_native2m_100k': (values[:, indices] - direct_values[:, indices]).mean(axis=0).tolist(),
                'retention_against_mode_initialization': retained(parent_score),
                'retention_against_native2m_100k': retained(direct_score),
                'unique_reference_positions': score['unique_reference_positions'],
                'score_sha256': sha256(folder / 'score.json'),
                'parent_score_sha256': sha256(parent / 'score.json'),
                'native_control_score_sha256': sha256(direct / 'score.json')}
    differences = np.stack(differences, axis=1)
    rng = np.random.default_rng(plan['bootstrap_seed'])
    boot = np.empty((10000, 4, 3), dtype=np.float64)
    for start in range(0, len(boot), 100):
        draw = rng.integers(0, len(differences), size=(100, len(differences)))
        boot[start:start + 100] = differences[draw].mean(axis=1)
    for i, name in enumerate(names):
        result = results[name]
        result['mode_contrasts'] = [{'budget': b, 'difference': float(differences[:, i, j].mean()),
            'family95_ci': np.quantile(boot[:, i, j], [.025 / 12, 1 - .025 / 12]).tolist()} for j, b in enumerate(budgets)]
        tight = result['mode_contrasts'][0]
        result['passes_placement_screen'] = (tight['difference'] >= .01 and tight['family95_ci'][0] > 0
            and result['retention_against_mode_initialization']['retained'])
    write_json(CAMPAIGN / 'partial-tsne/comparison.json', {'status': 'complete', 'results': results,
        'contract_sha256': sha256(contract), 'code_sha256': sha256(Path(__file__)),
        'created_utc': datetime.now(timezone.utc).isoformat(), 'family_contrasts': 12,
        'uncertainty': '10000 paired query bootstrap replicates; conditional on fixed seed0 layouts, reused development queries',
        'screen': '1pp B15 gain with positive family95 lower bound and retained wider/cohort recovery versus own mode initialization',
        'native_control': 'Fixed2M100K for descriptive retention context; requested1M trajectories continue independently',
        'final_test_queries_used': False, 'full125m_projection_complete': False})


if __name__ == '__main__':
    run()
