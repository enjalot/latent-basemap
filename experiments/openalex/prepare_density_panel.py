"""Prepare a nested2M-reference stress panel without touching final test queries."""
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
from common import ROOT, sha256, write_json
from qualify_selection import load_qualified

CAMPAIGN = ROOT / 'research/fidelity-20261017'


def run():
    out = CAMPAIGN / 'density-2m-v1'
    out.mkdir(exist_ok=False)
    qualified, pool = load_qualified(ROOT)
    graph = ROOT / 'training/uniform-12000000/graph'
    receipt = json.loads((graph / 'complete.json').read_text())
    if sha256(graph / 'store_rows.u32.npy') != receipt['files']['store_rows.u32.npy']['sha256']:
        raise ValueError('Changed12M training support')
    training = np.load(graph / 'store_rows.u32.npy', mmap_mode='r')
    np.testing.assert_array_equal(training, pool[:12000000])
    # These candidate rows are beyond every original nested training support.
    added = np.array(pool[12000000:13750000], dtype=np.uint32)
    reference = np.concatenate([np.arange(250000, dtype=np.uint32), added])
    query = np.arange(250000, 255000, dtype=np.uint32)
    if len(reference) != 2000000 or len(np.unique(reference)) != 2000000:
        raise ValueError('Invalid reference identities')
    if np.any(added < 260000) or np.intersect1d(reference, training, assume_unique=True).size:
        raise ValueError('References overlap training or an evaluation role')
    if np.intersect1d(reference, query, assume_unique=True).size:
        raise ValueError('Query/reference overlap')
    if np.any((reference >= 255000) & (reference < 260000)):
        raise ValueError('Final queries cannot become references')
    source_ids = np.load(ROOT / 'candidate-pool/source_rows.u32.npy', mmap_mode='r')
    for name, values in [('reference_store_rows.u32.npy', reference), ('query_store_rows.u32.npy', query),
                         ('reference_source_rows.u32.npy', source_ids[reference]),
                         ('query_source_rows.u32.npy', source_ids[query])]:
        np.save(out / name, values)
    endpoints = ['provider']
    endpoints += [f'uniform-{n}-{d}d' for n in [4000000, 12000000] for d in [2, 3]]
    endpoints += [f'2m-constant-{d}d-1000000' for d in [2, 3]]
    endpoints += [f'tsne-p{p}-{d}d-s0-i{i}-mode' for p in [30, 100] for d in [2, 3] for i in [750, 1250, 2250]]
    contract = {'status': 'registered', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'deadline_utc': '2026-10-18T00:25:27Z', 'references': 2000000, 'queries': 5000,
        'nesting': 'original250K references first; next1.75M qualified candidates after the12M training prefix',
        'training_disjoint': 'All reference/query vector families excluded from every original2M/4M/12M support and t-SNE anchors, except the known duplicate family within original references',
        'source_truth': 'Recompute exhaustive source top15 at2M density, using the original fp32 normalization and fp64 dots; complete source boundary ties',
        'map_budgets': [15, 250, 2000, 16000], 'source_k': 15,
        'comparison': 'Report absolute-budget recall and scaled budgets2000/16000 alongside original250/2000; do not call density stress a new independent test',
        'endpoints': endpoints, 'final_test_queries_used': False,
        'scope': 'Development reference-density stress; not a full125M evaluation and not a promotion rule',
        'resource_admission': 'GPU stages after both1M trajectories and registered anneal queue; independent CPU scoring; same campaign deadline and disk/VRAM limits',
        'additional_storage_plan_gib': 3, 'source_embeddings': 'Use existing shared store; do not materialize or retain a full new embedding corpus',
        'qualified_receipt_sha256': sha256(ROOT / 'qualified-selection/complete.json'),
        '12m_graph_receipt_sha256': sha256(graph / 'complete.json'),
        'original_truth_sha256': sha256(ROOT / 'validation/source-truth/complete.json'),
        'code_sha256': sha256(Path(__file__)),
        'prepared_files': {p.name: sha256(p) for p in out.glob('*.npy')}}
    write_json(out / 'contract.json', contract)
    write_json(out / 'preparation.json', {'status': 'prepared', 'reference_rows': len(reference),
        'query_rows': len(query), 'known_training_overlap_rows': 0, 'final_query_overlap_rows': 0,
        'qualified_vector_family_disjointness': qualified['evaluation_pool_overlap_families'] == 0,
        'reference_density_multiplier': 8, 'source_truth_computed': False, 'maps_scored': False,
        'contract_sha256': sha256(out / 'contract.json')})
    print(json.dumps({'status': 'prepared', 'references': len(reference), 'queries': len(query), 'out': str(out)}))


if __name__ == '__main__':
    run()
