"""Register a nested2M-anchor t-SNE scale control on the existing neural support."""
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
from common import ROOT, sha256, write_json, disk_guard
from qualify_selection import load_qualified

CAMPAIGN = ROOT / 'research/fidelity-20261017'
STUDY = CAMPAIGN / 'large-tsne-2m-v1'


def run():
    qualified, pool = load_qualified(ROOT)
    anchors = np.array(pool[:2000000], dtype=np.uint32)
    old = ROOT / 'research/local-fidelity-v1/placement'
    prior = json.loads((old / 'search-complete.json').read_text())
    if sha256(old / 'anchor_store_rows.u32.npy') != prior['files']['anchor_store_rows.u32.npy']:
        raise ValueError('Changed original anchors')
    np.testing.assert_array_equal(anchors[:291556], np.load(old / 'anchor_store_rows.u32.npy'))
    graph = ROOT / 'training/uniform-2000000/graph'
    graph_receipt = json.loads((graph / 'complete.json').read_text())
    if graph_receipt['status'] != 'passed' or sha256(graph / 'store_rows.u32.npy') != graph_receipt['store_rows_sha256']:
        raise ValueError('Unqualified native2M support')
    np.testing.assert_array_equal(anchors, np.load(graph / 'store_rows.u32.npy'))
    panel = CAMPAIGN / 'density-2m-v1'
    panel_contract = json.loads((panel / 'contract.json').read_text())
    for name, digest in panel_contract['prepared_files'].items():
        if sha256(panel / name) != digest:
            raise ValueError('Changed evaluation density panel')
    references = np.load(panel / 'reference_store_rows.u32.npy')
    queries = np.load(panel / 'query_store_rows.u32.npy')
    if np.any(anchors < 260000) or len(np.unique(anchors)) != len(anchors):
        raise ValueError('Duplicate or evaluation-role anchor')
    if np.intersect1d(anchors, references).size or np.intersect1d(anchors, queries).size:
        raise ValueError('Anchors overlap an evaluation role')
    if qualified['evaluation_pool_overlap_families'] != 0:
        raise ValueError('Unqualified vector families')
    disk_guard(ROOT, 45 * 2**30)
    STUDY.mkdir(exist_ok=False)
    source = np.load(ROOT / 'candidate-pool/source_rows.u32.npy', mmap_mode='r')
    np.save(STUDY / 'anchor_store_rows.u32.npy', anchors)
    np.save(STUDY / 'anchor_source_rows.u32.npy', source[anchors])
    contract = {'status': 'registered', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'deadline_utc': '2026-10-18T00:25:27Z', 'anchors': 2000000,
        'rationale': 'Test whether the remaining wider-recovery gap is partly an anchor-support limit; same2M support as the neural models',
        'nesting': 'First291556 anchors reproduce the previous fit support exactly; all2M reproduce the native2M graph row identities',
        'fit': {'dimensions': [2, 3], 'perplexity': 100, 'stored_neighbors': 300, 'seed': 0,
            'initialization': 'PCA', 'early_exaggeration': 12, 'early_iterations': 250,
            'momentum': .8, 'learning_rate': 'auto', 'dof': 1,
            'milestones_total_iterations': [750, 1250, 2250], 'backends': {'2': 'FFT', '3': 'Barnes-Hut'},
            'checkpoint_storage': 'precomputed joint P, optimizer and coordinates; omit redundant KNN arrays'},
        'placement': 'same mode30_tau005_nojitter rule, newly searched against all2M anchors',
        'evaluation': {'queries': 5000, 'reference_panels': [250000, 2000000],
            'source_k': 15, 'density_budgets': [15, 250, 2000, 16000],
            'identity': 'same existing development queries and nested reference panel; no new test or full125M claim'},
        'qualification': {'graph_mean_strict_recall90_and300_min': .995,
            'graph_p10_recall90_and300_min': .98, 'placement_mean_strict_recall30_min': .995,
            'placement_p10_recall30_min': 1.0, 'witnesses_per_search': 512, 'independent_fp64_cpu_witnesses': 4},
        'resource_admission': 'GPU preparation after density GPU queue exits; CPU fits after the registered seed-replication fit queue; no change to primary1M runs',
        'cpu_fit_program_cap_seconds': 21600,
        'stopping': 'time/resource limits only; preserve last full checkpoint and report incomplete milestones honestly',
        'additional_storage_plan_gib': 45, 'campaign_storage_plan_with_this_followup_gib': 88,
        'free_disk_floor_gib': 150, 'host_available_floor_gib': 16, 'whole_device_cap_bytes': 30000000000,
        'rmm_allocation_limit_bytes': 26000000000, 'cpu_fit_threads': 16,
        'qualified_receipt_sha256': sha256(ROOT / 'qualified-selection/complete.json'),
        'native2m_graph_receipt_sha256': sha256(graph / 'complete.json'),
        'old_anchor_search_receipt_sha256': sha256(old / 'search-complete.json'),
        'density_panel_contract_sha256': sha256(panel / 'contract.json'),
        'prepared_files': {p.name: sha256(p) for p in STUDY.glob('*.npy')},
        'code_sha256': sha256(Path(__file__)), 'final_test_queries_used': False,
        'limitation': 'A support-size comparison at fixed perplexity/iterations also changes physical source-neighborhood scale and compute; one new fitted seed'}
    write_json(STUDY / 'contract.json', contract)
    write_json(STUDY / 'preparation.json', {'status': 'prepared', 'old_anchor_prefix_reproduced_exactly': True,
        'native2m_support_reproduced_exactly': True, 'no_reference_query_or_final_role_overlap': True,
        'graph_and_lookup_computed': False, 'fits_started': False,
        'contract_sha256': sha256(STUDY / 'contract.json')})
    print(json.dumps({'status': 'prepared', 'anchors': len(anchors), 'out': str(STUDY)}))


if __name__ == '__main__':
    run()
