"""Prepare the nested4M graph; coordinate fitting requires a later admission."""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import numpy as np
from common import ROOT, sha256, write_json, disk_guard

CAMPAIGN = ROOT / 'research/fidelity-20261017'
STUDY = CAMPAIGN / 'support4m-graph-v1'
CODE = CAMPAIGN / 'support4m-graph-code-v1'


def run():
    assert not STUDY.exists() and not CODE.exists()
    feasibility = CAMPAIGN / 'support-4m-feasibility-v1/complete.json'
    result = json.loads(feasibility.read_text())
    assert result['conditional_chunking_bit_identical'] and result['symmetric_joint_matrix_bit_identical']
    assert all(r['supported'] for r in result['sparse_index_optimizer_probes'].values())
    pool = np.load(ROOT / 'qualified-selection/pool_store_rows.u32.npy', mmap_mode='r')
    anchors = np.array(pool[:4000000], dtype=np.uint32)
    original = ROOT / 'training/uniform-4000000/graph'
    gr = json.loads((original / 'complete.json').read_text())
    assert gr['status'] == 'passed' and sha256(original / 'store_rows.u32.npy') == gr['store_rows_sha256']
    np.testing.assert_array_equal(anchors, np.load(original / 'store_rows.u32.npy'))
    np.testing.assert_array_equal(anchors[:2000000], np.load(ROOT / 'training/uniform-2000000/graph/store_rows.u32.npy'))
    assert len(np.unique(anchors)) == 4000000 and np.all(anchors >= 260000)
    panel = CAMPAIGN / 'density-2m-v1'
    panel_plan = json.loads((panel / 'contract.json').read_text())
    for name, digest in panel_plan['prepared_files'].items():
        assert sha256(panel / name) == digest
    for role in ['reference', 'query']:
        assert np.intersect1d(anchors, np.load(panel / f'{role}_store_rows.u32.npy')).size == 0
    qualified = json.loads((ROOT / 'qualified-selection/complete.json').read_text())
    assert qualified['evaluation_pool_overlap_families'] == 0
    disk_guard(ROOT, 25 * 2**30)
    STUDY.mkdir()
    CODE.mkdir()
    for source in Path(__file__).parent.iterdir():
        if source.suffix in ['.py', '.json', '.patch']:
            shutil.copy2(source, CODE / source.name)
    write_json(CODE / 'manifest.json', {p.name: sha256(p) for p in sorted(CODE.iterdir()) if p.is_file()})
    source_ids = np.load(ROOT / 'candidate-pool/source_rows.u32.npy', mmap_mode='r')
    np.save(STUDY / 'anchor_store_rows.u32.npy', anchors)
    np.save(STUDY / 'anchor_source_rows.u32.npy', source_ids[anchors])
    models = {}
    for dimension in [2, 3]:
        model = CAMPAIGN / f'dose/constant-{dimension}d/u0300000/model.pt'
        models[str(dimension)] = {'path': str(model), 'sha256': sha256(model)}
    plan = {'status': 'registered', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'deadline_utc': '2026-10-18T00:25:27Z', 'anchors': 4000000,
        'purpose': 'Build qualified4M affinity and placement neighbors before a short-refinement support comparison',
        'nesting': 'Existing qualified native4M prefix; contains original2M support exactly; disjoint both evaluation panels and final roles',
        'metric': 'L2 normalize original FP16 embeddings inFP32 without recasting tohalf; index sqeuclidean, rerank FP32 cosine',
        'stored_neighbors': 300, 'perplexity_for_later_affinities': 100,
        'graph_search': {'witnesses': 512, 'seed': 2026101807, 'candidate_k': 512,
                         'attempts': [[1024, 8], [2048, 16], [4096, 32]],
                         'strict_recall90_and300_mean_min': .995, 'p10_min': .98},
        'placement_search': {'witnesses': 512, 'training_pool_slice': [14000000, 14000512],
                             'candidate_k': 128, 'stored_k': 30,
                             'attempts': [[256, 4], [512, 8], [1024, 16], [2048, 32]],
                             'strict_recall30_mean_min': .995, 'p10_min': 1.0},
        'independent_truth_witnesses': 'four full FP64 CPU dot-product boundaries for graphk90/k300 and placementk30',
        'graph_builder': {'metric': 'sqeuclidean', 'intermediate_graph_degree': 128, 'graph_degree': 64,
                          'build_algo': 'nn_descent', 'nn_descent_niter': 20},
        'whole_device_cap_bytes': 30000000000, 'rmm_allocation_limit_bytes': 28000000000,
        'RMM_peak_accounting': 'StatisticsResourceAdaptor below limiting adaptor; records allocation peak, separately from polled whole-device usage',
        'cpu_threads': 4, 'maximum_host_RSS_gib': 48, 'host_available_floor_gib': 16,
        'free_disk_floor_gib': 150, 'graph_program_cap_seconds': 3600,
        'additional_storage_plan_gib': 25,
        'proposed_total_followup_reservation_gib': 75,
        'future_reservation_not_yet_admitted_gib': 50,
        'new_coordinate_fits_admitted': False,
        'later_fit_intent': {'base_models': models, 'short_normal_steps': {'2d': 50, '3d': 200},
                            'early_exaggeration_steps': 0, 'perplexity': 100,
                            'initial_isotropic_scale_from2M': {'2d': 11.051044154855315, '3d': 14.144474107966042},
                            'requires': 'projection parity, bounded-memory affinity build, full-state restart/timing, fixed quality and execution contracts'},
        'qualified_receipt_sha256': sha256(ROOT / 'qualified-selection/complete.json'),
        'native4m_graph_receipt_sha256': sha256(original / 'complete.json'),
        'density_panel_contract_sha256': sha256(panel / 'contract.json'),
        'feasibility_receipt_sha256': sha256(feasibility),
        'prepared_files': {p.name: sha256(p) for p in STUDY.glob('*.npy')},
        'final_test_queries_used': False}
    write_json(STUDY / 'contract.json', plan)
    resource_plan = {'status': 'registered', 'large_contract_sha256': sha256(STUDY / 'contract.json'),
        'additional_storage_plan_gib': 25, 'reason': 'Only graph vectors, k300 graph, k30 lookup and IDs; later affinities/fits require remaining50GiB admission.',
        'persistent_array_bytes': 4000000 * (768 * 4 + 300 * 8 + 8) + 2005000 * 30 * 8,
        'whole_device_cap_bytes': 30000000000, 'rmm_allocation_limit_bytes': 28000000000}
    assert resource_plan['persistent_array_bytes'] < 25 * 2**30
    write_json(STUDY / 'resource-admission.json', resource_plan)
    write_json(STUDY / 'execution.json', {'contract_sha256': sha256(STUDY / 'contract.json'),
        'manifest_sha256': sha256(CODE / 'manifest.json'), 'resource_admission_sha256': sha256(STUDY / 'resource-admission.json')})
    print(json.dumps({'study': str(STUDY), **json.loads((STUDY / 'execution.json').read_text())}))


if __name__ == '__main__':
    run()
