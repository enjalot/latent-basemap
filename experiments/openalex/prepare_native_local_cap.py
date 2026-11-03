"""Register the local displacement-cap experiment before new map scores exist."""
import ast
import math
import os
from pathlib import Path
import shutil
import numpy as np
from scipy.spatial import cKDTree
from campaign_native_local_cap import C, ROOT, FROZEN, STUDY, read, write_json, sha256, now, guard
from local_cap_geometry import capped_coordinates, paired_bootstrap
import time


def run():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU-only preparation required')
    code = C / 'native-local-cap-code-v1'
    if STUDY.exists() or code.exists():
        raise FileExistsError('Attempt already registered')
    direct = np.array([[0, 0], [1, 1], [2, -1], [4, 3]], dtype=np.float32)
    placed = np.array([[3, 4], [1, 1], [2, 8], [-6, 3]], dtype=np.float32)
    radius = np.array([1., 5., 0., 2.])
    for multiplier in [.5, 1., 2.]:
        actual, fraction = capped_coordinates(direct, placed, radius, multiplier)
        expected = []
        for old, new, r in zip(direct, placed, radius):
            dx, dy = float(new[0])-float(old[0]), float(new[1])-float(old[1])
            length = math.sqrt(dx*dx+dy*dy)
            t = min(1., multiplier*r/length) if length else 0.
            expected.append([float(old[0])+t*dx, float(old[1])+t*dy])
        np.testing.assert_array_equal(actual, np.array(expected, dtype=np.float32))
        assert np.all((fraction >= 0) & (fraction <= 1))
        np.testing.assert_array_equal(actual[1:3], direct[1:3])
    anchors = np.random.default_rng(17).normal(size=(64, 3))
    queries = np.random.default_rng(18).normal(size=(23, 3))
    tree = cKDTree(anchors)
    small = tree.query(queries, k=[15], workers=1)[0][:, 0]
    large = tree.query(np.concatenate([queries, 100+queries]), k=[15], workers=1)[0][:23, 0]
    np.testing.assert_array_equal(small, large)
    exact = np.sort(np.linalg.norm(anchors[None]-queries[:, None], axis=2), axis=1)[:, 14]
    np.testing.assert_allclose(small, exact, atol=1e-14, rtol=0)
    delta = np.random.default_rng(19).normal(size=(17, 54))
    delta[:, 1] = -delta[:, 0]
    actual = paired_bootstrap(delta, 213, 2026101731)
    draw = np.random.default_rng(2026101731).integers(0, 17, size=(213, 17))
    expected = np.array([delta[index].mean(axis=0) for index in draw])
    np.testing.assert_allclose(actual, expected, atol=2e-15, rtol=0)
    np.testing.assert_array_equal(actual[:, 1], -actual[:, 0])
    inputs = dict(read(C / 'native-mode-blend-v1/contract.json')['input_sha256'])
    for path in [C / 'native-mode-blend-v1/contract.json', C / 'native-mode-blend-v1/summary.json',
                 C / 'native-mode-blend-v1/result-audit.json', C / 'native-anchor-placement-2m-v1/contract.json',
                 C / 'training-generalization-v1/identity-audit.json', C / 'training-generalization-v1/result-audit.json',
                 C / 'large-tsne-2m-v1/anchor_store_rows.u32.npy']:
        inputs[str(path)] = sha256(path)
    for dimension in [2, 3]:
        for name in [f'native-{dimension}d-complete.json', f'native-{dimension}d-training.f32.npy']:
            path = C / 'training-generalization-v1' / name
            inputs[str(path)] = sha256(path)
    anchor_ids = np.load(C / 'large-tsne-2m-v1/anchor_store_rows.u32.npy')
    refs = np.load(C / 'density-2m-v1/reference_store_rows.u32.npy')
    query_ids = np.load(C / 'density-2m-v1/query_store_rows.u32.npy')
    assert not len(np.intersect1d(anchor_ids, refs, assume_unique=True))
    assert not len(np.intersect1d(anchor_ids, query_ids, assume_unique=True))
    names = ['campaign_native_local_cap.py', 'local_cap_geometry.py', 'prepare_native_local_cap.py']
    directory = Path(__file__).parent
    for name in names:
        ast.parse((directory / name).read_text())
    STUDY.mkdir()
    guard(time.monotonic(), 'registering')
    plan = {'status': 'registered', 'created_utc': now(), 'deadline_utc': '2026-10-18T00:25:27Z',
        'hypothesis': 'An inductive local-spacing bound on native-mode displacement may preserve broad recovery while improving tight recall.',
        'registration_timing': 'After direct/full-mode/uniform-blend results, before any local-cap map score. Adaptive reused development data.',
        'dimensions': [2, 3], 'multipliers': [.5, 1., 2.], 'anchor_radius_rank': 15,
        'radius_rule': 'FP64 Euclidean distance from the unchanged direct coordinate to its15th nearest fixed300K native training-anchor coordinate, among all2M anchors. No evaluation point defines the radius; no query self-removal.',
        'coordinate_rule': 'float32(direct + min(1, multiplier*radius/norm(mode-direct))*(mode-direct)), evaluated inFP64; zero displacement uses fraction0; zero radius leaves direct unchanged.',
        'rounding_rule': 'PrecastFP64 movement bounded by multiplier*radius. Allow postcast distance excess up to4*eps32*max(1,norm(direct)); record actual maximum excess and scalar witnesses.',
        'references': [250000, 2000000], 'queries': 5000, 'same_pointwise_rule_on_both_panels': True,
        'metrics': ['original_B15', 'original_B250', 'original_B2000', 'original_continuity',
                    'dense_B15', 'dense_B250', 'dense_B2000', 'dense_B16000', 'dense_continuity'],
        'bootstrap_family_size': 54, 'bootstrap_resamples': 50000, 'bootstrap_seed': 2026101731,
        'uncertainty': 'Shared paired-query resamples across all6candidates and9metrics; Bonferroni percentile intervals .025/54 and1-.025/54; conditional on fixed fits and reused development queries.',
        'screen': {'both_panel_tight_gain_min': .01, 'both_tight_family_lower_min': 0,
                   'broader_max_loss': .005, 'all12budget_field_decade_type_macro_max_loss': .01,
                   'both_continuity_max_loss': .005, 'automatic_promotion': False},
        'scope': 'A local geometric cap, separate from the failed constant-alpha interpolation. Fixed radii and caps; no finer cap sweep authorized by this contract.',
        'input_sha256': inputs, 'frozen_scoring_manifest_sha256': sha256(FROZEN / 'manifest.json'),
        'active_cpu_elapsed_cap_seconds': 900, 'cpu_threads': 4, 'rss_cap_gib': 4,
        'available_host_floor_gib': 16, 'free_disk_floor_gib': 150,
        'additional_storage_plan_gib': .35, 'campaign_storage_plan_gib': 135.5,
        'gpu_used': False, 'final_test_queries_used': False, 'full125m_projection_complete': False}
    write_json(STUDY / 'contract.json', plan)
    write_json(STUDY / 'cpu-preflight.json', {'status': 'passed', 'created_utc': now(),
        'scalar_capping_and_zero_cases': True, 'radius_batch_invariance_and_exhaustive_oracle': True,
        'shared_bootstrap_matches_direct_query_means': True, 'perfect_anticorrelation_preserved': True,
        'training_anchors_disjoint_from_both_panels': True, 'syntax_files': names})
    code.mkdir()
    for name in names:
        shutil.copyfile(directory / name, code / name)
    write_json(code / 'manifest.json', {name: sha256(code / name) for name in names})
    write_json(STUDY / 'execution.json', {'status': 'prepared', 'created_utc': now(),
        'contract_sha256': sha256(STUDY / 'contract.json'), 'manifest_sha256': sha256(code / 'manifest.json'),
        'preflight_sha256': sha256(STUDY / 'cpu-preflight.json'), 'frozen_code': str(code)})
    print({'study': str(STUDY), 'contract_sha256': sha256(STUDY / 'contract.json'),
           'manifest_sha256': sha256(code / 'manifest.json'), 'new_map_scores': 'not_started'})


if __name__ == '__main__':
    run()
