"""Qualify and register one native-initialized t-SNE fit before its results exist."""
import ast
import importlib.metadata
import os
from pathlib import Path
import pickle
import shutil
import time
import numpy as np
from openTSNE import TSNE, affinity, nearest_neighbors, initialization
from threadpoolctl import threadpool_limits
from native_init_tsne_common import (C, STUDY, FROZEN, CAP_CODE, BASELINE, PARENT, ROOT,
    read, now, checked, sha256, write_json, native_initialization, make_embedding, disk_guard)


def run():
    started = time.monotonic()
    code = C/'native-init-tsne-code-v1'
    if STUDY.exists() or code.exists():
        raise FileExistsError('Previous registered attempt exists')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU-only preparation required')
    disk_guard(ROOT, 25*2**30)
    if importlib.metadata.version('openTSNE') != '1.0.4':
        raise ValueError('Changed openTSNE version')
    native = np.load(C/'training-generalization-v1/native-2d-training.f32.npy')
    checked(C/'training-generalization-v1/native-2d-training.f32.npy',
            '04be86823f8d72b47d6f302b2cf8dccba830c79b3f9d3f5a56abc8deaca84465')
    if native.shape != (2000000, 2):
        raise ValueError('Wrong anchor count')
    initial = native_initialization(native)
    # Independent expression: FP64 centering, then original FP32 rescaling and jitter.
    oracle = (native.astype(np.float64)-np.sum(native.astype(np.float64), axis=0)/len(native)).astype(np.float32)
    oracle /= np.std(oracle[:, 0])/1e-4
    oracle += np.random.RandomState(0).normal(0, np.std(oracle[:, 0])*.01, oracle.shape)
    np.testing.assert_array_equal(initial, oracle)
    np.testing.assert_array_equal(initial, native_initialization(native))
    if not np.isfinite(initial).all() or abs(np.std(initial[:, 0])-1e-4) > 1e-7:
        raise ValueError('Incorrect starting scale')
    anchor_ids = np.load(BASELINE/'anchor_store_rows.u32.npy')
    np.testing.assert_array_equal(anchor_ids, np.load(ROOT/'training/uniform-2000000/graph/store_rows.u32.npy'))
    for rel in ['reference_store_rows.u32.npy', 'query_store_rows.u32.npy']:
        if len(np.intersect1d(anchor_ids, np.load(C/'density-2m-v1'/rel), assume_unique=True)):
            raise ValueError('Training/evaluation overlap')
    # Training-only fixture exercises the actual FFT optimizer and pickle boundary.
    graph = BASELINE/'graph'
    x = np.asarray(np.load(graph/'anchor-vectors.f32.npy', mmap_mode='r')[:512], dtype=np.float64)
    norms = np.sum(x*x, axis=1)
    squared = np.maximum(0, norms[:, None]+norms[None, :]-2*x@x.T)
    np.fill_diagonal(squared, np.inf)
    neighbors = np.argsort(squared, axis=1)[:, :90]
    distances = np.sqrt(np.take_along_axis(squared, neighbors, axis=1))
    original = affinity.PerplexityBasedNN(perplexity=30,
        knn_index=nearest_neighbors.PrecomputedNeighbors(neighbors, distances), n_jobs=4, random_state=0)
    affinities = affinity.PrecomputedAffinities(original.P, normalize=False)
    restart_cases = []
    for exaggeration in [12, 1]:
        fresh = make_embedding(affinities, native_initialization(native[:512]), jobs=4, verbose=False)
        if fresh.optimizer.gains is not None or fresh.optimizer.update is not None:
            raise ValueError('Fresh optimizer is not empty')
        first = pickle.loads(pickle.dumps(fresh, protocol=pickle.HIGHEST_PROTOCOL))
        split = pickle.loads(pickle.dumps(fresh, protocol=pickle.HIGHEST_PROTOCOL))
        for i in range(2):
            for item in [first, split]:
                item.optimize(50, exaggeration=exaggeration, momentum=.8, learning_rate='auto', inplace=True)
            if i == 0:
                split = pickle.loads(pickle.dumps(split, protocol=pickle.HIGHEST_PROTOCOL))
        for left, right in [(np.asarray(first), np.asarray(split)),
                            (first.optimizer.gains, split.optimizer.gains),
                            (first.optimizer.update, split.optimizer.update)]:
            np.testing.assert_array_equal(left, right)
        np.testing.assert_array_equal(first.affinities.P.data, split.affinities.P.data)
        restart_cases.append({'exaggeration': exaggeration, 'chunk_updates': [50, 50], 'exact_pickle_replay': True})
    paths = [C/'training-generalization-v1/native-2d-training.f32.npy',
             C/'training-generalization-v1/native-2d-complete.json', C/'training-generalization-v1/identity-audit.json',
             C/'training-generalization-v1/result-audit.json', BASELINE/'contract.json',
             BASELINE/'preparation-audit.json', BASELINE/'anchor_store_rows.u32.npy',
             BASELINE/'anchor_source_rows.u32.npy', PARENT/'contract.json', PARENT/'complete.json', PARENT/'state.pkl',
             C/'density-2m-v1/contract.json', C/'density-2m-v1/query_source_rows.u32.npy',
             C/'density-2m-v1/reference_store_rows.u32.npy', C/'density-2m-v1/query_store_rows.u32.npy',
             ROOT/'validation/query-metadata.json', ROOT/'validation/source-truth/complete.json',
             C/'density-2m-v1/source-truth/complete.json', C/'native-local-cap-v1/result-audit.json',
             C/'affinity-fittedP-audit-v1/complete.json']
    search = BASELINE/'placement-search'
    paths += [search/'complete.json']+[search/name for name in read(search/'complete.json')['files']]
    for iteration in [750, 1250, 2250]:
        folder = PARENT/f'i{iteration:05d}'
        paths += [folder/'complete.json', folder/'placed/complete.json', folder/'placed/evaluation-density.f32.npy',
                  BASELINE/f'audits/p100-2d-s0-i{iteration:05d}.json']
        for panel in ['original250k', 'density2m']:
            paths += [folder/panel/'score.json', folder/panel/'recall.f64.npy']
    for panel in ['original250k', 'density2m']:
        folder = C/'native-local-cap-v1/control-2d'/panel
        paths += [folder/name for name in ['score.json', 'recall.f64.npy', 'continuity.f64.npy']]
    package = Path(initialization.__file__).parent
    paths += [package/name for name in ['initialization.py', 'tsne.py', 'affinity.py']]
    inputs = {str(p): sha256(p) for p in paths}
    checked(PARENT/'state.pkl', read(PARENT/'complete.json')['checkpoint_sha256'])
    names = ['native_init_tsne_common.py', 'fit_native_init_tsne.py', 'score_native_init_tsne.py',
             'run_native_init_tsne.py', 'prepare_native_init_tsne.py']
    for name in names:
        ast.parse((Path(__file__).parent/name).read_text())
    if time.monotonic()-started > 600:
        raise TimeoutError('Preparation cap exceeded')
    STUDY.mkdir()
    np.save(STUDY/'initialization.f32.npy', initial)
    plan = {'status': 'registered', 'created_utc': now(), 'deadline_utc': '2026-10-18T00:25:27Z',
        'hypothesis': 'A trained native map may provide initialization that retains broader recovery during t-SNE local refinement.',
        'registration_timing': 'After PCA t-SNE and native placement results; before any native-initialized t-SNE fit or score.',
        'dimension': 2, 'anchors': 2000000, 'seed': 0,
        'initialization': 'Fixed300K native2D training coordinates; center inFP64 then castFP32; openTSNE rescale first-coordinate std to1e-4 and add1% Gaussian jitter withRandomState0.',
        'initialization_sha256': sha256(STUDY/'initialization.f32.npy'),
        'native_coordinate_limitation': 'CPUFP32 on normalized-half inputs; eight GPU witnesses within1e-5; not byte-exact GPU inference.',
        'joint_affinities': 'Reuse only immutable completed2D p100 jointP, not optimized coordinates or momentum. No live3D checkpoint read.',
        'optimization': 'Fresh optimizer; sameFFT16threads,250early steps at12x,2000normal steps, momentum0.8,dof1,autoLR;50-step checkpoints.',
        'milestones_total_iterations': [750, 1250, 2250],
        'placement': 'Same qualified2M source lookup and mode30_tau005_nojitter; queries are the last5K of2,005,000 rows.',
        'reference_panels': [250000, 2000000], 'queries': 5000,
        'metrics': ['original_B15', 'original_B250', 'original_B2000', 'original_continuity',
                    'dense_B15', 'dense_B250', 'dense_B2000', 'dense_B16000', 'dense_continuity'],
        'controls': ['same_iterations_PCA', 'direct300K'],
        'bootstrap_family_size': 54, 'bootstrap_resamples': 50000, 'bootstrap_seed': 2026101733,
        'uncertainty': 'Shared paired query bootstrap;54 contrasts even if some snapshots incomplete; Bonferroni percentile tails .025/54. Onefit, reused development, not independent confirmation.',
        'screen': {'both_tight_gains_vs_direct_min': .01, 'both_tight_gain_CI_lower_vs_direct_min': 0,
                   'all_broader_recall_max_loss_vs_direct': .005, 'both_continuity_max_loss_vs_direct': .005,
                   'all12budget_field_decade_type_macro_max_loss_vs_direct': .01,
                   'both_tight_recalls_max_loss_vs_PCA': .005,
                   'original_B2000_and_dense_B16000_gain_vs_PCA_min': .01,
                   'both_widest_gain_CI_lower_vs_PCA_min': 0, 'automatic_promotion': False},
        'prior_counterevidence': 'Card065 neural PCA-supervised initialization failed; different direction of transfer, objective and corpus. ExistingPCA t-SNE is already informative initialization.',
        'input_sha256': inputs, 'priority_manifest_sha256': sha256(FROZEN/'manifest.json'),
        'cap_manifest_sha256': sha256(CAP_CODE/'manifest.json'),
        'cpu_fit_elapsed_cap_seconds': 5400, 'cpu_scoring_elapsed_cap_seconds': 900,
        'program_elapsed_cap_seconds': 7200, 'termination_checkpoint_grace_seconds': 60,
        'preparation_elapsed_cap_seconds': 600, 'cpu_threads_fit': 16, 'cpu_threads_score': 4,
        'fit_rss_cap_gib': 48, 'score_rss_cap_gib': 8, 'host_available_floor_gib': 16,
        'free_disk_floor_gib': 150, 'additional_storage_plan_gib': 25,
        'campaign_storage_plan_gib': 160.5, 'start_after': 'Existing large-tSNE CPU controller, all fit children and scorer have actually exited.',
        'cost_scope': 'Additional fitting/placement/scoring; prior native training/projection and graph costs are reused and must be reported separately.',
        'final_test_queries_used': False, 'gpu_used': False, 'full125m_projection_complete': False}
    write_json(STUDY/'contract.json', plan)
    write_json(STUDY/'preflight.json', {'status': 'passed', 'created_utc': now(),
        'independent_initialization_formula_exact': True, 'training_evaluation_disjoint': True,
        'fresh_optimizer_empty': True, 'restart_cases': restart_cases,
        'initialization_std': np.std(initial, axis=0).tolist(),
        'seconds': time.monotonic()-started, 'syntax_files': names, 'quality_scores_produced': False})
    code.mkdir()
    for name in names:
        shutil.copyfile(Path(__file__).parent/name, code/name)
    write_json(code/'manifest.json', {name: sha256(code/name) for name in names})
    write_json(STUDY/'execution.json', {'status': 'prepared', 'created_utc': now(),
        'contract_sha256': sha256(STUDY/'contract.json'), 'manifest_sha256': sha256(code/'manifest.json'),
        'preflight_sha256': sha256(STUDY/'preflight.json'), 'frozen_code': str(code)})
    print({'study': str(STUDY), 'contract_sha256': sha256(STUDY/'contract.json'),
           'manifest_sha256': sha256(code/'manifest.json'), 'seconds': time.monotonic()-started})


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        run()
