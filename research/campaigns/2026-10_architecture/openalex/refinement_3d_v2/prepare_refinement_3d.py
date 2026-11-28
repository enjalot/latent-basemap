"""Freeze short normal-phase refinement before any production update or score."""
import ast
import shutil
import subprocess
from refinement_3d_common import *


def run():
    started = time.monotonic(); assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    if STUDY.exists() or CODE.exists():
        raise FileExistsError('Preserve prior refinement preparation')
    guard(rss_gib=4)
    names = ['refinement_3d_common.py', 'fit_refinement_3d.py', 'score_refinement_3d.py',
             'run_refinement_3d.py', 'render_refinement_3d.py', 'prepare_refinement_3d.py', 'qualify_refinement_3d.py']
    for name in names:
        ast.parse(Path(__file__).with_name(name).read_text())
    assert read(C/'native-refinement-transport-prep-v1/complete.json')['status'] == 'passed_transport_math_only'
    assert read(C/'compact-tsne-state-canary-v2/complete.json')['status'] == 'passed_512_anchor_canary_only'
    inputs = {}
    def add(path, expected=None):
        path = Path(path); actual = sha256(path)
        if expected is not None:
            assert actual == expected, path
        inputs[str(path)] = actual
    paths = [NATIVE, DIRECT, RADIUS,
        C/'native-local-cap-v1/radius-3d.json', C/'native-local-cap-v1/result-audit.json',
        C/'native-refinement-transport-prep-v1/complete.json',
        C/'compact-tsne-state-canary-v2/complete.json', C/'compact-tsne-state-canary-v2/execution.json',
        C/'compact-tsne-state-canary-v1/terminal.json', C/'compact-tsne-state-diagnostic-v1/complete.json',
        C/'training-generalization-v1/native-3d-complete.json', C/'training-generalization-v1/identity-audit.json',
        C/'native-init-tsne-2m-v1/summary.json', C/'native-init-tsne-2m-v1/result-audit.json',
        C/'density-300k-v1/maps/2m-constant-3d-300000/complete.json', C/'density-2m-v1/contract.json',
        ROOT/'validation/query-metadata.json', ROOT/'qualified-selection/complete.json',
        ROOT/'training/uniform-2000000/graph/store_rows.u32.npy',
        C/'large-tsne-2m-v1/anchor_store_rows.u32.npy', C/'large-tsne-2m-v1/graph/complete.json',
        PARENT/'contract.json', PARENT/'complete.json', PARENT/'state.pkl',
        PARENT/'i02250/anchors.f32.npy', PARENT/'i02250/complete.json',
        CALIBRATION, CALIBRATION.parent/'complete.json', C/'large-tsne-3d-completion-v1/result-audit.json',
        C/'large-tsne-2m-v1/graph/anchor-vectors.f32.npy',
        PRIOR/'terminal.json', PRIOR/'summary.json', PRIOR/'result-audit.json', PRIOR/'figures-v1/visual-review.json',
        PRIOR/'full-restart-qualification.json',
        C/'native-refinement-3d-v1/contract.json', C/'native-refinement-3d-v1/terminal.json',
        C/'native-refinement-3d-v1/full-restart-qualification.json',
        C/'native-refinement-3d-v1/timing-refusal-review.json',
        BEST/'coordinates.f32.npy', BEST/'complete.json', C/'normalization-local-cap-v1/result-audit.json',
        C/'affinity-fittedP-audit-v1/complete.json', SEARCH/'complete.json',
        SEARCH/'nearest.u32.npy', SEARCH/'cosine.f32.npy']
    for name in ['reference_store_rows.u32.npy', 'query_store_rows.u32.npy', 'query_source_rows.u32.npy']:
        paths.append(C/'density-2m-v1'/name)
    for folder in [ROOT/'validation/source-truth', C/'density-2m-v1/source-truth']:
        paths.extend(folder/name for name in ['complete.json', 'offsets.u64.npy', 'reference_indices.u32.npy', 'mass.f64.npy'])
    for panel in ['original250k', 'density2m']:
        for folder in [C/'native-local-cap-v1/control-3d'/panel, BEST/panel]:
            paths.extend(folder/name for name in ['score.json', 'recall.f64.npy', 'continuity.f64.npy'])
    for name in ['tsne.py', 'affinity.py', 'initialization.py']:
        paths.append(C/'tsne-env/lib/python3.12/site-packages/openTSNE'/name)
    for path in paths:
        guard(rss_gib=4); add(path)
    checked(NATIVE, read(C/'training-generalization-v1/native-3d-complete.json')['files'][NATIVE.name])
    checked(PARENT/'state.pkl', read(PARENT/'complete.json')['checkpoint_sha256'])
    checked(DIRECT, read(DIRECT.parent/'complete.json')['coordinate_sha256'])
    # Independent scale calculation uses mean squared radius rather than covariance.
    native = np.asarray(np.load(NATIVE), dtype=np.float64)
    pca = np.asarray(np.load(CALIBRATION), dtype=np.float64)
    assert native.shape == pca.shape == (2000000, 3)
    native_centered, pca_centered = native-native.mean(axis=0), pca-pca.mean(axis=0)
    derived = float(np.sqrt(np.mean(np.sum(pca_centered*pca_centered, axis=1))/
                           np.mean(np.sum(native_centered*native_centered, axis=1))))
    scale = float(np.sqrt(np.trace((pca_centered.T@pca_centered)/len(pca)) /
                          np.trace((native_centered.T@native_centered)/len(native))))
    checked(CALIBRATION, read(CALIBRATION.parent/'complete.json')['coordinate_sha256'])
    checked(BEST/'coordinates.f32.npy', read(BEST/'complete.json')['binding']['coordinate_sha256'])
    assert read(PRIOR/'result-audit.json')['status'] == 'passed'
    assert read(C/'large-tsne-3d-completion-v1/result-audit.json')['status'] == 'passed'
    assert read(C/'normalization-local-cap-v1/result-audit.json')['status'] == 'passed'
    fingerprints = read(PRIOR/'full-restart-qualification.json')['binding']['affinity_fingerprints']
    calibration_fingerprints = read(CALIBRATION.parent/'complete.json')['final_fingerprints']
    assert all(calibration_fingerprints['P_'+key] == value for key, value in fingerprints.items())
    np.testing.assert_allclose(derived, scale, atol=1e-12, rtol=1e-12)
    initial = native_centered*scale
    assert np.isfinite(initial).all() and np.max(abs(initial.mean(axis=0))) < 1e-10
    ids = np.load(C/'large-tsne-2m-v1/anchor_store_rows.u32.npy')
    np.testing.assert_array_equal(ids, np.load(ROOT/'training/uniform-2000000/graph/store_rows.u32.npy'))
    assert ids.shape == (2000000,) and ids.min() >= 260000
    for name in ['reference_store_rows.u32.npy', 'query_store_rows.u32.npy']:
        assert not np.intersect1d(ids, np.load(C/'density-2m-v1'/name)).size
    # Distinct values make reversed cap contrasts and baseline signs visible.
    fixture = np.arange(8*3*9).reshape(8, 3, 9)
    direct = [fixture[j]-fixture[k] for j in range(2, 8) for k in range(2)]
    direct += [fixture[2*j+3]-fixture[2*j+2] for j in range(3)]
    matrix = np.zeros((15, 8), dtype=int)
    for j in range(6):
        for k in range(2):
            matrix[2*j+k, k] = -1; matrix[2*j+k, j+2] = 1
    for j in range(3):
        matrix[j+12, 2*j+2] = -1; matrix[j+12, 2*j+3] = 1
    np.testing.assert_array_equal(np.concatenate(direct, axis=1), np.einsum('ck,kqm->qcm', matrix, fixture).reshape(3, 135))
    CODE.mkdir(); STUDY.mkdir()
    np.save(STUDY/'initialization.f64.npy', initial)
    for name in names:
        shutil.copyfile(Path(__file__).with_name(name), CODE/name)
    write_json(CODE/'manifest.json', {name: sha256(CODE/name) for name in names})
    plan = {'status': 'prepared_pending_prior_completion_review', 'created_utc': now(),
        'hypothesis': 'Short normal-phase t-SNE may improve native local geometry without erasing its broad layout; interpolate anchor movements so unseen zero-step coordinates remain exactly unchanged.',
        'registration_timing': 'After completed audited2D normal-phase results; before any3D normal-phase qualification or production updates/scores.',
        'dimension': 3, 'training_anchors': 2000000, 'initialization': 'Native300K training coordinates centered inFP64 and isotropically scaled to completed3D PCA2250 training RMS; no jitter.',
        'scale': scale, 'initialization_sha256': sha256(STUDY/'initialization.f64.npy'),
        'affinity_fingerprints': fingerprints,
        'affinities': 'Same immutable completed2D p100 jointP; no momentum or coordinates inherited from t-SNE parent.',
        'optimization': 'Fresh optimizer;Barnes-Hut16threads,theta.5,dof1,momentum.8,autoLR=N,exaggeration1;zero early-exaggeration steps;max_step_norm5.',
        'milestones': MILESTONES, 'qualification': 'Full2M continuous4 versus2+compact-save2; exact coordinates/gains/update/parameters, immutable caller state andP; diagnostic KL tolerates1e-10. Eight canary updates discarded.',
        'checkpoint': 'Coordinates, gains, update and parameters plus external immutableP binding; compact arrays144MB rather than repeated11GB P. Atomic rolling writes and immutable milestone hardlinks.',
        'transport': 'Original directnative outputs plus softmax(cosine/.05)-weighted30 anchor displacement divided by initialization scale. Same per-point rule for both reference panels and queries.',
        'caps': [None, 2.], 'radius': 'Unchanged15th nearest originalnative training-anchor radius; no query-defined scale.',
        'zero_step': 'All2005000 stored direct coordinates reproduce bit-exactly in both modes; no mode-placement offset at baseline.',
        'metrics': METRICS, 'family_size': 135, 'bootstrap_resamples': 100000, 'bootstrap_seed': 2026101761,
        'contrasts': 'Six candidates versus both directnative300K and learned-logit-cap2 controls times9metrics; three cap-minus-uncapped comparisons times9metrics.',
        'screen': 'For each candidate versus each control: bothB15gain>=.01 with positive family95lower; all broad/continuity differences>=-.005; minimum of12 recall/continuity cohort macros>=-.01. Overall pass requires both control screens. Cap differences descriptive.',
        'interpretation': 'One initialization and reused development queries; prospective within-study correction, not independent confirmation. This is local movement interpolation, not LAMP affine Procrustes.',
        'dependencies': {str(p): sha256(p/'manifest.json') for p in DEPENDENCIES}, 'input_sha256': inputs,
        'wait_for_actual_exit': [read(PRIOR/'window.json')['controller'], read(C/'native-refinement-3d-v1/window.json')['controller']],
        'fit_window_seconds': 5400, 'program_window_seconds': 6600, 'fit_RSS_limit_gib': 48, 'score_RSS_limit_gib': 8,
        'fresh_timing_gate': 'Beforeproduction:4step full2M reference rate predicts200steps with50%headroom+120seconds; must fit remaining fit window.',
        'fit_threads': 16, 'score_threads': 4, 'available_host_floor_gib': 16, 'free_disk_floor_gib': 150,
        'additional_storage_plan_gib': 3, 'campaign_storage_plan_gib': 211.89,
        'no_automatic_promotion_or_further_extension': True, 'GPU_used': False, 'final_test_queries_used': False,
        'deadline_utc': '2026-10-18T00:25:27Z'}
    old_plan = read(C/'native-refinement-3d-v1/contract.json')
    science_keys = ['dimension', 'training_anchors', 'initialization', 'scale', 'initialization_sha256',
        'affinity_fingerprints', 'affinities', 'optimization', 'milestones', 'qualification', 'checkpoint',
        'transport', 'caps', 'radius', 'zero_step', 'metrics', 'family_size', 'bootstrap_resamples',
        'bootstrap_seed', 'contrasts', 'screen', 'interpretation', 'dependencies']
    assert all(plan[k] == old_plan[k] for k in science_keys)
    write_json(STUDY/'scientific-settings-diff.json', {'status':'identical_scientific_settings',
        'original_contract_sha256':sha256(C/'native-refinement-3d-v1/contract.json'),
        'checked_keys':science_keys, 'original_production_updates':0,
        'fit_window_change_seconds':[3600,5400], 'program_window_change_seconds':[4800,6600],
        'changed_scope':'Separate bounded runtime after timing-only refusal; original preserved.'})
    write_json(STUDY/'contract.json', plan)
    write_json(STUDY/'execution.json', {'contract_sha256': sha256(STUDY/'contract.json'),
        'manifest_sha256': sha256(CODE/'manifest.json'), 'controller': str(CODE/'run_refinement_3d.py')})
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
    command = 'import importlib; modules='+repr([n[:-3] for n in names])+'; [importlib.import_module(m) for m in modules]'
    result = subprocess.run([str(C/'tsne-env/bin/python'), '-c', command], cwd=CODE, env=env,
                            text=True, capture_output=True, timeout=60)
    if result.returncode:
        raise RuntimeError('Frozen imports failed: '+result.stderr)
    result = subprocess.run([str(C/'tsne-env/bin/python'), str(CODE/'qualify_refinement_3d.py')],
        env=dict(env, OMP_NUM_THREADS='16'), text=True, capture_output=True, timeout=180)
    if result.returncode:
        raise RuntimeError('3Dcanary failed: '+result.stderr)
    assert read(STUDY/'preparation-checks/complete.json')['status'] == 'passed_3d_transport_and_small_BH_restart'
    result = subprocess.run(['/home/enjalot/code/latent-basemap/.venv/bin/python', str(CODE/'run_refinement_3d.py')],
        env=env, text=True, capture_output=True, timeout=60)
    assert result.returncode != 0 and 'decision.json' in result.stderr
    assert not any((STUDY/name).exists() for name in ['window.json', 'fit', 'terminal.json'])
    write_json(STUDY/'preparation.json', {'status': 'passed_preparation_only', 'completed_utc': now(),
        'contract_sha256': sha256(STUDY/'contract.json'), 'manifest_sha256': sha256(CODE/'manifest.json'),
        'independent_RMS_scale_formula_matches': True, 'training_evaluation_ID_disjointness_rechecked': True,
        'all_input_bytes_rehashed': True, 'all135_contrast_signs_checked': True,
        'small3D_restart_and_transport_checks': str(STUDY/'preparation-checks/complete.json'),
        'small3D_restart_and_transport_sha256': sha256(STUDY/'preparation-checks/complete.json'),
        'scale_factor': scale,
        'frozen_modules_imported': True, 'missing_decision_controller_refusal_before_window': True,
        'full2M_restart_qualification_pending': True, 'new_fit_admitted': False,
        'calibration_reference': str(CALIBRATION),
        'native_radial_RMS': float(np.sqrt(np.mean(np.sum(native_centered**2, axis=1)))),
        'calibration_radial_RMS': float(np.sqrt(np.mean(np.sum(pca_centered**2, axis=1)))),
        'seconds': time.monotonic()-started, 'final_test_queries_used': False})
    print(json.dumps({'study': str(STUDY), 'seconds': time.monotonic()-started,
                      'contract_sha256': sha256(STUDY/'contract.json'), 'manifest_sha256': sha256(CODE/'manifest.json')}))


if __name__ == '__main__':
    run()
