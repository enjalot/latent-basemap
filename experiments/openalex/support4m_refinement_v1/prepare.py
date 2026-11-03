"""Register the fixed support comparison before any new coordinate fit or score."""
import ast
import subprocess
from support_common import *


def run():
    guard(rss_gib=8)
    assert not STUDY.exists() and not CODE.exists()
    receipt = read(AFFINITY / 'complete.json')
    assert receipt['status'] == read(AFFINITY / 'terminal.json')['status'] == 'complete'
    assert read(AFFINITY / 'independent-array-audit.json')['status'] == 'passed'
    for name in ['launch.json', 'worker-launch.json']:
        assert not Path('/proc', str(read(AFFINITY / name)['pid'])).exists()
    assert read(PROJECTION / 'independent-array-audit.json')['status'] == 'passed'
    assert shutil.disk_usage(C).free > 153 * 2**30
    needed = [AFFINITY / n for n in ['complete.json', 'terminal.json', 'independent-array-audit.json',
        'data.f64.npy', 'indices.i64.npy', 'indptr.i64.npy']]
    for name in ['data.f64.npy', 'indices.i64.npy', 'indptr.i64.npy']:
        checked(AFFINITY / name, receipt['files'][name])
    needed += [PROJECTION / n for n in ['contract.json', 'complete.json', 'independent-array-audit.json']]
    needed += [C / 'support4m-graph-v1' / n for n in ['preparation-complete.json', 'independent-array-audit.json', 'anchor_store_rows.u32.npy']]
    needed += [SEARCH / n for n in ['nearest.u32.npy', 'cosine.f32.npy', 'complete.json']]
    for name in ['nearest.u32.npy', 'cosine.f32.npy']:
        checked(SEARCH / name, read(SEARCH / 'complete.json')['files'][name])
    needed += [ROOT / 'validation/query-metadata.json', ROOT / 'qualified-selection/complete.json',
        C / 'density-2m-v1/contract.json', C / 'support4m-affinity-v1/contract.json']
    for d in [2, 3]:
        p = paths(d)
        assert read(p['leader'] / 'result-audit.json')['status'] == 'passed'
        needed += [p['direct'], p['direct'].parent / 'complete.json', p['native'], p['initial'],
            p['incumbent_map'], p['incumbent_map'].parent / 'complete.json',
            p['leader'] / 'result-audit.json', MATH_PATHS[d]]
        for folder in [C / f'native-local-cap-v1/control-{d}d', p['incumbent_scores']]:
            for panel in ['original250k', 'density2m']:
                needed += [folder / panel / n for n in ['score.json', 'recall.f64.npy', 'continuity.f64.npy']]
    needed += [C / 'density-2m-v1' / n for n in ['reference_store_rows.u32.npy', 'query_store_rows.u32.npy', 'query_source_rows.u32.npy']]
    for folder in [ROOT / 'validation/source-truth', C / 'density-2m-v1/source-truth']:
        needed += [folder / n for n in ['complete.json', 'offsets.u64.npy', 'reference_indices.u32.npy', 'mass.f64.npy']]
    for name in ['tsne.py', 'affinity.py', 'initialization.py']:
        needed.append(C / 'tsne-env/lib/python3.12/site-packages/openTSNE' / name)
    inputs = {}
    for path in needed:
        guard(rss_gib=8)
        inputs[str(path)] = sha256(path)
    ids = np.load(C / 'support4m-graph-v1/anchor_store_rows.u32.npy')
    refs = np.load(C / 'density-2m-v1/reference_store_rows.u32.npy')
    queries = np.load(C / 'density-2m-v1/query_store_rows.u32.npy')
    np.testing.assert_array_equal(queries, np.arange(250000, 255000))
    assert ids.shape == (4000000,) and np.all(ids >= 260000)
    assert np.intersect1d(ids, np.r_[refs, queries]).size == 0
    for path in Path(__file__).parent.glob('*.py'):
        ast.parse(path.read_text())
    STUDY.mkdir()
    CODE.mkdir()
    for path in Path(__file__).parent.iterdir():
        if path.is_file() and path.suffix in ['.py', '.json', '.patch']:
            shutil.copy2(path, CODE / path.name)
    write_json(CODE / 'manifest.json', {p.name: sha256(p) for p in sorted(CODE.iterdir()) if p.is_file()})
    plan = {'status': 'registered', 'registered_utc': now(),
        'hypothesis': 'More nested training anchors may improve unseen bounded-affine displacement transfer while preserving the original native layout.',
        'training_anchors': 4000000, 'dimensions': [2, 3], 'start_updates': START, 'target_updates': TARGET,
        'initialization': 'Same2M300K native models,exact old2M prefix,4M centered,unchanged2M isotropic scales,no jitter.',
        'affinity_nnz': receipt['nnz'], 'affinity': 'Shared immutable4M p100 k300 normalized jointP;FP64 values and int64 indices.',
        'optimization': 'Fresh16thread FFT2D/BH3D,theta.5,dof1,momentum.8,autoLR=N,normalexaggeration1,noearly,maxstep5;fixed50/200updates.',
        'qualification': 'Full4M continuous4 versus2+disk2 in each dimension;exact coordinates,gains,updates,parameters;KL tolerance1e-10;canary updates discarded.',
        'timing_rule': 'Sum of measured four-step costs scaled to fixed targets,each with50percent and120seconds margin,must fit the remaining fit window.',
        'transfer': 'Same source30neighbors,cosine softmax/.05,ridge.1 local affine,linear bound2sigma,finaltotalcap5;weighted translation+cap5 diagnostic.',
        'controls': CONTROLS, 'primary_controls': ['direct', 'incumbent'],
        'translation_is_diagnostic_only': True, 'metrics': METRICS,
        'family_size': 54, 'bootstrap_resamples': 100000, 'bootstrap_seed': 2026101809,
        'screen': 'Both B15 gains>=.01 overdirect and>=.005 overretained2Maffine,positive54family95lower;each othermetric>=-.005,each cohortmacro>=-.01,totalmovement<=5.Translation contrast diagnostic only.',
        'interpretation': 'Nested support changes graph density and auto learning rate withN;this is a practical larger-support recipe test,not a pure sample-density causal estimate.Reused development queries,one initialization.',
        'no_automatic_further_extension': True, 'final_test_queries_used': False,
        'host_RSS_limit_gib': 64, 'minimum_available_host_gib': 16, 'minimum_free_disk_gib': 150,
        'additional_storage_plan_gib': 0, 'covered_by_support4m_reservation_gib': 75,
        'dependencies': {str(p): sha256(p / 'manifest.json') for p in DEPENDENCIES + [MATH_PATHS[2].parent, MATH_PATHS[3].parent]},
        'input_sha256': inputs}
    write_json(STUDY / 'contract.json', plan)
    write_json(STUDY / 'execution.json', {'contract_sha256': sha256(STUDY / 'contract.json'), 'manifest_sha256': sha256(CODE / 'manifest.json')})
    # Source-neighbor geometry changed, so exercise zero motion and scalar arithmetic before fitting.
    nearest = np.load(SEARCH / 'nearest.u32.npy', mmap_mode='r')
    cosine = np.load(SEARCH / 'cosine.f32.npy', mmap_mode='r')
    witnesses = [0, 271, 249999, 250000, 999999, 1999999, 2000000, 2000271, 2004999]
    checks = {}
    for d in [2, 3]:
        native = np.asarray(np.load(paths(d)['native']), dtype=np.float64)
        direct = np.load(paths(d)['direct'])[witnesses]
        module = math_module(d)
        zeros = np.zeros_like(native)
        output, _ = module.affine_displacement(direct, native, zeros, nearest[witnesses], cosine[witnesses], .1)
        np.testing.assert_array_equal(output.view(np.uint32), direct.view(np.uint32))
        moves = np.sin(native) * .03
        output, _ = module.affine_displacement(direct, native, moves, nearest[witnesses], cosine[witnesses], .1)
        scalar = module.scalar_lstsq(direct, native, moves, nearest[witnesses], cosine[witnesses], .1)
        np.testing.assert_allclose(output, scalar, atol=2e-6, rtol=1e-7)
        checks[str(d)] = {'zero_motion_exact': True, 'scalar_max_absolute_error': float(abs(output - scalar).max())}
        del native, zeros, moves
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='16', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1')
    imports = subprocess.run([str(C / 'tsne-env/bin/python'), '-c', 'import support_common, fit, score, render, run'],
        cwd=CODE, env=env, capture_output=True, text=True, timeout=60)
    assert imports.returncode == 0, imports.stderr
    write_json(STUDY / 'preparation.json', {'status': 'passed', 'completed_utc': now(),
        'contract_sha256': sha256(STUDY / 'contract.json'), 'source_geometry_witnesses': witnesses,
        'zero_motion_and_scalar_checks': checks, 'immutable_dependencies_and_inputs_bound': True,
        'evaluation_roles_disjoint': True, 'imports_passed': True, 'full4M_restart_and_timing_pending': True,
        'coordinate_fit_admitted': False, 'final_test_queries_used': False})
    print(read(STUDY / 'execution.json'))


if __name__ == '__main__':
    run()
