"""Freeze the two-affinity, two-dimension family before any new quality scores."""
import ast
import difflib
import subprocess
from scale_common import *


def run():
    guard(rss_gib=8)
    assert not STUDY.exists() and not CODE.exists()
    receipt = read(AFFINITY / 'complete.json')
    assert receipt['status'] == read(AFFINITY / 'terminal.json')['status'] == 'complete'
    audit = read(AFFINITY / 'independent-array-audit.json')
    assert audit['status'] == 'passed' and audit['complete_sha256'] == sha256(AFFINITY / 'complete.json')
    for name in ['launch.json', 'worker-launch.json']:
        launch = read(AFFINITY / name)
        proc = Path('/proc', str(launch['pid']), 'stat')
        assert not proc.exists() or proc.read_text().rsplit(')', 1)[1].split()[19] != str(launch['start_ticks'])
    assert shutil.disk_usage(C).free > 153 * 2**30
    needed = [AFFINITY / n for n in ['contract.json', 'complete.json', 'terminal.json', 'independent-array-audit.json']]
    for case in SCALES:
        for name in ['data.f64.npy', 'indices.i32.npy', 'indptr.i32.npy']:
            path = AFFINITY / case / name
            checked(path, receipt['files'][f'{case}/{name}'])
            needed.append(path)
    audit_code = C / 'affinity-scale-array-audit-code-v1'
    checked(audit_code / 'audit_affinities.py', audit['worker_sha256'])
    needed += [audit_code / 'manifest.json', audit_code / 'audit_affinities.py']
    needed += [SEARCH / n for n in ['nearest.u32.npy', 'cosine.f32.npy', 'complete.json']]
    for name in ['nearest.u32.npy', 'cosine.f32.npy']:
        checked(SEARCH / name, read(SEARCH / 'complete.json')['files'][name])
    needed += [ROOT / 'validation/query-metadata.json', ROOT / 'qualified-selection/complete.json',
        C / 'density-2m-v1/contract.json', C / 'multiscale-prior-evidence-review-v1.json',
        C / 'affinity-scale-preflight-v2/complete.json',
        ROOT / 'training/uniform-2000000/graph/store_rows.u32.npy',
        C / 'large-tsne-2m-v1/graph/complete.json']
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
    ids = np.load(ROOT / 'training/uniform-2000000/graph/store_rows.u32.npy')
    assert inputs[str(ROOT / 'training/uniform-2000000/graph/store_rows.u32.npy')] == '422e914d6c36a79dab82a3e608ca32813148f7aea0a9693688d14aaaafcfdf2a'
    refs = np.load(C / 'density-2m-v1/reference_store_rows.u32.npy')
    queries = np.load(C / 'density-2m-v1/query_store_rows.u32.npy')
    np.testing.assert_array_equal(queries, np.arange(250000, 255000))
    assert ids.shape == (2000000,) and np.all(ids >= 260000)
    assert np.intersect1d(ids, np.r_[refs, queries]).size == 0
    source = Path(__file__).parent
    for path in source.glob('*.py'):
        ast.parse(path.read_text())
    for directory in DEPENDENCIES + [MATH_PATHS[2].parent, MATH_PATHS[3].parent]:
        for name, digest in read(directory / 'manifest.json').items():
            checked(directory / name, digest)
    # Check four-case contrast ordering with a separate matrix formulation.
    rng = np.random.default_rng(2026101812)
    fixture = rng.normal(size=(len(CASES), 4, 11, len(METRICS)))
    direct = np.concatenate([fixture[j, 3] - fixture[j, k] for j in range(4) for k in range(3)], axis=1)
    matrix = np.column_stack([-np.eye(3), np.ones(3)])
    independent = np.concatenate([np.einsum('ck,kqm->qcm', matrix, row).reshape(11, 27) for row in fixture], axis=1)
    np.testing.assert_array_equal(direct, independent)
    assert direct.shape == (11, 108)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1')
    imports = subprocess.run([str(C / 'tsne-env/bin/python'), '-c',
        "import scale_common, fit, score, render, run; from pathlib import Path; assert all(Path(m.__file__).parent.resolve()==Path.cwd() for m in [scale_common,fit,score,render,run])"],
        cwd=source, env=env, capture_output=True, text=True, timeout=60)
    assert imports.returncode == 0, imports.stderr
    # Record source lineage before copying the complete immutable worker set.
    parent = C / 'support4m-refinement-code-v1'
    pairs = [('support_common.py', 'scale_common.py'), *[(n, n) for n in ['fit.py', 'score.py', 'render.py', 'run.py', 'prepare.py']]]
    write_json(source / 'parent-source-provenance.json', {str(parent / old): sha256(parent / old) for old, new in pairs})
    patch = ''.join(''.join(difflib.unified_diff((parent / old).read_text().splitlines(True), (source / new).read_text().splitlines(True), fromfile=str(parent / old), tofile=new)) for old, new in pairs)
    (source / 'source-adaptation.patch').write_text(patch)
    STUDY.mkdir()
    CODE.mkdir()
    for path in source.iterdir():
        if path.is_file() and path.suffix in ['.py', '.json', '.patch']:
            shutil.copy2(path, CODE / path.name)
    write_json(CODE / 'manifest.json', {p.name: sha256(p) for p in sorted(CODE.iterdir()) if p.is_file()})
    plan = {'status': 'registered', 'registered_utc': now(),
        'hypothesis': 'Narrower or averaged attraction probabilities may improve unseen local recovery from short native-initialized refinement without losing broader recovery.',
        'training_anchors': 2000000, 'cases': [case_key(case, d) for case, d in CASES],
        'dimensions': [2, 3], 'start_updates': START, 'target_updates': TARGET,
        'initialization': 'Exact immutable original2M centered native300K coordinates and existing isotropic scales; fresh optimizer; no jitter.',
        'affinity_nnz': {case: receipt['matrices'][case]['nnz'] for case in SCALES},
        'affinity': 'p30 and normalized(P30+P100), each single-scale P normalized separately, common original2M k300 candidate neighbors; FP64 values/int32 indices; no change to raw Gaussian solver.',
        'p30_realized_perplexity_outside1percent_rows': receipt['p30_rows_outside1percent'],
        'preflight_support_truncation_caveat': 'p30 k300 differs measurably from default k90; both terms use k300 here. Matrices match official Multiscale on fixed small fixture.',
        'optimization': 'Fresh16thread FFT2D/BH3D,theta.5,dof1,momentum.8,autoLR=N,normalexaggeration1,noearly,maxstep5;fixed50/200updates. Constructor perplexity100 is ignored because precomputed affinities are supplied.',
        'qualification': 'Each case full2M continuous4 versus2+disk2; exact coordinates,gains,updates,parameters; KL tolerance1e-10; all qualification updates discarded.',
        'timing_rule': 'Four measured four-step costs scaled to fixed endpoints,each with50percent and120seconds margin,must fit remaining3hour fit window. Queue may wait only for the actual4M fit worker exit,not its scoring.',
        'transfer': 'Same source30neighbors,cosine softmax/.05,ridge.1 local affine,linear bound2sigma,finaltotalcap5;weighted translation+cap5 diagnostic.',
        'controls': CONTROLS, 'primary_controls': ['direct', 'incumbent'],
        'translation_is_diagnostic_only': True, 'metrics': METRICS,
        'family_size': 108, 'bootstrap_resamples': 100000, 'bootstrap_seed': 2026101812,
        'screen': 'Both B15 gains>=.01 overdirect and>=.005 overretainedp100affine,positive108family95lower;each othermetric>=-.005,each cohortmacro>=-.01,totalmovement<=5.Translation contrast diagnostic only.',
        'interpretation': 'Exploratory follow-up on reused development queries and one native initialization; family-adjusted intervals do not undo campaign-wide selection. Earlier291556-anchor multiscale PCA run had mixed results. This tests a different fixed regime,not a paper reproduction or the first multiscale experiment.',
        'no_automatic_further_extension': True, 'final_test_queries_used': False,
        'host_RSS_limit_gib': 64, 'minimum_available_host_gib': 16, 'minimum_free_disk_gib': 150,
        'additional_storage_plan_gib': 0, 'covered_by_affinity_scale_reservation_gib': 40,
        'dependencies': {str(p): sha256(p / 'manifest.json') for p in DEPENDENCIES + [MATH_PATHS[2].parent, MATH_PATHS[3].parent]},
        'input_sha256': inputs}
    write_json(STUDY / 'contract.json', plan)
    write_json(STUDY / 'execution.json', {'contract_sha256': sha256(STUDY / 'contract.json'), 'manifest_sha256': sha256(CODE / 'manifest.json')})
    write_json(STUDY / 'preparation.json', {'status': 'passed', 'completed_utc': now(),
        'contract_sha256': sha256(STUDY / 'contract.json'), 'independent_affinity_audit_sha256': sha256(AFFINITY / 'independent-array-audit.json'),
        'immutable_dependencies_and_inputs_bound': True, 'evaluation_roles_disjoint': True,
        'all108_contrast_ordering_fixture_passed': True, 'imports_passed': True,
        'unchanged_geometry_uses_prior_qualified_math': True,
        'full2M_new_affinity_restart_and_timing_pending': True,
        'coordinate_fit_admitted': False, 'final_test_queries_used': False})
    print(read(STUDY / 'execution.json'))


if __name__ == '__main__':
    run()
