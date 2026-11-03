"""CPU-only seen/unseen query probe of fixed300K native maps on common training references."""
from datetime import datetime, timezone
from pathlib import Path
import gc
import json
import os
import resource
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from common import ROOT, disk_guard, sha256, write_json
from qualify_selection import load_qualified
from train import normalized
from validation_truth import boundary_members
from score_validation import map_recall
from training_generalization_checks import map_witnesses, qualifications
import native

CAMPAIGN = ROOT / 'research/fidelity-20261017'
STUDY = CAMPAIGN / 'training-generalization-v1'
BUDGETS = [15, 30, 50, 100, 250, 500, 1000, 2000, 16000]
REPORT_COLUMNS = [0, 4, 7, 8]


def source_normalized(values):
    result = np.array(values, dtype=np.float32)
    result /= np.linalg.norm(result, axis=1, keepdims=True)
    if not np.isfinite(result).all():
        raise ValueError('Invalid normalized source')
    return result


def run():
    started = time.monotonic()
    STUDY.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    graph_dir = ROOT / 'training/uniform-2000000/graph'
    gr = json.loads((graph_dir / 'complete.json').read_text())
    preflight = CAMPAIGN / 'training-generalization-preflight-v1/complete.json'
    pf = json.loads(preflight.read_text())
    deadline = datetime.fromisoformat(json.loads((CAMPAIGN / 'contract.json').read_text())['deadline_utc'].replace('Z', '+00:00')).timestamp()
    contract = {'status': 'registered', 'registered_utc': datetime.now(timezone.utc).isoformat(),
        'training_queries': 512, 'unseen_queries': 512, 'references': 1999488,
        'training_query_seed': 2026101717, 'development_query_seed': 2026101718,
        'reference_population': 'same original2M training rows excluding all512 training query rows',
        'unseen_query_population': 'uniform sample of existing5K development queries; final5K excluded',
        'native_endpoints': ['2m-constant-2d-300000', '2m-constant-3d-300000'],
        'training_reference_distribution_limit': 'different from the main250K and all-unseen2M density panels',
        'source_truth': 'exhaustive FP64 dot of FP32-normalized original fp16; complete1e-12 boundary ties',
        'map_metric': 'CPU FP32 neural inference, FP64 distances, complete fractional map boundary ties',
        'budgets': BUDGETS, 'uncertainty_reported_budgets': [BUDGETS[i] for i in REPORT_COLUMNS],
        'bootstrap': '10000 independent query resamples per seen/unseen group, shared across dimensions; family8; seed2026101719',
        'interpretation': 'descriptive conditional train/unseen diagnostic; not a causal objective/capacity isolation or promotion test',
        'cpu_threads': 4, 'cpu_elapsed_cap_seconds': 1800, 'storage_cap_gib': .5,
        'minimum_available_host_gib': 16, 'maximum_process_rss_gib': 32,
        'preflight_receipt_sha256': sha256(preflight), 'graph_receipt_sha256': sha256(graph_dir / 'complete.json'),
        'worker_sha256': sha256(Path(__file__)),
        'helper_sha256': {name: sha256(Path(__file__).with_name(name)) for name in [
            'training_generalization_checks.py', 'common.py', 'native.py', 'train.py',
            'validation_truth.py', 'score_validation.py', 'qualify_selection.py']},
        'final_test_queries_used': False, 'gpu_usage': 'CUDA_VISIBLE_DEVICES empty; no CUDA context'}
    write_json(STUDY / 'contract.json', contract)
    def guard(stage, **detail):
        available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))) * 1024
        if available < 16 * 2**30 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 32 * 2**30:
            raise MemoryError('Host resource limit')
        if time.monotonic() - started > 1800 or time.time() >= deadline:
            raise RuntimeError('CPU elapsed cap or campaign deadline')
        disk_guard(ROOT, additional=.5 * 2**30)
        write_json(STUDY / 'progress.json', {'status': stage, 'pid': os.getpid(),
            'seconds': time.monotonic() - started, 'updated_utc': datetime.now(timezone.utc).isoformat(), **detail})
    guard('qualifying')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or torch.cuda.is_initialized():
        raise ValueError('CPU isolation is required')
    if gr['status'] != 'passed' or pf['status'] != 'passed':
        raise ValueError('Unqualified graph or CPU preflight')
    original = json.loads((ROOT / 'training/uniform-2000000/native-2d/complete.json').read_text())
    for name in ['native.py', 'train.py']:
        if sha256(Path(__file__).with_name(name)) != original['code_sha256'][name]:
            raise ValueError('Changed original neural implementation')
    architecture = Path('/home/enjalot/code/latent-basemap/basemap/pumap/parametric_umap/models/mlp.py')
    if sha256(architecture) != original['code_sha256']['mlp.py']:
        raise ValueError('Changed neural architecture')
    qualified, pool = load_qualified(ROOT, verify_vectors=True)
    if sha256(graph_dir / 'store_rows.u32.npy') != gr['files']['store_rows.u32.npy']['sha256']:
        raise ValueError('Changed graph identities')
    train_ids = np.load(graph_dir / 'store_rows.u32.npy')
    np.testing.assert_array_equal(train_ids, pool[:2000000])
    selected = np.sort(np.random.default_rng(2026101717).choice(len(train_ids), 512, replace=False))
    dev_indices = np.sort(np.random.default_rng(2026101718).choice(5000, 512, replace=False))
    queries = np.concatenate([train_ids[selected], (250000 + dev_indices).astype(np.uint32)])
    mask = np.ones(len(train_ids), dtype=bool)
    mask[selected] = False
    refs = train_ids[mask]
    if len(refs) != 1999488 or np.intersect1d(refs, queries).size:
        raise ValueError('Query/reference roles overlap')
    if np.any((queries >= 255000) & (queries < 260000)) or np.any(refs < 260000):
        raise ValueError('Forbidden source role')
    source_ids = np.load(ROOT / 'candidate-pool/source_rows.u32.npy', mmap_mode='r')
    for name, data in [('query_store_rows.u32.npy', queries), ('reference_store_rows.u32.npy', refs),
                       ('query_source_rows.u32.npy', source_ids[queries]), ('reference_source_rows.u32.npy', source_ids[refs]),
                       ('training_query_indices.u32.npy', selected.astype(np.uint32)), ('development_query_indices.u32.npy', dev_indices.astype(np.uint32))]:
        np.save(STUDY / name, data)
    identity_receipt = {'status': 'passed', 'qualified_receipt_sha256': sha256(ROOT / 'qualified-selection/complete.json'),
        'query_roles_disjoint': True, 'reference_count': len(refs), 'final_test_queries_used': False,
        'files': {p.name: sha256(p) for p in STUDY.glob('*.npy')}}
    write_json(STUDY / 'identity-audit.json', identity_receipt)
    write_json(STUDY / 'qualification.json', qualifications())
    store = np.load(ROOT / 'candidate-pool/embeddings.f16.npy', mmap_mode='r')
    guard('normalizing_source_references')
    truth_started = time.monotonic()
    reference = np.empty((len(refs), 768), dtype=np.float64)
    for begin in range(0, len(refs), 32768):
        end = min(begin + 32768, len(refs))
        reference[begin:end] = source_normalized(store[refs[begin:end]])
        if begin % (32768 * 8) == 0:
            guard('normalizing_source_references', rows=end)
    query_vectors = source_normalized(store[queries]).astype(np.float64)
    offsets, indices, weights, boundaries = [0], [], [], []
    for begin in range(0, len(queries), 32):
        end = min(begin + 32, len(queries))
        scores = query_vectors[begin:end] @ reference.T
        for row in scores:
            ids, mass, boundary = boundary_members(row)
            offsets.append(offsets[-1] + len(ids))
            indices.append(ids.astype(np.uint32))
            weights.append(mass)
            boundaries.append(boundary)
        del scores
        guard('source_truth', queries=end)
    offsets = np.array(offsets, dtype=np.uint64)
    indices, weights, boundaries = np.concatenate(indices), np.concatenate(weights), np.array(boundaries)
    source_witnesses = []
    for i in [0, 1, 512, 513]:
        scores = np.einsum('ij,j->i', reference, query_vectors[i], dtype=np.float64)
        ids, mass, boundary = boundary_members(scores)
        a, b = int(offsets[i]), int(offsets[i + 1])
        np.testing.assert_array_equal(ids, indices[a:b])
        np.testing.assert_allclose(mass, weights[a:b], atol=1e-12, rtol=0)
        source_witnesses.append({'query_index': i, 'members': len(ids),
            'boundary_error': abs(float(boundary - boundaries[i]))})
    del reference, query_vectors, scores
    gc.collect()
    for name, array in [('offsets.u64.npy', offsets), ('truth_indices.u32.npy', indices),
                        ('truth_mass.f64.npy', weights), ('source_boundary.f64.npy', boundaries)]:
        np.save(STUDY / name, array)
    if sha256(graph_dir / 'neighbors.u32.npy') != gr['files']['neighbors.u32.npy']['sha256']:
        raise ValueError('Changed training neighbor graph')
    retained_positives = float(np.mean(~np.isin(np.load(graph_dir / 'neighbors.u32.npy', mmap_mode='r')[selected], selected)))
    truth_receipt = {'status': 'passed', 'seconds': time.monotonic() - truth_started,
        'source_witnesses': source_witnesses, 'maximum_tie_members': int(np.diff(offsets).max()),
        'training_query_positive_edges_retained_in_references': retained_positives,
        'boundary_cosine': {label: {'mean': float(part.mean()), 'p10': float(np.quantile(part, .1)),
            'median': float(np.median(part)), 'p90': float(np.quantile(part, .9))}
            for label, part in [('training', boundaries[:512]), ('unseen', boundaries[512:])]},
        'files': {name: sha256(STUDY / name) for name in ['offsets.u64.npy', 'truth_indices.u32.npy', 'truth_mass.f64.npy', 'source_boundary.f64.npy']}}
    write_json(STUDY / 'truth-complete.json', truth_receipt)
    all_values, endpoints = [], {}
    for dimension in [2, 3]:
        guard('loading_native_model', dimension=dimension)
        parent = CAMPAIGN / f'dose/constant-{dimension}d/u0300000'
        receipt = json.loads((parent / 'complete.json').read_text())
        if receipt['completed_total'] != 300000 or receipt['dimension'] != dimension:
            raise ValueError('Unexpected native endpoint')
        for name in ['model.pt', 'evaluation.f32.npy']:
            if sha256(parent / name) != receipt['files'][name]:
                raise ValueError('Changed native parent')
        if receipt['files']['model.pt'] != pf['results'][str(dimension)]['model_sha256']:
            raise ValueError('CPU preflight checked a different model')
        model = native.make_model(dimension, device='cpu').eval()
        model.load_state_dict(torch.load(parent / 'model.pt', map_location='cpu', weights_only=False)['model'])
        projection_started = time.monotonic()
        projected = np.lib.format.open_memmap(STUDY / f'native-{dimension}d-training.f32.npy',
            mode='w+', dtype=np.float32, shape=(2000000, dimension))
        with torch.inference_mode():
            for begin in range(0, len(train_ids), 4096):
                end = min(begin + 4096, len(train_ids))
                inputs = normalized(store[train_ids[begin:end]]).astype(np.float32)
                projected[begin:end] = model(torch.from_numpy(inputs)).numpy()
                if begin % (4096 * 16) == 0:
                    guard('projecting_training_reference', dimension=dimension, rows=end)
            unseen = model(torch.from_numpy(normalized(store[queries[512:]]).astype(np.float32))).numpy()
            probe_ids = np.array([0, 1, 271, 1001, 249999, 250000, 250001, 254999])
            witness = model(torch.from_numpy(normalized(store[probe_ids]).astype(np.float32))).numpy()
        expected = np.load(parent / 'evaluation.f32.npy', mmap_mode='r')[probe_ids]
        np.testing.assert_allclose(witness, expected, atol=1e-5, rtol=1e-5)
        projected.flush()
        if not np.isfinite(projected).all() or not np.isfinite(unseen).all():
            raise ValueError('Nonfinite CPU projection')
        query_positions = np.concatenate([projected[selected], unseen])
        np.save(STUDY / f'native-{dimension}d-query.f32.npy', query_positions)
        projection_seconds = time.monotonic() - projection_started
        del model
        gc.collect()
        guard('scoring_common_references', dimension=dimension)
        scoring_started = time.monotonic()
        reference_positions = np.asarray(projected[mask])
        values, ties = map_recall(reference_positions, query_positions, offsets, indices, weights, 15, BUDGETS)
        witnesses = map_witnesses(reference_positions, query_positions, offsets, indices, weights, values, BUDGETS)
        np.save(STUDY / f'native-{dimension}d-recall.f64.npy', values)
        endpoints[str(dimension)] = {'dimension': dimension, 'source_k': 15, 'budgets': BUDGETS,
            'study_contract_sha256': sha256(STUDY / 'contract.json'),
            'identity_receipt_sha256': sha256(STUDY / 'identity-audit.json'),
            'truth_receipt_sha256': sha256(STUDY / 'truth-complete.json'),
            'parent_receipt_sha256': sha256(parent / 'complete.json'),
            'model_sha256': receipt['files']['model.pt'], 'projection_seconds': projection_seconds,
            'scoring_seconds': time.monotonic() - scoring_started,
            'cpu_gpu_coordinate_witness_max_abs_error': float(np.max(np.abs(witness - expected))),
            'training_recall': values[:512].mean(axis=0).tolist(), 'unseen_recall': values[512:].mean(axis=0).tolist(),
            'boundary_ties': ties, 'exhaustive_map_witnesses': witnesses, 'final_test_queries_used': False,
            'files': {p.name: sha256(p) for p in STUDY.glob(f'native-{dimension}d-*.npy')}}
        write_json(STUDY / f'native-{dimension}d-complete.json', {'status': 'complete', **endpoints[str(dimension)]})
        all_values.append(values)
        del reference_positions, projected
        gc.collect()
    guard('bootstrap_and_report')
    tensor = np.stack(all_values, axis=1)
    seen, unseen = tensor[:512, :, REPORT_COLUMNS], tensor[512:, :, REPORT_COLUMNS]
    generator = np.random.default_rng(2026101719)
    bootstrap = np.empty((10000, 2, 4))
    for begin in range(0, 10000, 100):
        sampled_seen = generator.integers(0, 512, size=(100, 512))
        sampled_unseen = generator.integers(0, 512, size=(100, 512))
        bootstrap[begin:begin + 100] = unseen[sampled_unseen].mean(axis=1) - seen[sampled_seen].mean(axis=1)
    intervals = np.quantile(bootstrap, [.025 / 8, 1 - .025 / 8], axis=0)
    differences = unseen.mean(axis=0) - seen.mean(axis=0)
    contrasts = [{'dimension': dimension, 'budget': BUDGETS[column],
        'unseen_minus_training_recall': float(differences[di, j]),
        'family95_interval': intervals[:, di, j].tolist()}
        for di, dimension in enumerate([2, 3]) for j, column in enumerate(REPORT_COLUMNS)]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for di, dimension in enumerate([2, 3]):
        ax = axes[di]
        ax.plot(BUDGETS, tensor[:512, di].mean(axis=0), 'o-', label='Training queries (512)')
        ax.plot(BUDGETS, tensor[512:, di].mean(axis=0), 's-', label='Unseen development queries (512)')
        ax.set(xscale='log', xlabel='Map points inspected', ylabel='Source top-15 recovered',
            title=f'{dimension}D native map · 300K updates', ylim=(0, 1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.2)
        ax.legend(fontsize=8, loc='upper left')
    fig.text(.5, .015, 'Same 1,999,488 training references; all probe queries excluded. Conditional diagnostic, not final-test evidence.',
        ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, 1))
    for extension in ['png', 'svg']:
        fig.savefig(STUDY / f'training-unseen-curves.{extension}', dpi=160)
    plt.close(fig)
    guard('finishing')
    if torch.cuda.is_initialized():
        raise RuntimeError('Unexpected GPU context')
    stored_bytes = sum(p.stat().st_size for p in STUDY.iterdir() if p.is_file())
    if stored_bytes > .5 * 2**30:
        raise RuntimeError('Storage cap exceeded')
    summary = {'status': 'complete', 'completed_utc': datetime.now(timezone.utc).isoformat(),
        'contract_sha256': sha256(STUDY / 'contract.json'), 'identity_audit_sha256': sha256(STUDY / 'identity-audit.json'),
        'truth_receipt_sha256': sha256(STUDY / 'truth-complete.json'), 'budgets': BUDGETS,
        'endpoints': endpoints, 'contrasts': contrasts, 'bootstrap_family_size': 8,
        'uncertainty': contract['bootstrap'], 'interpretation': contract['interpretation'],
        'source_boundary_cosine': truth_receipt['boundary_cosine'],
        'seconds': time.monotonic() - started, 'peak_process_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'stored_bytes_before_summary': stored_bytes, 'cuda_context_created': False,
        'final_test_queries_used': False}
    write_json(STUDY / 'summary.json', summary)
    write_json(STUDY / 'progress.json', {'status': 'complete', 'pid': os.getpid(),
        'updated_utc': summary['completed_utc'], 'seconds': summary['seconds']})
    print(json.dumps({'status': 'complete', 'seconds': summary['seconds'],
        'contrasts': contrasts, 'source_boundary_cosine': truth_receipt['boundary_cosine']}, indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        run()
