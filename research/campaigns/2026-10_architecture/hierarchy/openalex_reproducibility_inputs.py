"""Verify retained inference/fit inputs for the fixed 2D hierarchy recipe."""
import ast
import hashlib
import os
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, C, ROOT, guard, now, read, sha, write

OUT = H / 'openalex-reproducibility-inputs-v1'
FILES = {}


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def bind(path, expected=None, role='provenance'):
    path = Path(path)
    key = str(path)
    if key not in FILES:
        digest = hashlib.sha256()
        with path.open('rb') as f:
            while block := f.read(8 * 2**20):
                digest.update(block)
                check()
        FILES[key] = {'sha256': digest.hexdigest(), 'bytes': path.stat().st_size, 'roles': []}
    if expected is not None:
        assert FILES[key]['sha256'] == expected, key
    if role not in FILES[key]['roles']:
        FILES[key]['roles'].append(role)
    return FILES[key]['sha256']


def bound_study(name):
    folder = H / name
    terminal = read(folder / 'terminal.json')
    assert terminal['status'] == 'complete'
    bind(folder / 'summary.json', terminal['summary_sha256'], 'completed_study')
    return read(folder / 'summary.json')


def bind_release(path, role):
    manifest = read(path / 'manifest.json')
    bind(path / 'manifest.json', role=role)
    for name, digest in manifest.items():
        bind(path / name, digest, role)


def run():
    started = time.monotonic()
    prior_path = C / 'production-handoff-v2.json'
    prior = read(prior_path)
    bind(prior_path, role='incumbent_handoff')
    selection = read(H / 'openalex-confirmation-selection-v1.json')
    bind(H / 'openalex-confirmation-selection-v1.json', role='frozen_2D_selection')
    assert selection['candidate'] == 'selected085' and selection['dimension'] == 2
    confirmation = bound_study('openalex-confirmation-scores-v1')
    assert confirmation['confirmation_screen_passed'] and confirmation['selection_unchanged']
    bound_study('openalex-confirmation-audit-v1')
    for path, expected in selection['input_sha256'].items():
        bind(path, expected, 'frozen_2D_selection_input')
    for path, expected in prior['input_provenance_sha256'].items():
        bind(path, expected, 'retained_incumbent_input')
    for head in prior['six_requested_baseline_heads']['models']:
        bind(head['model'], head['model_sha256'], 'original_requested_baseline_head')
        bind(head['receipt'], head['receipt_sha256'], 'original_requested_baseline_receipt')
    for head in prior['recipe']['native_heads'].values():
        bind(head['path'], head['sha256'], 'selected_300K_native_head')
    cohort = read(ROOT / 'projection-cohort/complete.json')
    assert cohort['rows'] == 125130657
    for name, item in cohort['files'].items():
        bind(ROOT / 'projection-cohort' / name, item['sha256'], 'pinned_deduplicated_identity')
    for release, role in [(H / 'code-v26', 'executed_coherent_4M_fit_code'),
            (H / 'code-v64', 'executed_native_confirmation_code'),
            (H / 'code-v69', 'executed_search_and_insertion_code'),
            (H / 'code-v90', 'serial_oracle_thread_guard_code'),
            (C / 'local-window-preflight-code-v2', 'fit_parameter_source'),
            (C / 'window-umap-source-v1', 'frozen_local_UMAP_vendor')]:
        bind_release(release, role)
    for name in ['priority-code-v1', 'native-local-cap-code-v1', 'native-init-tsne-code-v2',
                 'native-init-tsne-audit-code-v1', 'native-refinement-transport-math-code-v1',
                 'affine-totalcap-3d200-code-v1', 'affine-partial-tsne-code-v1',
                 'affine-bounded-code-v1', 'affine-bounded-3d200-code-v1']:
        bind_release(C / name, 'incumbent_math_dependency')
    centers_path = C / 'hierarchical-preflight-v1/centers-2d.f64.npy'
    bind(centers_path, role='native_nearest_center_router')
    centers = np.load(centers_path)
    assert centers.shape == (128, 2)
    anchor_path = C / 'support4m-graph-v1/anchor_store_rows.u32.npy'
    bind(anchor_path, '4809c7b369a9705b18eb21e72149568600a6be9316de3915782be47027c0789c', '4M_support_identity')
    anchors = np.load(anchor_path, mmap_mode='r')
    assert anchors.shape == (4000000,) and anchors.min() >= 260000
    windows = []
    for w in range(128):
        key = f'2d-w{w:03d}'
        fit = H / 'openalex-4m-full-fit-v1' / key
        graph = H / 'openalex-4m-window-graphs-full2d-v1' / key
        fr, gr = read(fit / 'complete.json'), read(graph / 'complete.json')
        bind(fit / 'complete.json', role='retained_local_fit_receipt')
        bind(graph / 'complete.json', fr['graph_receipt_sha256'], 'qualified_local_graph_receipt')
        assert fr['rows'] == gr['rows'] == 94118 and fr['epochs'] == 200 and fr['negative_sample_rate'] == 60
        assert gr['graph_gate_passed']
        for name, digest in gr['files'].items():
            bind(graph / name, digest, 'qualified_fit_graph_and_identity')
        for name in ['local.f32.npy', 'aligned.f64.npy']:
            bind(fit / name, fr['files'][name], 'retained_local_fit_coordinates')
        raw = np.load(fit / 'local.f32.npy')
        rows = np.load(graph / 'anchor_indices.u32.npy')
        assert raw.shape == (94118, 2) and rows.shape == (94118,) and rows.max() < 4000000
        assert len(np.unique(rows)) == len(rows) and np.isfinite(raw).all()
        a = fr['alignment']
        aligned = a['scale'] * raw.astype(np.float64) @ np.asarray(a['rotation']) + a['offset']
        np.testing.assert_array_equal(aligned, np.load(fit / 'aligned.f64.npy'))
        windows.append({'window':w, 'rows':len(rows), 'raw_coordinates':str(fit/'local.f32.npy'),
            'support_indices':str(graph/'anchor_indices.u32.npy'), 'alignment':a,
            'fit_receipt':str(fit/'complete.json'), 'graph_receipt':str(graph/'complete.json')})
        write(OUT/'progress.json', {'status':'checking_retained_inference_windows', 'utc':now(), 'completed':w+1,'total':128})
    # The validation-wrapper repair must not change the serial placement math.
    serial_sources = []
    for release in ['code-v69', 'code-v90']:
        tree = ast.parse((H/release/'umap_frozen_transform.py').read_text())
        serial_sources.append({node.name:ast.dump(node,include_attributes=False) for node in tree.body
            if isinstance(node,ast.FunctionDef) and node.name in ['insert','membership']})
    # code69 predates the optional query_parallel backend branch. Compare the
    # scalar membership and bind both complete versions; the numerical parity
    # qualification, rather than AST identity, covers the later optional branch.
    assert serial_sources[0]['membership'] == serial_sources[1]['membership']
    bind(H/'openalex-parallel-insert-preflight-v2/summary.json',role='serial_parallel_preflight_only')
    write(OUT/'windows.json', windows)
    recipe = {
        'name':'selected085', 'dimension':2, 'selection_locked':True,
        'native_inference':prior['recipe']['native_query_inference'],
        'native_head':prior['recipe']['native_heads']['2'],
        'support_rows':4000000, 'windows':128, 'rows_per_window':94118,
        'routing':'Compute FP64 Euclidean distance from native FP32 coordinate to retained128native centers; argmin chooses first center on exact tie.',
        'fitting':'Retained coherent4M local fits;200Adam epochs,nsr60,random_state=window index. Strong refined4M parent initialization, radius-weighted similarity. Exact public parameter function and executed code26 retained; frozen vendor upstream revision unverified.',
        'local_neighbors':'Qualified30neighbors inside routed94118-anchor window. FP32 normalized source vectors; local cosine rerank inFP64 withFP64 renormalization. k15/k30 mean>=.995,p10>=.99 against complete tie-aware source truth before map scoring.',
        'local_insertion':'Fixed reference UMAP compatibility SGD,100epochs,nsr60,seed42,standard membership,n_neighbors15,min_dist.1,spread1,gamma1,compatibility initial alpha.25. Use serial one-Numba-thread backend unless complete2Mparallel replay qualifies. Retained similarity to native frame,FP32,cap5 around native.',
        'incumbent_placement':prior['recipe'],
        'mixture':'((1-.85)*incumbent.astype(float64)+.85*local.astype(float64)).astype(float32), then retained totalcap(native,proposed). Do not replace(1-.85)with literal.15 when requiring bitwise parity.',
        'all_query_reference_roles_use_same_rule':True,
        'maximum_native_relative_movement':5,
        'no_query_query_forces_or_reference_updates':True,
    }
    write(OUT/'recipe.json', recipe)
    write(OUT/'input-files.json', FILES)
    write(OUT/'summary.json', {
        'status':'complete','utc':now(),'seconds':time.monotonic()-started,
        'verified_files':len(FILES),'verified_file_bytes_sum_not_unique_disk_allocation':sum(r['bytes'] for r in FILES.values()),
        'windows':128,'all_saved_similarities_replay_exactly':True,
        'dataset':prior['dataset'],'projection_population':prior['projection_population'],
        'original_six_baseline_heads':prior['six_requested_baseline_heads'],
        'prior_handoff_sha256':sha(prior_path),'recipe_sha256':sha(OUT/'recipe.json'),
        'window_manifest_sha256':sha(OUT/'windows.json'),'input_files_sha256':sha(OUT/'input-files.json'),
        'quality_status':'Primary2Dfreshconfirmationpassed; second-seed/full3D/scale/production-speed decision remains separate and pending.',
        'original_final_test_used':False,'source_embeddings_abstracts_downloaded':False,
        'full125M_coordinates_created':False,'production_promotion':False,
        'scope':'Retained2Drecipe input inventory, not a production recommendation, full-corpus execution qualification, code packaging or new quality evaluation. Preserve all original2M/4M/12Mby2D/3Dbaselineheads; hierarchy support size is not neural training size.',
    })


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
