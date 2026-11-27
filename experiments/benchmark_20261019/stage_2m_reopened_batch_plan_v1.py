"""Stage a read-only, dependency-aware plan for the registered 2M 2D cells.

This script does not launch jobs, inspect vector arrays, or mutate score/report
outputs. It binds the frozen campaign handoff plus the current status/review
snapshots and the separately staged CLIP search retry.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
HANDOFF = Path('/home/enjalot/.agent/moonshine/basemap-research-arcs/public/benchmark-20261019/handoff/final-20261020T1250Z/remaining-matrix.json')
EXPECTED_HANDOFF_SHA256 = '78c2f4681f81d4caf7a97c99dcf32de0658228098db583ee0f1fa890b2ca546f'
STATUS = ROOT / 'status.json'
REVIEWS = ROOT / 'reviews.json'
CLIP_SEARCH_V2 = ROOT / 'jobs/specs/clip-2m-public-search-v2'
OUT = ROOT / 'plans/2m-reopened-batch-plan-v2.json'

DATASETS = (
    'openalex-denseon', 'monet-clip', 'monet-dino-full', 'monet-dino-pca768',
    'jina-multilingual', 'jina-fineweb-en', 'minilm-mix', 'minilm-wikipedia-en',
)
METHODS = ('N2', 'U2-d', 'U2-n60')
PANEL_SHAPE = {
    'public': {
        'query_roles': ['dev_queries', 'fitted_train_prefix4096'],
        'references': ['ref_train_2m', 'ref_heldout_1000000', 'train_union_proj_3x_2m'],
        'count': 6,
    },
    'sealed_test': {
        'query_role': 'test_queries',
        'references': ['ref_train_2m', 'ref_heldout_1000000', 'train_union_proj_3x_2m'],
        'count': 3,
    },
}


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def bound(path: Path) -> dict:
    raw = path.read_bytes()
    return {'path': str(path), 'sha256': sha_bytes(raw), 'bytes': len(raw)}


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def cell_key(row: dict) -> tuple[str, str, int]:
    return row['dataset'], row['method'], int(row.get('training_size', row.get('size', -1)))


def review_state(path_value: str | None, dataset: str, method: str) -> dict:
    if not path_value:
        return {'path': None, 'present': False, 'status': 'missing'}
    path = Path(path_value)
    if not path.is_file():
        return {'path': str(path), 'present': False, 'status': 'missing'}
    value = load(path)
    status = value.get('status', 'unknown')
    direct_binding = {
        'dataset': value.get('dataset', value.get('dataset_id')),
        'method': value.get('method'),
        'training_rows': value.get('training_rows', value.get('training_size')),
    }
    matching_cells = [x for x in value.get('cells', [])
                      if x.get('dataset') == dataset and x.get('method') == method
                      and int(x.get('size', x.get('training_rows', -1))) == 2_000_000]
    if matching_cells:
        binding_match = True
        binding_source = 'cell_record'
    else:
        binding_match = (direct_binding['dataset'] == dataset
                         and direct_binding['method'] == method
                         and int(direct_binding['training_rows'] or -1) == 2_000_000)
        binding_source = 'top_level_identity'
    return {'path': str(path), 'sha256': sha_bytes(path.read_bytes()),
            'present': True, 'status': status,
            'identity_binding': direct_binding,
            'identity_binding_matches_requested_cell': binding_match,
            'identity_binding_source': binding_source}


def actions_for(row: dict, review_row: dict) -> list[dict]:
    dataset, method = row['dataset'], row['method']
    fit = bool(review_row.get('fit_review'))
    public = int(review_row.get('accepted_public_panels') or 0)
    test = int(review_row.get('accepted_test_panels') or 0)
    actions: list[dict] = []
    if not fit:
        actions.append({'stage': 'fit', 'owner': 'baseline_runner',
                        'status': 'awaiting_fit_and_root_fit_review',
                        'requires': ['registered_fit_job', 'fit_output_receipt', 'independent_root_fit_review']})
    if fit and public < 6:
        deps = ['accepted_fit_review', 'exact_2m_public_truth_dev_and_fitted']
        if method.startswith('U2-'):
            deps += ['accepted_public_projection_receipt', 'ordered_role_id_binding']
        else:
            deps += ['accepted_public_role_inference_or_source_search_receipt']
        actions.append({'stage': 'public_scores', 'owner': 'metrics',
                        'status': 'awaiting_input_binding_and_root_admission',
                        'requires': deps,
                        'panel_shape': PANEL_SHAPE['public']})
    if fit and test < 3:
        deps = ['accepted_fit_review', 'accepted_test_source_search_and_truth']
        if method.startswith('U2-'):
            deps += ['published_sealed_inference_gate', 'test_projection_receipt']
        else:
            deps += ['published_sealed_inference_gate', 'test_coordinate_receipt']
        actions.append({'stage': 'sealed_test_scores', 'owner': 'metrics',
                        'status': 'awaiting_publication_and_score_admission',
                        'requires': deps,
                        'panel_shape': PANEL_SHAPE['sealed_test']})
    if fit and public >= 6:
        diagnostic = (review_row.get('diagnostics_review') is not None)
        if not diagnostic:
            actions.append({'stage': 'geometry_collapse', 'owner': 'data_roles_or_metrics',
                            'status': 'awaiting_exact_2m_coordinate_review_binding',
                            'requires': ['six_accepted_public_panels', 'method_specific_coordinate_review',
                                         'registered_4096_dev_geometry_collapse_recipe']})
    if fit and (public >= 6 or test >= 3):
        actions.append({'stage': 'report_closure', 'owner': 'metrics',
                        'status': 'wait_for_all_three_methods_for_dataset',
                        'requires': ['accepted_6_panel_public_scores_for_N2_U2-d_U2-n60',
                                     'accepted_3_panel_sealed_scores_for_registered_methods',
                                     'registered_role_and_family_group_bindings'],
                        'outputs': ['development_fitted_comparison', 'sealed_pooled_report',
                                    'registered_cohort_report', 'execution_closure']})
    return actions


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f'refusing to overwrite {OUT}')
    handoff_raw = HANDOFF.read_bytes()
    handoff_sha = sha_bytes(handoff_raw)
    if handoff_sha != EXPECTED_HANDOFF_SHA256:
        raise ValueError(f'frozen handoff changed: {handoff_sha}')
    handoff = json.loads(handoff_raw)
    status, reviews = load(STATUS), load(REVIEWS)
    status_map = {cell_key(x): x for x in status['cells']}
    review_map = {cell_key(x): x for x in reviews['cells']}
    registration_path = ROOT / 'registrations/evaluation-freeze-v1.json'
    registration = load(registration_path)
    registered = {(x['dataset'], x['method'], int(x['training_size'])): x
                  for x in registration['cells']
                  if int(x['training_size']) == 2_000_000 and x['method'] in METHODS}
    if len(registered) != 24:
        raise ValueError(f'expected 24 registered 2D 2M cells; found {len(registered)}')

    rows = []
    for dataset in DATASETS:
        for method in METHODS:
            key = (dataset, method, 2_000_000)
            frozen = next(c for c in handoff['cells']
                          if (c['dataset'], c['method'], int(c['training_size'])) == key)
            live_status = status_map.get(key, {})
            review_row = review_map.get(key, {})
            fit_path = review_row.get('fit_review')
            fit = review_state(fit_path, dataset, method)
            reusable = frozen.get('next_reusable_artifacts', [])
            fit_receipt = next((a for a in reusable if a.get('kind') == 'accepted_fit_receipt'), None)
            # The acceptance snapshot is authoritative for acceptance; later
            # files are included only as readiness evidence, not promoted.
            rows.append({
                'dataset': dataset, 'method': method, 'training_rows': 2_000_000,
                'registration_sha256': bound(registration_path)['sha256'],
                'handoff_acceptance': {
                    'status': frozen['root_acceptance_status'],
                    'accepted_public_panels': frozen['accepted_evidence']['accepted_public_panel_count'],
                    'accepted_test_panels': frozen['accepted_evidence']['accepted_sealed_test_panel_count'],
                    'accepted_fit_review_present': frozen['accepted_evidence']['fit_review_present'],
                    'missing_required_steps': frozen['missing_required_steps'],
                },
                'latest_status_snapshot': {
                    'updated_utc': status['updated_utc'],
                    'status': live_status.get('status'),
                    'accepted_public_panels': live_status.get('accepted_public_panels'),
                    'accepted_test_panels': live_status.get('accepted_test_panels'),
                },
                'latest_reviews_snapshot': {
                    'updated_utc': reviews['updated_utc'],
                    'fit_review': fit,
                    'diagnostics_review': review_state(review_row.get('diagnostics_review'), dataset, method),
                    'development_report_review': review_state(review_row.get('development_report_review'), dataset, method),
                    'test_report_execution_review': review_state(review_row.get('test_report_execution_review'), dataset, method),
                },
                'accepted_fit_receipt_from_handoff': fit_receipt,
                'next_actions': actions_for(frozen, review_row),
                'status_source_is_older_than_new_baseline_updates': True,
            })

    retry_paths = [
        CLIP_SEARCH_V2 / 'monet-clip-source-search-producer-v2.json',
        CLIP_SEARCH_V2 / 'monet-clip-public-source-search-v2.job.json',
        CLIP_SEARCH_V2 / 'manager-monet-clip-2m-public-search-admission-v2.job.json',
    ]
    clip_retry = {'status': 'staged_unlaunched_waiting_campaign_reopen',
                  'scientific_change': False,
                  'note': ('resource-only direct retry after v1 watchdog timeout; v1 partial arrays remain retained, '
                           'but v2 is a fresh output root and must pass current admission before execution'),
                  'files': [bound(p) for p in retry_paths]}
    shared_pipeline = [
        {'stage': 0, 'name': 'fit_and_fit_review', 'depends_on': [],
         'outputs_required': ['exact fit receipt', 'model/config/source hashes', 'independent root fit review']},
        {'stage': 1, 'name': 'public_coordinates_and_truth', 'depends_on': ['fit_and_fit_review'],
         'outputs_required': ['exact dev and fitted-prefix truth receipts',
                              'N2 role inference/source search or UMAP public projection receipt']},
        {'stage': 2, 'name': 'public_score_admission', 'depends_on': ['public_coordinates_and_truth'],
         'outputs_required': ['six exact panel specs', 'input-bound publication/admission',
                              'six score receipts and six scalar witnesses']},
        {'stage': 3, 'name': 'public_review_and_diagnostics', 'depends_on': ['public_score_admission'],
         'outputs_required': ['coordinate review', 'all-query arithmetic bundle review',
                              'execution closure', 'registered 4096-query geometry/collapse']},
        {'stage': 4, 'name': 'sealed_test_scores', 'depends_on': ['fit_and_fit_review'],
         'requires': ['accepted exact test source search', 'accepted exact test truth',
                      'published inference gate and test coordinates', 'published score gate'],
         'outputs_required': ['three exact test score receipts', 'three scalar witnesses',
                              'sealed bundle and execution closure']},
        {'stage': 5, 'name': 'dataset_reports', 'depends_on': ['public_review_and_diagnostics', 'sealed_test_scores'],
         'requires': ['all registered methods for the dataset; no cross-method report from partial cells'],
         'outputs_required': ['registered dev/fitted comparison', 'pooled test report',
                              'registered cohort reports', 'report execution closure']},
    ]
    out = {
        'schema': 'benchmark-2m-reopened-batch-plan-v2',
        'supersedes': str(ROOT / 'plans/2m-reopened-batch-plan-v1.json'),
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'mode': 'metadata_only_no_launch',
        'scope': {'training_rows': 2_000_000, 'dimensions': 2,
                  'datasets': list(DATASETS), 'methods': list(METHODS), 'registered_cells': 24},
        'source_snapshots': {
            'frozen_remaining_matrix': {'path': str(HANDOFF), 'sha256': handoff_sha,
                'captured_utc': handoff['captured_utc'],
                'acceptance_snapshot_updated_utc': handoff['reviews_snapshot_updated_utc']},
            'current_status': {'path': str(STATUS), **bound(STATUS), 'updated_utc': status['updated_utc']},
            'current_reviews': {'path': str(REVIEWS), **bound(REVIEWS), 'updated_utc': reviews['updated_utc']},
            'registration': {'path': str(registration_path), **bound(registration_path)},
        },
        'root_reopen_required_before_any_compute': True,
        'acceptance_rule': 'The frozen handoff/reviews snapshot defines accepted work. Newer receipts or baseline reports are readiness hints only until root rechecks exact paths, hashes, and current board state.',
        'pipeline': shared_pipeline,
        'fit_readiness_reported_by_baseline': {
            'fit_reviewed_ready': [
                {'dataset': 'monet-clip', 'methods': ['U2-d', 'U2-n60']},
                {'dataset': 'minilm-mix', 'methods': ['U2-d', 'U2-n60']},
                {'dataset': 'monet-dino-full', 'methods': ['U2-d']},
                {'dataset': 'jina-multilingual', 'methods': ['U2-d']},
            ],
            'awaiting_fit_review': [
                {'dataset': 'monet-clip', 'method': 'N2'},
                {'dataset': 'monet-dino-full', 'method': 'N2'},
                {'dataset': 'jina-multilingual', 'method': 'N2'},
                {'dataset': 'minilm-mix', 'method': 'N2'},
                {'dataset': 'monet-dino-full', 'method': 'U2-n60'},
                {'dataset': 'jina-multilingual', 'method': 'U2-n60'},
            ],
            'source': 'baseline_runner current handoff message; verify exact receipt/review bindings against live root board after reopen',
        },
        'known_blocker': {'dataset': 'monet-clip', 'methods': ['U2-d', 'U2-n60'],
            'stage': 'public_source_search_before_public_umap_insertions',
            'failed_attempt_id': 'monet-clip-rowwise2m-public-source-search-v1',
            'failed_attempt': {'status': 'timeout', 'wall_seconds': 1202,
                               'available_partial_outputs': ['dev_queries', 'ref_heldout'],
                               'projection_output': 'absent'},
            'retry': clip_retry},
        'cells': rows,
        'explicit_constraints': [
            'Do not rerun any accepted truth, fit, insertion, score, witness, or review.',
            'Do not score before exact input-bound root admission/publication.',
            'Do not read sealed test coordinates or source values before their published gates.',
            'Build each score spec only after the exact fit, role, truth, and coordinate receipts are final.',
            'A dataset method-comparison report waits for all three registered 2D methods; retain partial panels without imputing missing cells.',
            'Keep one explicit metrics-owned live-job registry and check controller caps before every launch after reopen.',
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, sort_keys=True) + '\n')
    print(OUT)
    print(sha_bytes(OUT.read_bytes()))
    print('registered cells', len(rows), 'complete in frozen handoff',
          sum(not x['handoff_acceptance']['missing_required_steps'] for x in rows))


if __name__ == '__main__':
    main()
