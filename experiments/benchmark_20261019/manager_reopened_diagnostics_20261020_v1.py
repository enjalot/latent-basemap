"""Root metadata closure for the reopened Full DINO and MiniLM diagnostics."""
import json
from datetime import datetime, timezone
from pathlib import Path

from .manager_checkpoint_0808_v1 import ROOT, bind, bound, execute, read, save, sha


def main():
    candidate_path = ROOT / 'reports/score-reviews/reopened-full-mini-2m-diagnostics-acceptance-candidate-v1.json'
    assert sha(candidate_path) == '751dd9c124dcd67c18365c7be4e74939f859185c7a20c9189d657cc7a87642b4'
    candidate = read(candidate_path)
    prior_path = ROOT / 'reports/diagnostics-refresh-v1/manager-execution-closure-v1.json'
    prior = read(prior_path)
    reviewer_dependencies = prior['executions'][0]['unchanged_dependencies']
    producer_dependencies = prior['executions'][1]['unchanged_dependencies']
    board_path = ROOT / 'reviews.json'
    board = read(board_path)
    assert sha(board_path) == '86c1afdeeb96cb40fe796a18dce6bb470937b7bd72b6598ba03c50e983ce5259'
    expected = {'monet-dino-full', 'minilm-mix'}
    assert {x['dataset_id'] for x in candidate['jobs']} == expected
    assert len(candidate['jobs']) == 2
    cells, executions = [], []
    for item in candidate['jobs']:
        dataset = item['dataset_id']
        assert item['method'] == 'U2-d' and item['training_rows'] == 2_000_000
        current = next(c for c in board['cells'] if
                       (c['dataset'], c['size'], c['method']) == (dataset, 2_000_000, 'U2-d'))
        output = bound(item['diagnostic_output'])
        inputs = bound(item['producer_input'])
        assert output['spec'] == item['producer_input']
        assert inputs['fit_review'] == bind(current['fit_review'])
        assert inputs['coordinate_review'] == bind(current['coordinate_review'])
        assert inputs['dataset_id'] == dataset and inputs['map_dimensions'] == 2
        assert inputs['training_rows'] == 2_000_000 and inputs['method'] == 'U2-d'
        review = bound(item['independent_review'])
        assert review['status'] == 'passed' and not review['failures']
        assert review['test_queries_opened'] is False and len(review['reviews']) == 1
        numeric = review['reviews'][0]
        assert (numeric['dataset_id'], numeric['method'], numeric['training_rows']) == (dataset, 'U2-d', 2_000_000)
        assert numeric['input'] == item['diagnostic_output']
        assert numeric['execution_review']['job'] == item['producer_execution_receipt']
        assert numeric['geometry_queries_replayed'] == 4096
        assert numeric['geometry_K_values'] == [5, 15, 50, 100, 250, 500, 1000]
        assert numeric['source_query_vectors_bit_exact'] is True
        assert [p['rows'] for p in numeric['collapse_panels']] == [2_000_000, 1_000_000, 6_000_000]
        producer = bound(item['producer_execution_receipt'])
        reviewer = bound(item['review_execution_receipt'])
        executions.append(execute(producer['id'], producer_dependencies, item['producer_job_spec']))
        executions.append(execute(reviewer['id'], reviewer_dependencies))
        cells.append({k: item[k] for k in ('dataset_id', 'method', 'training_rows', 'diagnostic_output',
                                         'independent_review', 'producer_execution_receipt')})
    failed_path = ROOT / 'jobs' / candidate['failed_combined_review_attempt']['job_id'] / 'receipt.json'
    failed = read(failed_path)
    assert failed['status'] == 'failed' and 'memory' in failed['reason']
    closure = ROOT / 'reports/score-reviews/reopened-full-mini-2m-diagnostics-manager-execution-closure-v1.json'
    save(closure, {
        'schema': 'manager-diagnostics-execution-closure-v1',
        'candidate': bind(candidate_path), 'qualified_prior_closure': bind(prior_path),
        'manager_source': bind(__file__), 'cells': cells, 'executions': executions,
        'test_queries_opened': False, 'retained_failed_attempt': bind(failed_path),
        'scope': 'Two registered 2M U2-d diagnostic bundles; comparison reports remain pending.'})
    for item in cells:
        current = next(c for c in board['cells'] if
                       (c['dataset'], c['size'], c['method']) == (item['dataset_id'], 2_000_000, 'U2-d'))
        current.update(diagnostics_report=item['diagnostic_output']['path'],
                       diagnostics_review=item['independent_review']['path'],
                       diagnostics_execution_review=str(closure),
                       note='Six public and three sealed core panels plus registered geometry/collapse diagnostics accepted; method comparison reports remain pending.')
    for cell in board['cells']:
        if cell['size'] == 2_000_000 and cell['status'] != 'complete':
            cell['campaign_disposition'] = ('active_2m_2d_continuation' if cell['method'] in
                                            ('N2', 'U2-d', 'U2-n60') else 'queued_after_2m_2d_completion')
    board['updated_utc'] = datetime.now(timezone.utc).isoformat()
    board['findings'].append('Owner-authorized 2M continuation is active: complete all 24 2D cells before the 16 3D cells. Cleanup reclaimed 17.18 GiB while preserving canonical data, final models, graphs and accepted evidence. Full DINO and MiniLM mix default UMAP now have accepted 2M geometry/collapse diagnostics; comparison reports remain pending.')
    temporary = board_path.with_suffix('.new.json')
    temporary.write_text(json.dumps(board, indent=2, sort_keys=True) + '\n')
    temporary.replace(board_path)
    print(json.dumps(bind(board_path)))


if __name__ == '__main__':
    main()
