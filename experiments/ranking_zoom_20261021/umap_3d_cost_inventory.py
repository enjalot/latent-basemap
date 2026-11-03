"""Recover saved default-UMAP 3D phase costs without reading score arrays."""
from datetime import datetime, timezone
import csv
import json
from pathlib import Path

from .bootstrap import OLD, ROOT, sha, write


def bind(path):
    return dict(path=str(path), sha256=sha(path))


def read(path):
    return json.loads(Path(path).read_text())


def main():
    source = OLD/'reports/resource-cost-table-v9/2m-2d-final-v1/candidate-v9.csv'
    rows = list(csv.DictReader(source.open()))
    selected = {x['method']: x for x in rows if x['dataset'] == 'openalex-denseon'
                and x['training_rows'] == '2000000' and x['method'] in ('U2-d', 'U3-d')}
    inputs, models, fits, projections = [bind(source)], [], [], []
    for method in ('U2-d', 'U3-d'):
        row = selected[method]
        for name in ('fit_receipt', 'fit_review', 'fit_job_receipt'):
            path = Path(row[f'{name}_path'])
            assert sha(path) == row[f'{name}_sha256']
            inputs.append(bind(path))
        fit = read(row['fit_receipt_path']); fits.append(fit)
        review = read(row['fit_review_path']); job = read(row['fit_job_receipt_path'])
        assert fit['status'] == job['status'] == 'complete' and review['status'] == 'passed'
        assert fit['training_size'] == 2000000
        projection_path = (Path(row['projection_receipt_path']) if method == 'U2-d' else
            OLD/'matrix-templates-v9/openalex-denseon-rowwise-v2/2m/U3-d/projection-only-public-v1/receipt.json')
        projection = read(projection_path); projections.append(projection)
        assert projection['status'] == 'complete' and projection['projection_only']
        assert projection['fit_receipt_sha256'] == sha(row['fit_receipt_path'])
        assert projection['insertion_batch_permutation_qualification']['passed']
        assert set(projection['projection_roles']) == {'dev_queries', 'projection', 'ref_heldout'}
        inputs.append(bind(projection_path))
        roles = {}
        for name, value in projection['projection_roles'].items():
            assert value['projection']['fixed_reference_unchanged']
            assert value['projection']['query_threads'] == 4
            roles[name] = dict(rows=value['shape'][0], dimensions=value['shape'][1],
                               projection_seconds=value['projection_seconds'])
        projection_seconds = sum(v['projection_seconds'] for v in roles.values())
        models.append(dict(method=method, fit_seconds=fit['fit_seconds'],
            projection_seconds=projection_seconds, phase_wall_seconds=fit['fit_seconds']+projection_seconds,
            projection_runner_elapsed_seconds=projection['elapsed_seconds'],
            fit_job_wall_seconds=job['wall_seconds'], fit_job_cpu_seconds=job['cpu_seconds'],
            projection_cpu_seconds=projection['resource']['cpu_seconds_user']+projection['resource']['cpu_seconds_system'],
            projection_rows=sum(v['rows'] for v in roles.values()), roles=roles))
    for field in ('graph_receipt_sha256', 'role_manifest_id', 'role_manifest_sha256', 'umap_source_identity'):
        assert fits[0][field] == fits[1][field]
    parameters = [{k:v for k,v in f['parameters'].items() if k not in ('dimension', 'method')} for f in fits]
    assert parameters[0] == parameters[1]
    for name in ('dev_queries', 'projection', 'ref_heldout'):
        a, b = (p['projection_roles'][name] for p in projections)
        assert a['shape'][0] == b['shape'][0]
        for field in ('neighbor_ids_sha256', 'cosine_similarities_sha256', 'seed', 'epochs',
                      'negative_sample_rate', 'frozen_insert_source_sha256', 'parallel_query_source_sha256'):
            assert a['projection'][field] == b['projection'][field]
    stage_path = OLD/'jobs/stage-openalex-rowwise2m-U3-d-public-score-packet-v1/receipt.json'
    stage = read(stage_path)
    assert stage['status'] == 'failed' and stage['returncode'] == 1
    log = Path(stage['log']); text = log.read_text()
    assert 'FileNotFoundError' in text and 'openalex-rowwise2m-N3-dev_queries-ref_train_2m-score-v2.job.json' in text
    inputs += [bind(stage_path), bind(log)]
    inventory = OLD/'reports/accepted-results/2m-2d-final-v1/export-v8/evidence-inventory.json'
    public = [p for p in read(inventory)['panels'] if p.get('panel_kind') == 'public'
              and p.get('dataset') == 'openalex-denseon' and p.get('method') == 'U3-d']
    assert not public
    inputs.append(bind(inventory))
    output = ROOT/'reports/openalex-3d-umap-cost-addendum-v1.json'
    assert not output.exists()
    write(output, dict(schema='saved-umap-dimension-cost-inventory-v1', status='passed',
        created_utc=datetime.now(timezone.utc).isoformat(), source_code=bind(Path(__file__)),
        inputs=inputs, models=models, shared_parameters=parameters[0],
        shared_graph_and_roles=True, same_public_source_neighbor_searches=True,
        observed_3d_to_2d_phase_wall_ratio=models[1]['phase_wall_seconds']/models[0]['phase_wall_seconds'],
        quality_status='U3-d fit reviewed and public projections completed; six-panel score staging failed on an obsolete N3 template path; no U3-d public panels in the accepted snapshot.',
        next_required_quality_work='Repair public score staging in a new revision, then score and review the six public panels before making a U3-d quality claim.',
        scope='Historical measured fit and public insertion phase wall times, not CPU core-hours or full benchmark turnaround. Source search, graph preparation, reviews, scoring, queue gaps and engineering are excluded. Concurrency differed across runs; one-condition planning anchor, not a controlled timing effect or all-dataset forecast.',
        new_gpu_training=False, new_score_arrays_read=False, sealed_test_numeric_data_read=False))
    print(json.dumps(dict(status='passed', output=str(output), models=models)))


if __name__ == '__main__':
    main()
