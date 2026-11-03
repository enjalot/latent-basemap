"""Close corrected baseline geometry/collapse with the original audited tools."""
from __future__ import annotations
import json
from pathlib import Path
import sys
from .bootstrap import ROOT, OLD, REPO, sha, write
from .correction_scores import run_job


def bind(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def execute(key, suffix, module, args, outputs, memory=8, threads=2):
    name = f'{key}-{suffix}-v1'
    path = ROOT/'specs'/f'{name}.job.json'
    assert not path.exists()
    write(path, dict(id=name, argv=[str(REPO/'.venv/bin/python'), '-m', module, *map(str, args)],
                     threads=threads, memory_gib=memory, seconds=1800, gpu=False,
                     disk_gib=.1, expected_outputs=list(map(str, outputs))))
    outcome = run_job(str(path))
    assert outcome['returncode'] == 0, outcome
    return ROOT/'jobs'/name/'receipt.json'


def run(key):
    fit_path = ROOT/'correction'/key/'fit_receipt.json'
    fit_review_path = ROOT/'reports'/f'{key}-review.json'
    score_review_path = ROOT/'reports/score-reviews'/key/'review.json'
    fit, fit_review, score_review = [json.loads(p.read_text()) for p in
                                   (fit_path, fit_review_path, score_review_path)]
    assert fit_review['status'] == score_review['status'] == 'passed'
    assert fit_review['fit_receipt'] == bind(fit_path)
    folder = ROOT/'diagnostics'/key
    assert not folder.exists()
    folder.mkdir(parents=True)
    plan = json.loads((ROOT/'reports'/f'{key}-score-plan.json').read_text())
    reviewed = {p['summary']['path']: p for p in score_review['panels']}
    panels = []
    for i, job_path in enumerate(plan['jobs']):
        job = json.loads(Path(job_path).read_text())
        summary_path = job['expected_outputs'][0]
        record = reviewed[summary_path]['summary']
        assert bind(summary_path) == record
        summary = json.loads(Path(summary_path).read_text())
        assert summary['comparison_identity']['query_role'] in ('dev_queries', 'fitted_train_prefix4096')
        argv = job['argv']
        inputs = {name.replace('-', '_'): bind(argv[argv.index('--'+name)+1])
                  for name in ('query-map', 'reference-map', 'query-ids', 'reference-ids')}
        for value in inputs.values():
            assert summary['identity']['input_sha256'][value['path']] == value['sha256']
        witness = folder/f'{i}-coordinate-inputs.json'
        write(witness, dict(schema='public-score-coordinate-input-bindings-v1',
                            inputs=inputs, score_review=bind(score_review_path), summary=record))
        panels.append(dict(summary=record, witness=bind(witness)))
    coordinate_review = folder/'coordinate-review.json'
    coordinate_spec = folder/'coordinate-review.inputs.json'
    write(coordinate_spec, dict(panels=panels, output=str(coordinate_review)))
    coordinate_job = execute(key, 'coordinate-review',
        'experiments.benchmark_20261019.review_score_coordinates',
        ['--spec', coordinate_spec], [coordinate_review])
    assert json.loads(coordinate_review.read_text())['status'] == 'passed'
    binding = fit['binding']
    n, dim = binding['train_rows'], binding['dimension']
    size = {524288: '512k', 2000000: '2m', 4000000: '4m'}[n]
    manifest_path = Path(binding['role_manifest_path'])
    manifest = json.loads(manifest_path.read_text())
    train_role = f'train_{size}'
    projected = [r for r, count in manifest['role_sizes'].items() if r.startswith('proj_') and count == 2*n]
    assert len(projected) == 1
    projection_role = projected[0]
    coords = {role: dict(**{k: fit['inference_roles'][fit_role]['coordinates'][k] for k in ('path', 'sha256')},
                         receipt='fit', receipt_role=fit_role)
              for role, fit_role in ((train_role, 'train'), ('dev_queries', 'dev_queries'),
                                    ('ref_heldout', 'ref_heldout'), (projection_role, 'projection'))}
    output = folder/'dev-geometry-collapse-v1.json'
    spec_path = folder/'diagnostics.inputs.json'
    write(spec_path, dict(schema='benchmark-registered-diagnostics-input-v3',
        claim_scope='Registered public development geometry and source-distinct coordinate collapse for corrected common-recipe OpenAlex.',
        dataset_id='openalex-denseon', method=f'N{dim}', training_rows=n, map_dimensions=dim,
        role_manifest_id=manifest['manifest_id'], role_manifest=bind(manifest_path),
        role_audit=fit_review['role_audit'], fit_receipt=bind(fit_path), fit_review=bind(fit_review_path),
        coordinate_review=bind(coordinate_review),
        implementation=bind(REPO/'experiments/benchmark_20261019/registered_diagnostics_v4.py'),
        diagnostics_registration=bind(OLD/'registrations/diagnostics-v1.json'), source_metric='cosine',
        geometry=dict(query_role='dev_queries', reference_role='dev_queries'), coordinates=coords,
        collapse_panels=[dict(name=f'ref-train-{size}', roles=[train_role]),
                         dict(name='ref_heldout_1000000', roles=['ref_heldout']),
                         dict(name='train_union_proj_3x', roles=[train_role, projection_role])],
        output=str(output), source_artifact_path=str(folder/'dev_queries.source-v1.npy')))
    diagnostic_job = execute(key, 'registered-diagnostics',
        'experiments.benchmark_20261019.registered_diagnostics_v4', ['--spec', spec_path],
        [output], threads=4)
    review_path = folder/'independent-review.json'
    review_job = execute(key, 'diagnostics-review',
        'experiments.benchmark_20261019.review_registered_diagnostics',
        ['--input', output, '--execution-job', diagnostic_job, '--output', review_path],
        [review_path], threads=4)
    review = json.loads(review_path.read_text())
    assert review['status'] == 'passed' and not review['failures']
    write(folder/'complete.json', dict(status='complete', coordinate_review=bind(coordinate_review),
        diagnostics=bind(output), independent_review=bind(review_path),
        jobs=[bind(p) for p in (coordinate_job, diagnostic_job, review_job)], sealed_test_opened=False))
    print(json.dumps(dict(status='complete', key=key, review=str(review_path))))


if __name__ == '__main__':
    run(sys.argv[1])
