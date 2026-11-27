"""Metadata-only planning snapshot; estimates are not admissions or run results."""
from __future__ import annotations

import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from .bootstrap import OLD, ROOT, sha, write


def read(path):
    return json.loads(Path(path).read_text())


def bound(path):
    return dict(path=str(path), sha256=sha(path))


def optional_receipt(path):
    path = Path(path)
    if not path.exists():
        return dict(path=str(path), exists=False, status=None)
    value = read(path)
    return dict(**bound(path), exists=True, status=value.get('status'),
                elapsed_seconds=value.get('elapsed_seconds'))


def planned_inputs(path):
    spec = read(path)
    graph_spec_path = path.with_name('graph.json')
    graph_spec = read(graph_spec_path)
    graph_path = Path(graph_spec['output_dir']) / 'graph_receipt.json'
    return dict(gather_spec=bound(path), graph_spec=bound(graph_spec_path),
                gather=optional_receipt(spec['receipt_path']),
                graph=optional_receipt(graph_path),
                vector_output_exists=Path(spec['output_path']).exists(),
                source_search_spec_exists=path.with_name('source_search.json').exists())


def main():
    source = OLD / 'reports/resource-cost-table-v9/2m-2d-final-v1/candidate-v9.csv'
    cells = list(csv.DictReader(source.open()))
    plans = list(OLD.glob('matrix-templates-v*/**/4m/specs/gather.json'))
    plan_metadata = [(p, read(p)) for p in sorted(plans)]
    graphs_by_sha = {sha(p): p for p in sorted(OLD.glob('matrix-templates-v*/**/graph_receipt.json'))}
    current_4m = read(ROOT / 'specs/oa-4000000-N2-common-v3.json')
    conditions = []
    for cell in cells:
        if cell['training_rows'] != '2000000' or cell['method'] != 'N2':
            continue
        dataset = cell['dataset']
        corrected = dataset == 'openalex-denseon'
        if corrected:
            key = 'oa-2000000-N2-common-v3'
            fit_path = ROOT / 'correction' / key / 'fit_receipt.json'
            review_path = ROOT / 'reports' / f'{key}-review.json'
            job_path = ROOT / 'jobs' / key / 'receipt.json'
            spec_path = ROOT / 'specs' / f'{key}.json'
        else:
            for field in ('fit_receipt', 'fit_review', 'fit_job_receipt'):
                assert sha(cell[f'{field}_path']) == cell[f'{field}_sha256']
            fit_path, review_path, job_path = [Path(cell[f'{v}_path']) for v in
                                             ('fit_receipt', 'fit_review', 'fit_job_receipt')]
            spec_path = Path(read(job_path.with_name('spec.json'))['argv'][-1])
        fit, review, job, spec = map(read, (fit_path, review_path, job_path, spec_path))
        assert fit['status'] == job['status'] == 'complete'
        assert review['status'] == 'passed'
        binding = fit['binding']
        manifest_path = Path(binding['role_manifest_path'])
        assert sha(manifest_path) == binding['role_manifest_sha256']
        manifest = read(manifest_path)
        assert binding['recipe']['seed'] == 42 and binding['dimension'] == 2
        fuzzy_path = Path(binding['edges_path']).with_name('fuzzy_receipt.json')
        assert sha(fuzzy_path) == binding['edges_receipt_sha256']
        graph_path = graphs_by_sha[read(fuzzy_path)['graph_receipt_sha256']]
        graph = read(graph_path)
        gather_path = Path(graph['gather_receipt']['path'])
        assert sha(gather_path) == graph['gather_receipt']['sha256']
        gather = read(gather_path)
        assert gather['role_manifest_sha256'] == binding['role_manifest_sha256']
        assert gather['rows'] == 2000000 and graph['rows'] == 2000000
        assert graph['status'] == gather['status'] == 'complete'
        assert Path(gather['output']['path']).exists()
        matching = [(p, s) for p, s in plan_metadata
                    if s['role_manifest_sha256'] == binding['role_manifest_sha256']]
        candidates = [planned_inputs(p) for p, _ in matching]
        if corrected:
            # This completed extension used separately staged job specs rather
            # than the later standard matrix/specs directory layout.
            graph_4m_path = Path(current_4m['graph']['directory']) / 'graph_receipt.json'
            graph_4m = read(graph_4m_path)
            gather_4m_path = Path(graph_4m['gather_receipt']['path'])
            assert sha(gather_4m_path) == graph_4m['gather_receipt']['sha256']
            gather_4m = read(gather_4m_path)
            assert gather_4m['role_manifest_sha256'] == binding['role_manifest_sha256']
            assert gather_4m['rows'] == graph_4m['rows'] == 4000000
            candidates.append(dict(fit_spec=bound(ROOT / 'specs/oa-4000000-N2-common-v3.json'),
                gather=optional_receipt(gather_4m_path), graph=optional_receipt(graph_4m_path),
                vector_output_exists=Path(gather_4m['output']['path']).exists(),
                scope='Completed inputs explicitly bound by the admitted OpenAlex correction.'))
            preferred = None
            expected_bytes = gather_4m['output']['bytes']
        else:
            preferred = Path(binding['edges_path']).parents[2] / '4m/specs/gather.json'
        if matching and not corrected:
            assert preferred in [p for p, _ in matching], (dataset, preferred)
            selected = read(preferred)
            assert selected['roles']['train']['rows'] == 4000000
            assert selected.get('output_dtype') is None
            # Preserve the existing gather dtype; header-size assumption is explicit.
            itemsize = int(gather['dtype'][-1])
            payload = 4000000 * gather['dimensions'] * itemsize
            header = gather['output']['bytes'] - 2000000 * gather['dimensions'] * itemsize
            assert header == 128
            expected_bytes = payload + header
        elif not corrected:
            assert dataset == 'minilm-wikipedia-en'
            expected_bytes = None
        row = dict(dataset=dataset, common_2m_fit=bound(fit_path),
                   common_2m_fit_review=bound(review_path), common_2m_job=bound(job_path),
                   common_2m_spec=bound(spec_path), role_manifest=bound(manifest_path),
                   corrected_openalex_replaces_native_timing=corrected,
                   fit_seconds=fit['fit_seconds'], gpu_job_seconds=job['gpu_stage_seconds'],
                   projection_seconds=sum(v['projection_seconds'] for v in fit['inference_roles'].values()),
                   common_2m_graph=bound(graph_path), common_2m_gather=bound(gather_path),
                   common_2m_gather_seconds=gather['elapsed_seconds'],
                   gather_dtype=gather['dtype'], input_dimensions=gather['dimensions'],
                   common_2m_inputs_present=True, matching_4m_plans=candidates,
                   preferred_4m_gather_spec=str(preferred) if preferred and matching else None,
                   matching_4m_completed_gather=any(c['gather']['status'] == 'complete' for c in candidates),
                   matching_4m_completed_graph=any(c['graph']['status'] == 'complete' for c in candidates),
                   estimated_4m_gather_bytes_same_dtype=expected_bytes,
                   benchmark_4m_eligible=bool(matching) or corrected)
        if not row['benchmark_4m_eligible']:
            selection = manifest['selection_receipt']
            assert manifest['missing_roles'] == ['proj_8m']
            row['4m_blocker'] = dict(missing_role='proj_8m',
                missing_rows=selection['attempted_exact_increment'] - selection['accepted_but_uncommitted_rows'],
                train_4m_role_exists=manifest['role_sizes']['train_4m'] == 4000000,
                reason='Family-disjoint projection allocation shortfall; embeddings already exist.')
        conditions.append(row)

    assert len(conditions) == 8
    fresh_4m = [r for r in conditions if r['benchmark_4m_eligible'] and
                not r['matching_4m_completed_gather'] and not r['matching_4m_completed_graph']]
    assert len(fresh_4m) == 6
    eligible = [r for r in conditions if r['benchmark_4m_eligible']]
    assert len(eligible) == 7
    all_seconds = sum(r['gpu_job_seconds'] for r in conditions)
    remaining_3d = sum(r['gpu_job_seconds'] for r in conditions if r['dataset'] != 'openalex-denseon')
    contract = read(ROOT / 'campaign.json')
    free = shutil.disk_usage('/data2').free
    floor = 100 * 1024**3
    new_gathers = sum(r['estimated_4m_gather_bytes_same_dtype'] for r in fresh_4m)
    umap = []
    for method in ('U2-d', 'U2-n60'):
        selected = [r for r in cells if r['training_rows'] == '2000000' and r['method'] == method]
        assert len(selected) == 8 and all(r['fit_seconds'] and r['projection_seconds'] for r in selected)
        umap.append(dict(method=method, conditions=8,
            fit_phase_seconds=sum(float(r['fit_seconds']) for r in selected),
            projection_phase_seconds=sum(float(r['projection_seconds']) for r in selected),
            scope='Sum of observed CPU phase wall times; not scheduler time, core-seconds or elapsed campaign time.'))
    historical = read(source.with_suffix('.json'))
    result = dict(schema='benchmark-expansion-planning-v1', status='passed',
        created_utc=datetime.now(timezone.utc).isoformat(),
        source_code=bound(Path(__file__)), source_cost_csv=bound(source),
        source_cost_json=bound(source.with_suffix('.json')),
        method='Read receipt/specification metadata and file presence only. No score or source-vector arrays opened. No new jobs admitted.',
        scope='Current manifest-matched benchmark template directories only; absence is not a machine-wide asset search.',
        conditions=conditions,
        measured_common_2m=dict(conditions=8,
            fit_seconds=sum(r['fit_seconds'] for r in conditions), gpu_job_seconds=all_seconds),
        estimates=dict(
            two_m_3d_all_eight_gpu_job_hours=all_seconds/3600,
            two_m_3d_remaining_seven_after_openalex_gpu_job_hours=remaining_3d/3600,
            four_m_2d_all_seven_eligible_gpu_job_hours=2*sum(r['gpu_job_seconds'] for r in eligible)/3600,
            four_m_2d_remaining_six_after_openalex_gpu_job_hours=2*sum(r['gpu_job_seconds'] for r in fresh_4m)/3600,
            assumptions=['2M 3D uses approximately the measured 2M 2D GPU-job time.',
                         '4M uses approximately twice 2M GPU-job time; the actual dose follows fuzzy-edge count, not row count.',
                         'Estimates await corrected OpenAlex dimension and growth anchors; they are not measured 3D/4M times.',
                         'Exclude new gather, graph, source-search, exact truth, score/review work and UMAP controls.',
                         'Remaining estimates exclude OpenAlex corrections already in the current queue.']),
        storage=dict(data2_available_bytes=free, minimum_free_bytes=floor,
            bytes_above_floor=free-floor, six_new_4m_gathers_bytes=new_gathers,
            six_new_4m_gathers_gib=new_gathers/1024**3,
            simultaneous_gathers_fit_above_floor=new_gathers <= free-floor,
            current_campaign_new_output_cap_bytes=contract['resources']['new_disk_bytes_cap'],
            scope='NPY training-vector files at existing dtypes and 128-byte headers; excludes graphs, models, coordinates and score arrays.',
            implication='Broad 4M expansion needs a separate batching/cache-retention plan; no deletion or expansion is performed here.'),
        measured_2m_umap_phase_costs=umap,
        historical_support_stages=historical['shared_and_support_stages'],
        historical_support_scope='Old campaign aggregate at its recorded cutoff; not a per-condition forecast. Source search for insertion and exact query truth are distinct from training graph construction.',
        reuse=dict(two_m_3d='Existing source roles, training graph and exact query truth are dimension-independent; admission must still verify identity. Layout fitting, projections and scores are new.',
                   four_m_2d='Fixed heldout-1M truth can be reused across training sizes. Train4M and union12M populations require their own truth; UMAP insertion requires source search for the enlarged support.'))
    output = ROOT / 'reports/benchmark-expansion-planning-v1.json'
    write(output, result)
    print(json.dumps(dict(output=str(output), measured_common_2m=result['measured_common_2m'],
                         estimates=result['estimates'], storage=result['storage']), indent=2))


if __name__ == '__main__':
    main()
