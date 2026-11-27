"""Complete crossed hierarchy effects and explicit unequal training costs."""
import os
from pathlib import Path
from threadpoolctl import threadpool_limits
from common import H, now, read, write, sha
from report_policy_comparisons import run as comparisons
from report_metric import export
from hierarchy_duration_math import CELLS, NEW, BASE, bytes_guard


def run():
    out = Path(os.environ['TRANSFER_OUT'])
    comparisons('hierarchy_duration', 'hierarchy-duration-report-intent-v1.json')
    summary = read(out/'summary.json')
    rows, components = [], {}
    for name in read(H/'hierarchy-duration-intent-v1.json')['panels']:
        for d in [2, 3]:
            key = f'{name}-{d}d'
            root = H/'hierarchy-duration-evaluation-v1'/key
            r = read(root/'complete.json')
            parent = H/'scaled-parents-v1'/key
            pr = read(parent/'complete.json')
            old = H/'scaled-evaluation-v1'/key
            oldr = read(old/'complete.json')
            for cell in CELLS+['flat263_long']:
                if cell == 'flat263_long':
                    fitroot = H/'large-maps-v1'/key
                    fit = read(fitroot/'complete.json')['fits']['flat263long']
                    nodes = {'flat263_long': fit}
                    projection = oldr['global_maps']['flat263_long']['placement_seconds']
                    incremental_fit = incremental_projection = 0.
                    levels, support_rows = 1, 262144
                    shared_source = None
                else:
                    pe = 100 if cell.startswith('parent100_') else 200
                    parent_fit = pr['parent100_fit'] if pe == 100 else pr['parent200_reused_fit']
                    fitroot = H/('hierarchy-duration-maps-v1' if cell in NEW else 'scaled-local-maps-v1')/key/cell
                    fr = read(fitroot/'complete.json')
                    nodes = {f'parent{pe}': parent_fit, **{f"local{v['window']:02d}": v['fit'] for v in fr['fits']}}
                    assert len(nodes) == 17 and len(fr['fits']) == 16
                    base = BASE.get(cell, cell)
                    fine_root = old/base
                    fine_r = read(fine_root/'complete.json')
                    local_projection = r['cells'][cell]['incremental_projection_seconds'] if cell in NEW else fine_r['placement_seconds']
                    projection = oldr['global_maps'][f'parent{pe}']['placement_seconds']+local_projection
                    incremental_projection = local_projection if cell in NEW else 0.
                    incremental_fit = sum(v['fit']['seconds'] for v in fr['fits']) if cell in NEW else 0.
                    levels, support_rows = 2, 262144+16*24576
                    source = H/'scaled-local-source-v1'/key/base
                    sr = read(source/'complete.json')
                    shared_source = f'{key}:parent{pe}'
                    components[shared_source] = {'receipt': str(source/'complete.json'), 'sha256': sha(source/'complete.json'),
                        'sum_window_source_seconds': sum(w['seconds'] for w in sr['windows']),
                        'scope': 'Graph/placement search and qualification together, observed onsharedhost. Shared by local33/100; not isolated preprocessing or an additive walltime.'}
                    summary['bindings'][str(fine_root/'complete.json')] = sha(fine_root/'complete.json')
                rowepochs = sum(v['row_epochs'] for v in nodes.values())
                if cell != 'flat263_long':
                    le = 33 if cell.endswith('local33') else 100
                    assert rowepochs == pe*262144+16*24576*le
                rows.append({'representation': name, 'dimension': d, 'cell': cell, 'fit_nodes_counted_once': len(nodes),
                    'training_row_epochs': rowepochs, 'CSR_schedule_checks': sum(v['directed_edges_after_pruning']*v['epochs'] for v in nodes.values()),
                    'sum_recorded_fit_call_seconds': sum(v['seconds'] for v in nodes.values()),
                    'incremental_new_fit_seconds': incremental_fit, 'intrinsic_projection_seconds': projection,
                    'incremental_new_projection_seconds': incremental_projection, 'query_placement_passes': levels,
                    'coordinate_levels': levels, 'support_coordinate_bytes': support_rows*d*4,
                    'reference_coordinate_route_bytes': 262144*(levels*d*4+(1 if levels == 2 else 0)),
                    'shared_local_source_component': shared_source, 'isolated_preprocessing_seconds': None,
                    'scope': 'Unequal rowepochs across factorial cells; parent counted once. Observed fit-call sums are not walltime. Coordinates/routes excludeIDs,embeddings,search indexes andmetadata.'})
                for p in [fitroot/'complete.json', parent/'complete.json', old/'complete.json', root/'complete.json']:
                    summary['bindings'][str(p)] = sha(p)
    assert len(rows) == 40
    export(out/'hierarchy-duration-costs.csv', rows)
    write(out/'shared-source-components.json', {'utc': now(), 'components': components})
    for f in ['hierarchy-duration-costs.csv', 'shared-source-components.json']:
        summary['files'][f] = sha(out/f)
    for c in components.values():
        summary['bindings'][c['receipt']] = c['sha256']
    summary.update(cost_rows=40, shared_source_components=len(components), artifact_bytes=bytes_guard())
    assert sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) < .25*2**30
    write(out/'summary.json', summary)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
