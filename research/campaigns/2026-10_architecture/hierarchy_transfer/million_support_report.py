"""All support-scale comparisons and costs, preserving shared preparation."""
import os
from pathlib import Path
from threadpoolctl import threadpool_limits
from common import H, now, read, sha, write
from report_policy_comparisons import run as comparisons
from report_metric import export
from million_support_pipeline_math import incremental_bytes


def run():
    out = Path(os.environ['TRANSFER_OUT'])
    comparisons('million', 'million-support-report-intent-v1.json')
    result = read(out/'summary.json')
    rows, components = [], {}
    for name in read(H/'million-support-intent-v1.json')['panels']:
        source = H/'million-support-source-v2'/name
        sr = read(source/'complete.json')
        components['million_source:'+name] = {
            'role': 'shared across2D/3D; includes support regeneration, both source searches, PCA and geometry audit',
            'observed_component_seconds': sr['seconds'], 'isolated_search_or_PCA_seconds': None,
            'path': str(source/'complete.json'), 'sha256': sha(source/'complete.json')}
        for d in [2, 3]:
            key = f'{name}-{d}d'
            eroot = H/'million-support-evaluation-v2'/key
            er = read(eroot/'complete.json')
            for cell in ['million200', 'large200', 'large800']:
                if cell == 'million200':
                    root = H/'million-support-maps-v2'/key
                    fr = read(root/'complete.json')
                    fit = fr['fit']
                    graph_seconds = fr['graph_construction_seconds']
                    old_projection_seconds = 0.
                elif cell == 'large200':
                    root = H/'large-maps-v1'/key
                    fr = read(root/'complete.json')
                    fit = fr['fits']['coarse200']
                    graph_seconds = None
                    prefix = H/'large-evaluation-v1'/key
                    wide = H/'wide-evaluation-v2'/key
                    old_projection_seconds = read(prefix/'complete.json')['maps']['coarse200']['projection_seconds']
                    old_projection_seconds += read(wide/'complete.json')['global_checks']['large_coarse200']['extra_projection_seconds']
                    for p in [prefix/'complete.json', wide/'complete.json']:
                        result['bindings'][str(p)] = sha(p)
                else:
                    root = H/'support-dose-factorial-maps-v1'/key
                    fr = read(root/'complete.json')
                    fit = fr['fits']['large800']['fit']
                    graph_seconds = None
                    old = H/'support-dose-factorial-evaluation-v1'/key
                    old_projection_seconds = read(old/'complete.json')['cells']['large800']['projection_seconds']
                    result['bindings'][str(old/'complete.json')] = sha(old/'complete.json')
                assert fit['rows'] == (1048576 if cell == 'million200' else 262144)
                assert fit['epochs'] == (800 if cell == 'large800' else 200)
                projection = er['cells'][cell]['incremental_projection_seconds']
                rows.append({'representation': name, 'dimension': d, 'arm': cell,
                    'support_rows': fit['rows'], 'epochs': fit['epochs'], 'row_epochs': fit['rows']*fit['epochs'],
                    'CSR_schedule_checks': fit['directed_edges_after_pruning']*fit['epochs'],
                    'intrinsic_fit_calls': 1, 'observed_intrinsic_fit_seconds': fit['seconds'],
                    'incremental_million_study_fit_seconds': fit['seconds'] if cell == 'million200' else 0.,
                    'observed_graph_construction_seconds_isolated': graph_seconds,
                    'observed_intrinsic_full_projection_seconds': projection+old_projection_seconds,
                    'incremental_million_study_projection_seconds': projection,
                    'mapped_coordinate_bytes': (1048576+2048)*d*4,
                    'support_coordinate_bytes': fit['rows']*d*4,
                    'shared_source_component': 'million_source:'+name if cell == 'million200' else None,
                    'isolated_smaller_control_source_preprocessing_seconds': None,
                    'scope': 'Shared-host observed fit/projection times; source preparation shared acrossdimensions. Rowepochs do not equal edge/search/wallwork. Null means not isolated, not zero.'})
                result['bindings'][str(root/'complete.json')] = sha(root/'complete.json')
                result['bindings'][str(eroot/'complete.json')] = sha(eroot/'complete.json')
    assert len(rows) == 24
    for name in read(H/'million-support-intent-v1.json')['panels']:
        for d in [2, 3]:
            selected = {r['arm']: r for r in rows if r['representation'] == name and r['dimension'] == d}
            assert selected['million200']['row_epochs'] == selected['large800']['row_epochs'] == 209715200
    export(out/'support-scale-costs.csv', rows)
    write(out/'shared-preparation-components.json', {'utc': now(), 'components': components,
        'scope': 'Count each keyed component once for combined2D/3D recipes. Not an isolated GPU-search benchmark.'})
    for filename in ['support-scale-costs.csv', 'shared-preparation-components.json']:
        result['files'][filename] = sha(out/filename)
    for component in components.values():
        result['bindings'][component['path']] = component['sha256']
    result.update(cost_rows=24, shared_preparation_components=len(components),
                  incremental_allocated_bytes=incremental_bytes())
    assert sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) < .25*2**30
    write(out/'summary.json', result)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
