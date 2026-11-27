"""All prospective transfer effects, costs and original core comparison families."""
import os
from pathlib import Path
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now
from report_policy_comparisons import run as comparisons
from report_metric import export
from long_local_transfer_math import ALLOCATION, BASE, bytes_guard

def run():
    out = Path(os.environ['TRANSFER_OUT'])
    comparisons('long_local_transfer', 'long-local-transfer-report-intent-v1.json')
    summary = read(out/'summary.json'); rows, common = [], []
    def bind(root):
        p = root/'complete.json'; summary['bindings'][str(p)] = sha(p); return read(p)
    for name in read(H/'long-local-transfer-intent-v1.json')['panels']:
        for d in [2, 3]:
            key = f'{name}-{d}d'; large = bind(H/'large-maps-v1'/key)
            le = bind(H/'large-evaluation-v1'/key)
            for arm, stage, allocation, e in [('local100', 'long-local-transfer-maps-v1', ALLOCATION, 100),
                ('local33', 'mature-transfer-maps-v1', BASE, 33), ('flat263_long', None, None, 263)]:
                if stage:
                    local = bind(H/stage/key/allocation)
                    fits = [large['fits']['coarse200']]+[v['fit'] for v in local['fits']]
                    ev = bind(H/('long-local-transfer-evaluation-v1' if e == 100 else 'mature-transfer-evaluation-v1')/key)
                    projection = le['maps']['coarse200']['projection_seconds']+ev['projection_seconds']
                    levels, support = 2, 262144+16*24576
                    expected = (200+1.5*e)*262144
                else:
                    fits = [large['fits']['flat263long']]; levels, support = 1, 262144
                    projection = le['maps']['flat263-long']['projection_seconds']; expected = 263*262144
                assert sum(f['row_epochs'] for f in fits) == expected
                rows.append({'representation': name, 'dimension': d, 'arm': arm, 'training_row_epochs': expected,
                    'fit_nodes_counted_once': len(fits), 'CSR_schedule_checks': sum(f['epochs']*f['directed_edges_after_pruning'] for f in fits),
                    'sum_recorded_fit_call_seconds': sum(f['seconds'] for f in fits), 'intrinsic_projection_seconds': projection,
                    'query_placement_passes': levels, 'support_coordinate_bytes': support*d*4,
                    'reference_coordinate_route_bytes': 262144*(levels*d*4+(levels == 2)),
                    'isolated_preprocessing_seconds': None,
                    'scope': 'Unequal training work. Parent counted once; local search shared with33. Times are observed call sums, not end-to-end runtime. Payload excludes IDs, embeddings, indexes and metadata.'})
    for stage, role, family in [('hierarchy-duration-evaluation-v1', 'earlier_core_development', 18),
                                ('long-local-transfer-evaluation-v1', 'prospective_transfer_development', 6)]:
        root = H/stage; terminal = read(root/'terminal.json')
        assert terminal['status'] == 'complete' and terminal['summary_sha256'] == sha(root/'summary.json')
        summary['bindings'][str(root/'summary.json')] = sha(root/'summary.json')
        for case in read(root/'summary.json')['cases']:
            r = bind(root/f"{case['name']}-{case['dimension']}d")
            assert r['inference']['bootstrap']['family_size'] == family
            for c in r['inference']['contrasts']:
                if c.get('candidate') == (ALLOCATION if family == 18 else 'mature_fine15') and c.get('control') == 'flat263_long':
                    lo, hi = c['conditional_family_adjusted95_interval']
                    common.append({'representation': case['name'], 'dimension': case['dimension'], 'budget': c['budget'],
                        'delta_pp': 100*c['delta'], 'CI_low_pp': 100*lo, 'CI_high_pp': 100*hi,
                        'original_family_size': family, 'evidence_role': role,
                        'interval_sign': 'positive' if lo > 2e-13 else 'negative' if hi < -2e-13 else 'crosses_zero'})
    assert len(rows) == 24 and len(common) == 64
    for filename, values in [('recipe-costs.csv', rows), ('all-eight-spaces-versus-flat263-original-families.csv', common)]:
        export(out/filename, values); summary['files'][filename] = sha(out/filename)
    summary.update(cost_rows=24, original_family_comparison_rows=64, utc=now(), artifact_bytes=bytes_guard())
    write(out/'summary.json', summary)

if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
