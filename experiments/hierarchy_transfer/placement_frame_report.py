"""Completed factorial inference, descriptive frame scales, and reused fit costs."""
import os
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, read, write, now, sha
from report_policy_comparisons import run as comparisons
from report_metric import export
from placement_frame_math import CELLS, NEW, bytes_guard


def run():
    out = Path(os.environ['TRANSFER_OUT'])
    comparisons('placement_frame', 'placement-frame-report-intent-v1.json')
    summary = read(out/'summary.json')
    costs, descriptors = [], []
    for case in read(H/'placement-frame-evaluation-v1/summary.json')['cases']:
        name, d = case['name'], case['dimension']
        key = f'{name}-{d}d'
        root = H/'placement-frame-evaluation-v1'/key
        r = read(root/'complete.json')
        cr_path = H/'policy-costs-placement-v1'/key/'complete.json'
        cr = read(cr_path)
        summary['bindings'][str(cr_path)] = sha(cr_path)
        base = cr['policies']['D_raw_sorted_then_align']
        for path, digest in cr['input_receipts'].items():
            assert sha(path) == digest
            summary['bindings'][path] = digest
        for arm in CELLS:
            if arm in NEW:
                time = r['new_placement_times'][arm]
                placement, delivery, incremental = time['projection'], time['delivery_transform'], time['projection']+time['delivery_transform']
            else:
                label = 'D_raw_sorted_then_align' if arm == 'raw' else 'C_local_aligned'
                p = cr['policies'][label]
                placement = p['intrinsic_panel_projection_seconds_if_identified']
                delivery = p.get('post_placement_alignment_and_qualification_seconds', 0.)
                incremental = 0.
            costs.append({'representation': name, 'dimension': d, 'cell': arm,
                'training_row_epochs': base['training_row_epochs'],
                'sum_recorded_fit_call_seconds': base['sum_recorded_fit_call_seconds'],
                'new_fits': 0, 'incremental_experiment_placement_and_delivery_seconds': incremental,
                'intrinsic_projection_seconds_shared_host': placement,
                'delivery_transform_and_qualification_seconds': delivery,
                'placement_passes': 1, 'coordinate_levels': 1,
                'support_coordinate_bytes': 16*6144*d*4,
                'static_coordinate_bytes_per_million': 1000000*d*4,
                'fine_view_coordinate_and_route_bytes_per_million': 1000000*(d*4+1),
                'isolated_source_search_seconds': None,
                'scope': 'Fixed local fits and exact source searches reused. Frame recipe includes coordinate-dependent RNG and FP32 rounding. Small transform parameters, IDs, embeddings and search index excluded from coordinate payload.'})
        values = np.array([w['alignment']['scale'] for w in r['windows']])
        for q, v in zip([0, .25, .5, .75, 1], np.quantile(values, [0, .25, .5, .75, 1])):
            descriptors.append({'representation': name, 'dimension': d, 'windows': 16,
                'quantile': q, 'training_fitted_alignment_scale': float(v),
                'scope': 'Descriptive existing geometry; not an independent causal predictor.'})
    assert len(costs) == 64 and len(descriptors) == 80
    for filename, rows in [('frame-costs.csv', costs), ('alignment-scales.csv', descriptors)]:
        export(out/filename, rows)
        summary['files'][filename] = sha(out/filename)
    summary.update(cost_rows=len(costs), alignment_descriptor_rows=len(descriptors), artifact_bytes=bytes_guard())
    write(out/'summary.json', summary)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
