"""Predeclared contrasts; only final matched-dose differences have a screen."""
import numpy as np
from size_dose_common import DOSES, key, endpoint_keys


def specifications():
    result = []
    for d in [2, 3]:
        for dose in DOSES:
            result.append({'name': f'matched-{d}d-{dose}', 'dimension': d, 'dose': dose,
                'kind': 'matched_size', 'terms': {key(12, d, dose): 1, key(2, d, dose): -1}})
    for d in [2, 3]:
        result.append({'name': f'within12m-{d}d-300k-minus-90k', 'dimension': d,
            'kind': 'within_12m_dose', 'terms': {key(12, d, 300000): 1, key(12, d, 90000): -1}})
    for d in [2, 3]:
        result.append({'name': f'gap-change-{d}d-300k-minus-100k', 'dimension': d,
            'kind': 'difference_of_dose_changes', 'terms': {key(12, d, 300000): 1,
                key(2, d, 300000): -1, key(12, d, 100000): -1, key(2, d, 100000): 1}})
    return result


def differences(values):
    return np.concatenate([sum(coef*values[name] for name, coef in spec['terms'].items())
                           for spec in specifications()], axis=1)


def macro_difference(left, right):
    return min(float(np.min(np.asarray(left[panel][kind][field])-right[panel][kind][field]))
               for panel in ['original250k', 'density2m']
               for kind in ['cohort_macro', 'continuity_cohort_macro']
               for field in ['field', 'decade', 'type'])


def compare(delta, intervals, records):
    results = []
    for i, spec in enumerate(specifications()):
        mean = delta[:, i*9:(i+1)*9].mean(axis=0)
        row = {**spec, 'difference': mean.tolist(), 'family95_intervals': intervals[i*9:(i+1)*9].tolist(),
               'primary_final_screen': spec['kind'] == 'matched_size' and spec.get('dose') == 300000}
        if len(spec['terms']) == 2:
            positive = next(name for name, coefficient in spec['terms'].items() if coefficient == 1)
            negative = next(name for name, coefficient in spec['terms'].items() if coefficient == -1)
            row['minimum_cohort_macro_difference'] = macro_difference(records[positive], records[negative])
        if row['primary_final_screen']:
            retained = min(mean[[1, 2, 3, 5, 6, 7, 8]]) >= -.005 and row['minimum_cohort_macro_difference'] >= -.01
            improved = min(mean[[0, 4]]) >= .01 and min(intervals[i*9+np.array([0, 4]), 0]) > 0
            row['retention_passed'] = bool(retained)
            row['one_point_both_panel_tight_screen_passed'] = bool(retained and improved)
        results.append(row)
    return results
