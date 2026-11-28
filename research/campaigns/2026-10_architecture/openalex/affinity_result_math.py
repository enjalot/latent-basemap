"""Independent coefficient and decision calculations for the attraction audit."""
import numpy as np


def independent_contrasts(values):
    keys = sorted(values)
    weights = np.zeros((14, len(keys)))
    definitions = []
    row = 0
    for dimension in [2, 3]:
        common = f'{dimension}d-k15-uniform'
        for law in ['k15-weighted', 'k300-uniform', 'k300-weighted']:
            candidate = f'{dimension}d-{law}'
            for control in [common, f'original-{dimension}d']:
                weights[row, keys.index(candidate)] = 1
                weights[row, keys.index(control)] = -1
                definitions.append((candidate, control))
                row += 1
    for dimension in [2, 3]:
        for law, weight in [('k300-weighted', 1), ('k300-uniform', -1),
                            ('k15-weighted', -1), ('k15-uniform', 1)]:
            weights[row, keys.index(f'{dimension}d-{law}')] = weight
        definitions.append((f'interaction-{dimension}d', None))
        row += 1
    result = np.einsum('ck,kqm->qcm', weights,
                       np.stack([values[key] for key in keys])).reshape(len(values[keys[0]]), 126)
    return result, definitions


def explicit_bootstrap(values, draws, seed, check=lambda: None):
    generator = np.random.default_rng(seed)
    output = np.empty((draws, values.shape[1]), dtype=np.float64)
    for begin in range(0, draws, 25):
        check()
        count = min(25, draws-begin)
        rows = generator.integers(0, len(values), size=(count, len(values)))
        output[begin:begin+count] = values[rows].mean(axis=1)
    return output


def independent_screen(mean, intervals, cohort_minimum):
    tight = min(mean[0], mean[4]) >= .01 and min(intervals[0, 0], intervals[4, 0]) > 0
    broad = min(mean[1], mean[2], mean[5], mean[6], mean[7]) >= -.005
    continuity = min(mean[3], mean[8]) >= -.005
    cohort = cohort_minimum >= -.01
    return bool(tight and broad and continuity and cohort), [bool(v) for v in [tight, broad, continuity, cohort]]
