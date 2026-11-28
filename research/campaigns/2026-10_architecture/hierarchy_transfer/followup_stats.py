"""Shared fixed-family query inference and descriptive retention groups."""
import math
import numpy as np
from common import H, read, sha
from inference import bootstrap, intervals


def analyze(name, key, delta, columns, seed, folder, *, bootstrap_writer=None):
    roles = H/'evaluation-panels-v1'/name
    rr = read(roles/'complete.json')
    assert sha(roles/'query-family.npy') == rr['files']['query-family.npy']
    family = np.load(roles/'query-family.npy')
    assert len(np.unique(family)) == len(family) == len(delta)
    assert delta.shape[1] == len(columns) and np.isfinite(delta).all()
    replicates, qualification = bootstrap(delta, seed)
    storage = None
    if bootstrap_writer is None:
        np.save(folder/'paired-bootstrap-delta.f64.npy', replicates)
        bootstrap_sha256 = sha(folder/'paired-bootstrap-delta.f64.npy')
    else:
        storage = bootstrap_writer(folder/'paired-bootstrap-delta.f64.npy', replicates)
        bootstrap_sha256 = storage['raw_npy_sha256']
    ci = intervals(replicates, len(columns))
    contrasts = []
    for k, column in enumerate(columns):
        mean = float(delta[:, k].mean())
        assert abs(mean-math.fsum(delta[:, k])/len(delta)) < 2e-13
        contrasts.append({**column, 'delta': mean, 'conditional_family_adjusted95_interval': ci[k].tolist()})
    cr = read(H/'cohorts-v1'/name/'complete.json')
    assert cr['role_receipt_sha256'] == sha(roles/'complete.json')
    assert sha(H/'cohorts-v1'/name/'labels.json') == cr['files']['labels.json']
    labels = read(H/'cohorts-v1'/name/'labels.json')
    boundary = H/'static-evaluation-v2'/key/'query-boundary.bool.npy'
    assert sha(boundary) == read(boundary.parent/'complete.json')['files'][boundary.name]
    labels['boundary'] = np.where(np.load(boundary), 'boundary', 'interior').tolist()
    cohorts = {}
    for axis, items in labels.items():
        items = np.asarray(items)
        groups, eligible = {}, []
        for group in np.unique(items):
            mask = items == group
            means = delta[mask].mean(0)
            groups[str(group)] = {'queries': int(mask.sum()), 'eligible': bool(mask.sum() >= 40), 'delta_means': means.tolist()}
            if mask.sum() >= 40:
                eligible.append((str(group), means))
        macro = np.mean([x[1] for x in eligible], axis=0).tolist() if eligible else None
        worst = np.min([x[1] for x in eligible], axis=0).tolist() if eligible else None
        cohorts[axis] = {'groups': groups, 'eligible_macro': macro, 'worst_eligible': worst,
                        'unassessable_groups': [g for g, v in groups.items() if not v['eligible']]}
    return {'contrasts': contrasts, 'cohorts': cohorts, 'bootstrap': {**qualification, 'family_size': len(columns)},
            'role_receipt_sha256': sha(roles/'complete.json'), 'boundary_sha256': sha(boundary),
            'bootstrap_sha256': bootstrap_sha256,
            **({'bootstrap_storage': storage} if storage is not None else {}),
            'scope': 'Conditional on fixed maps/supports/reference panel. No campaign-wide significance or subgroup noninferiority claim.'}
