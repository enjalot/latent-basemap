"""Exact overlapping single-view ranks with one full-population identity pass."""
import numpy as np
from experiments.benchmark_20261019.truth import array_sha256
from .architecture_rank_v1 import exact_map_rank_tree, validate_architecture_truth
from .architecture_profiles_v1 import subset_truth


def overlap_profile(base, qm, core_rm, aux_rm, qi, ri, qf, rf, truth, qc, rc, ra,
                    checkpoint=None):
    validate_architecture_truth(truth, qi, ri, 15)
    if not all(np.isfinite(x).all() for x in (qm, core_rm)) or (aux_rm is not None and not np.isfinite(aux_rm).all()):
        raise ValueError('Full saved coordinates must be finite')
    if np.any((rc == ra) & (rc >= 0)):
        raise ValueError('An auxiliary must differ from its core')
    result = {key: value.copy() if isinstance(value, np.ndarray) else value for key, value in base.items()}
    order = np.argsort(ri, kind='stable')
    found = np.searchsorted(ri[order], truth['ids'])
    if np.any(found >= len(ri)) or not np.array_equal(ri[order[found]], truth['ids']):
        raise ValueError('Source target missing from full population')
    target_positions = order[found]
    n = len(qi)
    strict = base['rank_strictly_closer'].copy()
    ties = base['rank_tie_count'].copy()
    top = base['map_top15_reference_positions'].copy()
    distances = base['map_top15_distance_squared'].copy()
    payload = base['eligible_reference_count'].copy()
    sorted_members = []
    for membership in (rc, ra):
        indices = np.argsort(membership, kind='stable')
        sorted_members.append((indices, membership[indices]))
    for view in np.unique(qc):
        if view < 0:
            continue
        selected = np.flatnonzero(qc == view)
        sub, flat = subset_truth(truth, selected, qi[selected])
        chunks = []
        for indices, membership in sorted_members:
            lo, hi = np.searchsorted(membership, [view, view], side='left')
            hi = np.searchsorted(membership, view, side='right')
            chunks.append(indices[lo:hi])
        members = np.concatenate(chunks)
        if len(np.unique(members)) != len(members):
            raise AssertionError('Duplicated member incidence in one view')
        work = np.union1d(members, target_positions[flat])
        compact_ids = ri[work]
        sub['reference_ids_set_sha256'] = array_sha256(np.sort(compact_ids))
        reference = core_rm[work].copy()
        if aux_rm is not None:
            spilled = ra[work] == view
            reference[spilled] = aux_rm[work[spilled]]
        member = (rc[work] == view) | (ra[work] == view)
        rank = exact_map_rank_tree(qm[selected], reference, qi[selected], compact_ids, sub,
            eligible_ref_mask=member, query_families=qf[selected], reference_families=rf[work])
        strict[flat], ties[flat] = rank['rank_strictly_closer'], rank['rank_tie_count']
        local = rank['map_top15_reference_positions']
        top[selected] = np.where(local >= 0, work[np.maximum(local, 0)], -1)
        distances[selected] = rank['map_top15_distance_squared']
        payload[selected] = rank['eligible_reference_count']
        # Independent membership/family count, not inferred from the tree.
        family, counts = np.unique(rf[members], return_counts=True)
        count_by_family = dict(zip(family.tolist(), counts.tolist()))
        expected = np.array([len(members)-count_by_family.get(int(qf[q]), 0) for q in selected])
        if not np.array_equal(payload[selected], expected):
            raise AssertionError('Independent overlap view payload differs')
        if checkpoint:
            checkpoint(int(view), len(selected))
    requested = base['requested_budget']
    actual = np.minimum(requested, payload[:, None])
    coverage = np.zeros(n)
    recall = np.zeros((n, 6), np.float64)
    conditional = np.full((n, 6), np.nan)
    offsets, weights = truth['offsets'], truth['weights']
    for row in range(n):
        lo, hi = offsets[row:row+2]
        positions = target_positions[lo:hi]
        legal = (ri[positions] != qi[row]) & (rf[positions] != qf[row])
        if qc[row] >= 0:
            legal &= (rc[positions] == qc[row]) | (ra[positions] == qc[row])
        if not np.array_equal(strict[lo:hi] >= 0, legal) or np.any((ties[lo:hi] > 0) != legal):
            raise AssertionError('Source target eligibility differs from independent memberships')
        if np.any(strict[lo:hi][legal]+ties[lo:hi][legal] > payload[row]):
            raise AssertionError('Rank intervals exceed view payload')
        coverage[row] = weights[lo:hi][legal].sum()/15
        if legal.any():
            credit = np.clip((actual[row, :, None]-strict[lo:hi][legal])/ties[lo:hi][legal], 0, 1)
            recall[row] = (credit*weights[lo:hi][legal]).sum(1)/15
        if coverage[row] > 0:
            conditional[row] = recall[row]/coverage[row]
        returned = top[row][top[row] >= 0]
        if len(returned) != min(15, payload[row]) or len(np.unique(returned)) != len(returned):
            raise AssertionError('Incomplete/duplicated physical view top15')
        if np.any(ri[returned] == qi[row]) or np.any(rf[returned] == qf[row]):
            raise AssertionError('Base-excluded reference returned')
        if qc[row] >= 0 and not np.all((rc[returned] == qc[row]) | (ra[returned] == qc[row])):
            raise AssertionError('Returned reference outside requested view')
    if np.any(recall < 0) or np.any(recall > coverage[:, None]+1e-12) or np.any(coverage > 1+1e-12):
        raise AssertionError('Source mass decomposition failed')
    result.update(eligible_reference_count=payload, actual_budget=actual,
        actual_budget_over_eligible_reference_count=actual/np.maximum(payload[:, None], 1),
        coverage=coverage, recall=recall, conditional_recall=conditional, excluded_mass=1-coverage,
        eligible_but_missed=coverage[:, None]-recall, rank_strictly_closer=strict, rank_tie_count=ties,
        rank_min_one_based=np.where(strict >= 0, strict+1, -1),
        rank_max_one_based=np.where(strict >= 0, strict+ties, -1),
        categories_15_250_2000_beyond_excluded=np.column_stack((recall[:, 0], recall[:, 1]-recall[:, 0],
            recall[:, 2]-recall[:, 1], coverage-recall[:, 2], 1-coverage)),
        map_top15_reference_positions=top, map_top15_reference_ids=np.where(top >= 0, ri[np.maximum(top, 0)], -1),
        map_top15_distance_squared=distances, selected_core_view=qc.copy(),
        map_rank_backend='exact-compact-overlap-single-selected-view-v1')
    return result
