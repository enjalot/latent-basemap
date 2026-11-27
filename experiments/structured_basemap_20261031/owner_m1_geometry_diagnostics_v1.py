"""Original M1 final-radius, graph-mass, angular and flattening diagnostics."""
from pathlib import Path
import sys, time, traceback, math
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_m1_cohorts_v1 import array
from .owner_m1_profiles_v1 import summary
from .owner_p1_profiles_v1 import unbundle
from .owner_r4_truth_v1 import bundle
from .owner_r4_assets_v1 import save_array


def weighted_summary(x, weight):
    positive = np.asarray(weight) > 0
    x, weight = np.asarray(x)[positive], np.asarray(weight, np.float64)[positive]
    if not len(x): return dict(mass=0., quantiles=None, mean=None)
    order = np.argsort(x, kind='stable'); x, weight = x[order], weight[order]
    cumulative = np.cumsum(weight, dtype=np.float64); total = math.fsum(weight)
    return dict(mass=total, mean=math.fsum(x * weight) / total,
                probabilities=[.5, .95, .99, 1],
                quantiles=x[np.minimum(np.searchsorted(cumulative, np.array([.5, .95, .99, 1]) * total, side='left'), len(x)-1)].tolist())


def main(path):
    import torch
    from . import m1_geometry_batched_v1 as g
    from .owner_m1_events_v1 import integer53, uniform53
    spec = read(path); out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    started = time.monotonic(); guard = threadpool_limits(1)
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    try:
        source = read(spec['source_result'])['result']
        training = read(spec['training_projection_result'])['result']
        evaluation = read(spec['evaluation_projection_result'])['result']
        routes = read(spec['routing_result'])['result']
        es = read(spec['evaluation_source_result'])['result']
        left, right, weight = (array(source['graph_arrays'][k]) for k in ('left', 'right', 'weight'))
        weight = weight.astype(np.float64)
        pe = array(training['prototypes']['E16xH16']['e']).astype(np.float64)
        pv = array(training['prototypes']['E16xH16']['v'])
        scalar = torch.tensor(training['projection']['E16xH16']['scalar'], dtype=torch.float64)
        cache = {}; radius_results = {}; full_stats = {}
        roles = {'train': training, **evaluation['roles']}
        def geometry(p, v):
            squared = np.empty(len(v), np.float64)
            tangent = np.empty_like(v, dtype=np.float64)
            with torch.no_grad():
                for first in range(0, len(v), 8192):
                    n = min(8192, len(v)-first)
                    with g.batch_checks(): d, t = g.stable_geometry(torch.from_numpy(p[first:first+n]), torch.from_numpy(v[first:first+n]), scalar)
                    squared[first:first+n] = d.numpy(); tangent[first:first+n] = t.numpy()
            return squared, tangent
        for policy, metric in [('common-E', 'E-native'), ('native-H', 'H-native')]:
            train_chart = array(routes['routes']['train'][metric]['top3'])[:, 0]
            retained = train_chart[left] == train_chart[right]
            mass = np.bincount(left[retained], weights=weight[retained], minlength=len(train_chart))
            mass += np.bincount(right[retained], weights=weight[retained], minlength=len(train_chart))
            full_stats[policy] = dict(original_weight=math.fsum(weight), retained_weight=math.fsum(weight[retained]),
                retained_edges=int(retained.sum()), endpoint_mass=save_array(out/'retained'/(policy+'-retained-endpoint-mass.npy'), mass))
            radius_results[policy] = {}
            for role, record in roles.items():
                charts = array(routes['routes'][role][metric]['top3'])[:, 0]
                v = array(record['projection']['E16xH16']['v'])
                d, _ = geometry(pv[charts], v)
                rho = np.sqrt(d); z = np.sqrt(float(scalar)) * rho
                stretch = np.ones_like(z); np.divide(np.sinh(z), z, out=stretch, where=z != 0)
                f = out / 'retained' / policy / role; f.mkdir(parents=True)
                write(f/'radius.json', bundle(f/'radius.npz', dict(chart=charts, rho=rho, dimensionless_radius=z,
                    S=stretch, flagged=z > 1)))
                cells = {}
                for j in range(16):
                    mask = charts == j
                    cell = dict(records=int(mask.sum()), rho=summary(rho[mask]), dimensionless_radius=summary(z[mask]),
                                S=summary(stretch[mask]), flagged_records=int((z[mask] > 1).sum()))
                    if role == 'train':
                        w = mass[mask]; total = math.fsum(w)
                        cell['retained_graph_endpoint_mass'] = dict(rho=weighted_summary(rho[mask], w),
                            dimensionless_radius=weighted_summary(z[mask], w), S=weighted_summary(stretch[mask], w),
                            flagged_fraction=math.fsum(w[z[mask] > 1]) / total if total > 0 else None)
                    cells[str(j)] = cell
                radius_results[policy][role] = dict(arrays=bind(f/'radius.json'), global_records=dict(rho=summary(rho),
                    dimensionless_radius=summary(z), S=summary(stretch), flagged_fraction=float(np.mean(z > 1))), charts=cells)
                cache[(policy, role)] = (charts, z > 1)
                write(out/'progress.json', dict(policy=policy, role=role, elapsed_seconds=time.monotonic()-started))
        # Full truth includes source neighbors excluded by either chart policy.
        truth_results = {}
        for panel, qrole, rrole, n, truth_key in [('clean','dev','reference_clean',4096,'truth'),
                ('fitted','fitted_A','train',512,'truth'), ('unseen_fitted','dev','train',512,'unseen_fitted_truth')]:
            truth = unbundle(read(spec[panel + '_truth_result'])['result'][truth_key])
            rr = es['roles']['train_A_1000000' if rrole == 'train' else rrole]
            ri, rf = array(rr['ids']), array(rr['families'])
            qf = array(es['roles'][qrole]['families'])[:n]
            order = np.argsort(ri, kind='stable')
            target = order[np.searchsorted(ri[order], truth['ids'])]
            counts = np.diff(truth['offsets']); query = np.repeat(np.arange(n), counts)
            v = array(roles[rrole]['projection']['E16xH16']['v'])
            truth_results[panel] = {}
            for policy in ('common-E', 'native-H'):
                qc, qflag = cache[(policy, qrole)]; rc, rflag = cache[(policy, rrole)]
                d, _ = geometry(pv[qc[:n][query]], v[target])
                flagged = float(scalar) * d > 1
                eligible = rc[target] == qc[:n][query]
                source_mass = np.bincount(query, weights=truth['weights'] * flagged, minlength=n) / 15
                excluded_mass = np.bincount(query, weights=truth['weights'] * flagged * ~eligible, minlength=n) / 15
                payload = np.bincount(rc[rflag], minlength=16)[qc[:n]].astype(np.int64)
                all_payload = np.bincount(rc, minlength=16)[qc[:n]].astype(np.int64)
                # Complete-family exclusions apply to the eligible payload too.
                family_order = np.argsort(rf, kind='stable'); sorted_family = rf[family_order]
                for q in range(n):
                    lo, hi = np.searchsorted(sorted_family, qf[q], side='left'), np.searchsorted(sorted_family, qf[q], side='right')
                    pos = family_order[lo:hi]; keep = rc[pos] == qc[q]
                    all_payload[q] -= int(keep.sum()); payload[q] -= int((keep & rflag[pos]).sum())
                f = out / 'retained' / panel / policy; f.mkdir(parents=True)
                write(f/'source-mass.json', bundle(f/'source-mass.npz', dict(query_radius_flag=qflag[:n],
                    flagged_payload=payload, total_payload=all_payload, source15_flagged_fraction=source_mass,
                    source15_flagged_excluded_fraction=excluded_mass, source15_target_flags=flagged,
                    source15_target_dimensionless_radius=np.sqrt(float(scalar) * d))))
                truth_results[panel][policy] = dict(arrays=bind(f/'source-mass.json'), flagged_payload=summary(payload),
                    total_payload=summary(all_payload), source15_flagged_fraction=summary(source_mass),
                    source15_flagged_excluded_fraction=summary(excluded_mass), query_flagged=int(qflag[:n].sum()))
        # Two originally registered pair laws, neither changes the optimizer tape.
        uniform = array(routes['gamma']['pairs']); key = source['stage_keys']['diagnostic-positive-pairs']
        threshold, alias = array(source['alias']['threshold']), array(source['alias']['alias'])
        edges = np.empty(32768, np.int64)
        for slot in range(len(edges)):
            col, _ = integer53(0, slot, 0, 0, len(threshold), *key)
            edges[slot] = col if uniform53(0, slot, 0, 1, *key) < threshold[col] else alias[col]
        positive = np.column_stack((left[edges], right[edges]))
        pair_results = {}; cap_results = {}
        for arm, record in training['projection'].items():
            raw, v = array(record['raw'])[:, 16:].astype(np.float64), array(record['v'])
            raw_radius = np.sqrt(np.sum(raw*raw, axis=1)); capped = np.sqrt(np.sum(v*v, axis=1))
            radial = 1-np.tanh(raw_radius/4)**2; transverse = np.ones_like(radial)
            np.divide(4*np.tanh(raw_radius/4), raw_radius, out=transverse, where=raw_radius != 0)
            cap_results[arm] = dict(raw_radius=summary(raw_radius), capped_radius=summary(capped),
                cap_occupancy_fraction=float(np.mean(capped >= 3.9)), radial_derivative=summary(radial),
                transverse_derivative=summary(transverse), exactly_zero_radial=int((radial == 0).sum()),
                exactly_zero_transverse=int((transverse == 0).sum()))
        h = training['projection']['E16xH16']; e, v = array(h['e']).astype(np.float64), array(h['v'])
        for law, pairs in [('uniform', uniform), ('weighted-positive', positive)]:
            a, b = pairs.T; native2, _ = geometry(v[a], v[b]); delta = e[a]-e[b]
            native_product2 = native2 + np.sum(delta*delta, axis=1)
            norms = np.sqrt(np.sum(v[a]*v[a], axis=1) * np.sum(v[b]*v[b], axis=1))
            cosine = np.full(len(a), np.nan); np.divide(np.sum(v[a]*v[b], axis=1), norms, out=cosine, where=norms != 0)
            angles = np.arccos(np.clip(cosine, -1, 1)); cells = {}
            for policy in ('common-E', 'native-H'):
                c = cache[(policy, 'train')][0]; same = c[a] == c[b]
                _, ta = geometry(pv[c[a]], v[a]); _, tb = geometry(pv[c[a]], v[b])
                tangent2 = np.sum((ta-tb)**2, axis=1) + np.sum(delta*delta, axis=1)
                ratio = np.full(len(a), np.nan); valid = same & (tangent2 > 0)
                ratio[valid] = np.sqrt(native_product2[valid] / tangent2[valid])
                observed = np.r_[a[valid], b[valid]]; values = np.r_[ratio[valid], ratio[valid]]
                occurrences = np.bincount(observed, minlength=len(v)); sums = np.bincount(observed, weights=values, minlength=len(v))
                record_means = sums[occurrences > 0] / occurrences[occurrences > 0]
                cells[policy] = dict(within_chart_pairs=int(same.sum()), undefined_zero_tangent_pairs=int((same & (tangent2 == 0)).sum()),
                    pair_weighted_ratio=summary(ratio[same]), equal_observed_record_mean_ratio=summary(record_means),
                    observed_records=int((occurrences > 0).sum()), scope='Final H product metric divided by same-prototype transported-log product distance. Pair sample only; record means equally weight records observed in this sample.')
            f = out / 'retained' / ('pairs-' + law); f.mkdir()
            write(f/'pairs.json', bundle(f/'pairs.npz', dict(pairs=pairs, native_product_squared=native_product2,
                H_factor_squared=native2, angles=angles)))
            pair_results[law] = dict(arrays=bind(f/'pairs.json'), angular=summary(angles),
                numerical_cosine_outside_unit=int((np.abs(cosine) > 1).sum()), zero_radius_pairs=int((norms == 0).sum()),
                H_factor=summary(native2), E_factor=summary(np.sum(delta*delta, axis=1)), charts=cells)
        write(out/'result.json', dict(status='complete', result=dict(radius=radius_results, retained_graph_mass=full_stats,
            full_source15_radius=truth_results, pairs=pair_results, cap=cap_results, scientific=spec['scientific'],
            routing=bind(spec['routing_result']), projection=bind(spec['evaluation_projection_result']),
            scope='Full final natural-record and retained-original-graph endpoint-mass radius/S, all original source15 targets including excluded neighbors, and original fixed32768 uniform/weighted-positive pair laws. Radius flags never remove records or change geometry. Final saved canonical FP32/FP64 states; angular pair and flattening summaries do not represent every intermediate training forward. Curvature is learned parameter, not identified population curvature; finite radius never guarantees neighbor order or 3D capacity.'), elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(), scientific_rejection=False, elapsed_seconds=time.monotonic()-started)); raise


if __name__ == '__main__': main(sys.argv[1])
