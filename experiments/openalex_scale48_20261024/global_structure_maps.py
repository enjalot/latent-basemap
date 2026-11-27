"""Score the fixed broad-geometry samples against validated map coordinates."""
from .common import *
from .global_structure_source import REG, output as source_output
from .global_structure_core import squared_distances, score, family_summary, finite, MARGINS
from .region_purity_maps import reference_role
from .region_purity_maps_v2 import coordinate_list
from .metric_inventory import score_records
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from experiments.benchmark_20261019.truth import array_sha256
import numpy as np
import sys
import time


def gather(bindings, count, positions):
    positions = np.asarray(positions, np.int64)
    assert positions.min() >= 0 and positions.max() < count
    values = []
    for b in bindings:
        assert bind(b['path']) == b
        values.append(np.load(b['path'], mmap_mode='r'))
    assert len(values) > 0 and all(x.ndim == 2 and x.shape[1] in [2, 3] for x in values)
    assert len({x.shape[1] for x in values}) == 1
    if len(values) == 1:
        assert len(values[0]) >= count
        out = np.asarray(values[0][positions], np.float64)
    else:
        assert sum(len(x) for x in values) == count
        out = np.empty((*positions.shape, values[0].shape[1]), np.float64)
        first = 0
        for value in values:
            mask = (positions >= first) & (positions < first+len(value))
            out[mask] = value[positions[mask]-first]
            first += len(value)
    assert np.isfinite(out).all()
    return out


def sweep():
    assert read(REG)['status'] == 'registered'
    added = retained = excluded = 0
    for rec in score_records():
        role = reference_role(rec)
        if role is None or rec['query_role'] != 'dev_queries':
            excluded += 1
            continue
        identifier = rec['summary']['sha256'][:24]
        rp = ROOT/'registrations/global-structure-maps'/(identifier+'.json')
        if rp.exists():
            assert read(rp)['score'] == rec['summary']; retained += 1
            continue
        if 'validation' in rec:
            validation = read(rec['validation']['path'])
            assert validation['status'] == 'passed' and not validation['failures']
            qb = coordinate_list(validation['coordinates']['dev_queries'])
        else:
            s = read(rec['summary']['path'])
            assert s['status'] == 'complete' and s['scalar_ranks_and_top15_passed'] and not s['sealed_test_opened']
            qb = coordinate_list(s['query_coordinates'])
        assert rec['query_count'] == 4096 and len(qb) == 1
        for b in qb+rec['reference_coordinates']:
            assert bind(b['path']) == b
        sp = source_output(rec['dataset'], role, rec['reference_count'])
        views = {'whole_reference': str(sp)}
        if role == 'proj_8m':
            views['fixed_first1m'] = str(source_output(rec['dataset'], role, 1000000))
        out = ROOT/'reports/global-structure-maps'/(identifier+'.json')
        immutable(rp, dict(status='registered', score=rec['summary'], dataset=rec['dataset'], family=rec['family'],
            model=rec['model'], placement=rec.get('placement'), training_support_rows=rec.get('training_support_rows'),
            reference_fitted_rows=rec.get('reference_fitted_rows'), reference_panel=rec['reference_panel'],
            reference_count=rec['reference_count'], reference_role=role,
            full_query_ids_sha256=rec['query_ids_sha256'], reference_ids_set_sha256=rec['reference_ids_set_sha256'],
            query_coordinates=qb, reference_coordinates=rec['reference_coordinates'], fit=rec['fit'],
            score_validation=rec.get('validation'), source_views=views, output=str(out),
            registration=bind(REG), source=bind(Path(__file__)), registered_utc=now()))
        jid = 'global-structure-map-'+identifier
        job(jid, [PYTHON, '-m', MODULE+'.global_structure_maps', 'run', rp], seconds=120,
            threads=2, memory=3, disk=.003, outputs=[out], dependencies=[rp, *set(views.values())], priority=92)
        validate(read(ROOT/'specs'/(jid+'.job.json')), read(ROOT/'campaign.json'))
        added += 1
    print(json.dumps(dict(added=added, retained=retained, excluded_other_populations=excluded)), flush=True)


def run(registration):
    start = time.monotonic(); rp = Path(registration); r = read(rp); reg = read(REG)
    assert r['status'] == 'registered' and r['registration'] == bind(REG) and r['source'] == bind(Path(__file__))
    assert reg['metric_core'] == bind(Path(__file__).with_name('global_structure_core.py'))
    assert bind(r['score']['path']) == r['score']
    out = Path(r['output']); assert not out.exists(); out.parent.mkdir(parents=True, exist_ok=True)
    views = []
    for label, source_path in r['source_views'].items():
        s = read(source_path)
        assert s['status'] == 'complete' and s['registration'] == bind(REG)
        assert s['dataset'] == r['dataset'] and s['reference_role'] == r['reference_role']
        assert s['full_query_ids_sha256'] == r['full_query_ids_sha256']
        assert s['reference_count'] <= r['reference_count']
        if label == 'whole_reference':
            assert s['reference_count'] == r['reference_count'] and s['reference_ids_set_sha256'] == r['reference_ids_set_sha256']
        else:
            assert label == 'fixed_first1m' and s['reference_role'] == 'proj_8m' and s['reference_count'] == 1000000
        arrays = {}
        for key, b in s['arrays'].items():
            assert bind(b['path']) == b; arrays[key] = np.load(b['path'], mmap_mode='r')
        md = s['metadata']; positions = arrays['query_positions']
        for key in ['groups', 'query_ids']:
            assert bind(md[key]['path']) == md[key]
        qids = np.asarray(np.load(md['query_ids']['path']), np.int64)
        assert array_sha256(qids) == s['full_query_ids_sha256']
        assert array_sha256(qids[positions]) == s['selected_query_ids_sha256']
        groups = np.load(md['groups']['path'])[positions]
        query = gather(r['query_coordinates'], len(qids), positions)
        references = gather(r['reference_coordinates'], r['reference_count'], arrays['reference_pairs'])
        assert query.shape[1] == references.shape[-1]
        distances = np.stack([squared_distances(query[i], references[i].reshape(-1, query.shape[1])).reshape(-1, 2)
                              for i in range(len(query))])
        result = score(arrays['source_squared_distances'], distances)
        # Every sampled point is covered by a query-order replay witness.
        replay = np.stack([squared_distances(query[i], references[i].reshape(-1, query.shape[1])).reshape(-1, 2)
                           for i in range(len(query)-1, -1, -1)])[::-1]
        np.testing.assert_array_equal(distances, replay)
        values = np.column_stack([result['per_query'], result['gap_weighted_per_query'],
                                  result['pair_distance_spearman_per_query']])
        vp = out.with_suffix('.'+label+'.per_query.npy'); np.save(vp, values)
        ep = out.with_suffix('.'+label+'.eligible_counts.npy'); np.save(ep, result['eligible_counts'])
        views.append(dict(view=label, source=bind(source_path), sampled_reference_count=s['reference_count'],
            query_count=s['query_count'], pairs_per_query=s['pairs_per_query'],
            selected_query_ids_sha256=s['selected_query_ids_sha256'], per_query=bind(vp), eligible_counts=bind(ep),
            family_summary=family_summary(values, groups), pooled_pair_distance_spearman=result['pooled_pair_distance_spearman'],
            source_exact_tie_count=result['source_exact_tie_count'], map_tie_on_source_strict_count=result['map_tie_on_source_strict_count'],
            relative_source_gap_quantiles=result['relative_source_gap_quantiles'], all_sampled_query_order_replay_bitwise=True))
    if r['reference_role'] == 'proj_8m' and r['reference_count'] == 1000000:
        np.testing.assert_array_equal(np.load(views[0]['per_query']['path']), np.load(views[1]['per_query']['path']))
    write(out, dict(status='complete', registration=bind(rp), metric_registration=bind(REG),
        dataset=r['dataset'], model=r['model'], placement=r['placement'], family=r['family'],
        training_support_rows=r['training_support_rows'], reference_fitted_rows=r['reference_fitted_rows'],
        reference_count=r['reference_count'], reference_panel=r['reference_panel'], dimension=query.shape[1],
        score=r['score'], fit=r['fit'], query_coordinates=r['query_coordinates'], reference_coordinates=r['reference_coordinates'],
        columns=['triplet_margin_0', 'triplet_margin_1e-4', 'triplet_margin_1e-3', 'triplet_margin_1e-2',
                 'source_gap_weighted_triplet', 'mean_within_query_distance_spearman'], views=views,
        interpretation=reg['interpretation'], uncertainty=reg['uncertainty'], protected_roles_opened=False,
        source=bind(Path(__file__)), elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('GLOBAL MAP', r['model'], r['reference_panel'], [v['family_summary']['mean'][0] for v in views], flush=True)


if __name__ == '__main__':
    {'sweep': sweep, 'run': run}[sys.argv[1]](*sys.argv[2:])
