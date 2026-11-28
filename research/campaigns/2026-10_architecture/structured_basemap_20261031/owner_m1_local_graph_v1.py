"""CPU-only original weighted graph restriction for M1 common E windows."""
from pathlib import Path
import math
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_m1_events_v1 import alias_table
from .owner_r4_assets_v1 import save_array
from .m1_local_events_v1 import local_pack, pack_digest


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    started = time.monotonic()
    guard = threadpool_limits(1)
    try:
        source = read(spec['source_result'])['result']
        projection = read(spec['projection_result'])['result']
        def array(b): return np.load(checked(b), allow_pickle=False)
        charts = array(projection['charts'])
        ids = array(source['roles']['ids'])
        graph = {k: array(b) for k, b in source['graph_arrays'].items()}
        left, right, weight = (graph[k] for k in ('left', 'right', 'weight'))
        eligible = charts[left] == charts[right]
        selected = np.flatnonzero(eligible)
        selected = selected[np.argsort(charts[left[selected]], kind='stable')]
        edge_counts = np.bincount(charts[left[selected]], minlength=16)
        edge_offsets = np.r_[0, np.cumsum(edge_counts)].astype(np.int64)
        threshold = np.empty(len(selected), np.float64)
        alias = np.empty(len(selected), np.int32)
        masses = np.zeros(16, np.float64)
        audits = {}
        for chart in range(16):
            start, end = edge_offsets[chart:chart+2]
            if start == end: continue
            t, a, counts, audit = alias_table(weight[selected[start:end]])
            threshold[start:end], alias[start:end] = t, a
            masses[chart] = audit['total_weight_fsum']
            audits[str(chart)] = audit
        pc = np.flatnonzero(masses > 0).astype(np.int32)
        pt, pa, pac, positive_audit = alias_table(masses[pc])
        members = np.lexsort((ids, charts)).astype(np.int64)
        member_counts = np.bincount(charts, minlength=16)
        member_offsets = np.r_[0, np.cumsum(member_counts)].astype(np.int64)
        negative_masses = member_counts.astype(np.float64) * (member_counts-1)
        nc = np.flatnonzero(negative_masses > 0).astype(np.int32)
        nt, na, nac, negative_audit = alias_table(negative_masses[nc])
        values = dict(edge_rows=selected, edge_offsets=edge_offsets, edge_threshold=threshold,
                      edge_alias=alias, positive_charts=pc, positive_threshold=pt, positive_alias=pa,
                      negative_charts=nc, negative_threshold=nt, negative_alias=na,
                      members=members, member_offsets=member_offsets)
        arrays = {k: save_array(out/'retained'/(k+'.npy'), v) for k,v in values.items()}
        key = tuple(source['stage_keys']['chart'])
        prefix = {}
        for update in (0, 1):
            l, r, c, e, attempts = local_pack(update, left, right, *values.values(), *key)
            if np.any(charts[l] != c) or np.any(charts[r] != c) or np.any(l[1638:] == r[1638:]):
                raise AssertionError('Common chart or negative nonself law failed')
            folder = out/'retained'/f'event{update}'
            folder.mkdir()
            prefix[str(update)] = dict(arrays={k:save_array(folder/(k+'.npy'),v) for k,v in
                                            [('left',l),('right',r),('charts',c),('edges',e)]},
                                       event_sha256=pack_digest(update,l,r,c,ids,key),integer_attempts=attempts)
        write(out/'result.json', dict(status='complete',result=dict(arrays=arrays,event_prefixes=prefix,
              edge_alias_audits=audits,positive_chart_audit=positive_audit,negative_chart_audit=negative_audit,
              edge_counts=edge_counts.tolist(),member_counts=member_counts.tolist(),
              retained_edges=int(eligible.sum()),original_edges=len(left),retained_weight=math.fsum(float(w) for w in weight[eligible]),
              original_weight=source['alias_audit']['total_weight_fsum'],source=bind(spec['source_result']),
              projection=bind(spec['projection_result']),pilot=spec.get('pilot',True),
              scope='Common final-or-cost E top1, all original within-chart weighted records, no radius/load/degree filter. Original edge ordinal retained; local positives chart mass then within-chart weight, uniform nonself negatives weighted by ordered pair count.'),
              elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started))
        raise


if __name__=='__main__': main(sys.argv[1])
