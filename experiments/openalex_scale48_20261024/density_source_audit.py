"""Boundary-focused source-radius audit using full component-distance searches."""
from .common import *
from .public_source import Source, ReferenceView
import numpy as np
import sys
import time


def component_radii(view, anchors, *, chunk=4096, threads=4):
    """CPU subtraction/square/reduction; no cosine candidate shortlist."""
    import torch
    torch.set_num_threads(threads)
    anchors = np.asarray(anchors, np.int64)
    queries = np.asarray(view[anchors], np.float32)
    tq = torch.from_numpy(queries)
    best = torch.full((len(anchors), 15), torch.inf, dtype=torch.float32)
    with torch.inference_mode():
        for begin in range(0, len(view), chunk):
            end = min(begin+chunk, len(view))
            block = np.ascontiguousarray(view[slice(begin, end)], dtype=np.float32)
            diff = torch.from_numpy(block)[:, None, :]-tq[None, :, :]
            d2 = torch.sum(diff*diff, dim=2).T
            for j, row in enumerate(anchors):
                if begin <= row < end:
                    d2[j, int(row)-begin] = torch.inf
            candidates = torch.topk(d2, min(15, end-begin), largest=False, sorted=False).values
            best = torch.topk(torch.cat([best, candidates], dim=1), 15, largest=False, sorted=True).values
    assert torch.isfinite(best).all()
    return np.sqrt(best.numpy().astype(np.float64)).mean(axis=1)


def choose(pool, radius, epsilons, seed=20261024):
    pool = np.asarray(pool)
    chosen = set(np.lexsort((pool, radius))[:4].tolist())
    chosen.update(np.lexsort((pool, -radius))[:4].tolist())
    for epsilon in epsilons:
        chosen.update(np.lexsort((pool, abs(radius-epsilon)))[:2].tolist())
    chosen.update(np.random.default_rng(seed).choice(len(pool), min(8, len(pool)), replace=False).tolist())
    return np.array(sorted(chosen, key=lambda i: int(pool[i])), np.int64)


def qualify():
    from experiments.metrics.density_v3 import high_d_radii
    rng=np.random.default_rng(484)
    x=rng.normal(size=(256,32)).astype(np.float32)
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    x[:20]=x[20]
    for i in range(21,41):
        x[i]=x[40]+np.float32((i-20)*1e-5)*rng.normal(size=32).astype(np.float32)
        x[i]/=np.linalg.norm(x[i])
    anchors=np.r_[0,19,20,21,25,39,40,85,255]
    actual=component_radii(x,anchors,chunk=37,threads=1)
    dense=[]
    for row in anchors:
        dx=x-x[row];d2=np.einsum('ij,ij->i',dx,dx,dtype=np.float32);d2[row]=np.inf
        dense.append(np.sqrt(np.sort(np.partition(d2,14)[:15]).astype(np.float64)).mean())
    dense=np.asarray(dense)
    np.testing.assert_allclose(actual,dense,rtol=0,atol=2e-7)
    inherited=high_d_radii(x,anchors,k=15,corpus_chunk=53,anchor_tile=4,threads=1)
    np.testing.assert_allclose(actual,inherited,rtol=0,atol=2e-7)
    assert (actual[:3]==0).all() and (actual[3:]>0).all()
    replay=component_radii(x,anchors[::-1],chunk=61,threads=1)[::-1]
    np.testing.assert_array_equal(actual,replay)
    write(ROOT/'reports/density-source-audit-qualification-v1.json',dict(status='passed',
        self_excluded_dense_component_oracle=True,duplicates_and_near_duplicates=True,
        anchor_order_and_corpus_chunk_replay_bitwise=True,metric_core_fixture_agrees=True,
        maximum_absolute_dense_error=float(abs(actual-dense).max()),
        core=bind(Path(__file__)),metric_core=bind(REPO/'experiments/metrics/density_v3.py'),completed_utc=now()))


def run(path):
    start=time.monotonic();sp=Path(path);source_receipt=read(sp)
    assert source_receipt['status']=='complete'
    rp=ROOT/'registrations/density-source-boundary-audit-v1.json';reg=read(rp)
    assert str(sp) in reg['source_universes'] and reg['core']==bind(Path(__file__))
    qual=read(reg['qualification']['path']);assert qual['status']=='passed' and qual['core']==reg['core']
    for key in ['ids','radii']:
        assert bind(source_receipt[key]['path'])==source_receipt[key]
    pool=np.load(source_receipt['ids']['path']);hd=np.load(source_receipt['radii']['path'])
    selected=choose(pool,hd,reg['epsilons'],reg['seed']);anchors=pool[selected]
    source=Source(source_receipt['dataset'])
    assert source.record['role_manifest']==source_receipt['role_manifest']
    view=ReferenceView(source,source_receipt['role'],source_receipt['reference_count'])
    direct=component_radii(view,anchors,threads=4);source.close()
    error=abs(direct-hd[selected]);passed=bool(np.max(error)<=reg['absolute_tolerance'])
    epsilon=[]
    for value in reg['epsilons']:
        old=hd[selected]>value;new=direct>value
        epsilon.append(dict(epsilon=value,agreements=int((old==new).sum()),
            disagreements=[dict(anchor=int(anchors[i]),reported=float(hd[selected[i]]),
                                direct=float(direct[i])) for i in np.flatnonzero(old!=new)]))
    report=dict(status='complete',source_universe=bind(sp),registration=bind(rp),qualification=reg['qualification'],
        dataset=source_receipt['dataset'],role=source_receipt['role'],reference_count=source_receipt['reference_count'],
        anchors=anchors.tolist(),pool_positions=selected.tolist(),reported_radii=hd[selected].tolist(),
        direct_radii=direct.tolist(),absolute_errors=error.tolist(),maximum_absolute_error=float(error.max()),
        numerical_tolerance_passed=passed,epsilon_eligibility=epsilon,
        all_audited_epsilon_masks_identical=all(not e['disagreements'] for e in epsilon),
        interpretation='Source-only selection targets radius extremes and all registered exclusion thresholds, plus seeded random anchors. Exhaustive CPU component distances have no cosine candidate preselection. This is a targeted witness audit,not proof over every10000anchor. Small FP32 reduction differences are recorded explicitly; any eligibility discrepancy needs review.',
        source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now())
    out=ROOT/'reports/density-source-audits'/source_receipt['dataset']/(sp.parent.name+'.json')
    write(out,report)
    print('DENSITY SOURCE BOUNDARY AUDIT',source_receipt['dataset'],sp.parent.name,len(anchors),error.max(),
          report['all_audited_epsilon_masks_identical'],flush=True)
    assert passed, 'Source-radius candidate reduction disagrees with direct full-source search'


if __name__=='__main__':
    if sys.argv[1]=='qualify':qualify()
    else:run(sys.argv[1])
