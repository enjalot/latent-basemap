"""Score every training node within its owner before choosing a display level."""
from .common import *
from .adaptive_defect_core import point_scores
import numpy as np
import multiprocessing as mp
import sys
import time


def task(args):
    name, cell = args
    from .slot_swap import topology
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        start = time.monotonic()
        fit = read(ROOT/'fits'/name/'fit.json')
        p = read(fit['partition']['path'])
        owner = np.load(p['owner']['path'], mmap_mode='r')
        rows = np.flatnonzero(owner == cell)
        world = np.load(fit['coordinates']['path'], mmap_mode='r')
        graph = read(ROOT/'data/scale2m/manifest.json')['source_graph']['indices']
        positive = np.load(graph['path'], mmap_mode='r')[rows, :15]
        position = np.full(len(owner), -1, np.int32)
        position[rows] = np.arange(len(rows))
        local = position[positive]
        bp, bi, bw, *rest = topology(world[rows], local)
        score = point_scores(local, bp, bi, bw)
        assert np.isfinite(score).all() and (score >= 0).all() and (score <= 1+1e-12).all()
        return rows, score, dict(owner=cell, rows=len(rows), recall=float(score.mean()), cutoff_tie_rows=int(rest[-1]), seconds=time.monotonic()-start)


def run(name):
    start = time.monotonic()
    rp = ROOT/'registrations/round38-v1.json'
    reg = read(rp)
    assert name in [reg['parent'], reg['child']]
    qp = ROOT/'reports/round38-defect-qualification-v1.json'
    q = read(qp)
    assert q['status'] == 'passed' and q['core'] == bind(Path(__file__).with_name('adaptive_defect_core.py'))
    assert q['topology_core'] == bind(Path(__file__).with_name('slot_swap.py'))
    fp = ROOT/'fits'/name/'fit.json'
    fit = read(fp)
    assert bind(fit['coordinates']['path']) == fit['coordinates']
    p = read(fit['partition']['path'])
    owner = np.load(p['owner']['path'])
    assert len(owner) == 2000000
    value = np.empty(len(owner), np.float64)
    touched = np.zeros(len(owner), bool)
    records = []
    with mp.get_context('spawn').Pool(4) as pool:
        for i, (rows, score, detail) in enumerate(pool.imap_unordered(task, [(name, int(c)) for c in np.unique(owner)], chunksize=1)):
            assert not touched[rows].any()
            value[rows], touched[rows] = score, True
            records.append(detail)
            if i % 32 == 0:
                print('TRAINING DEFECT', name, i+1, len(np.unique(owner)), time.monotonic()-start, flush=True)
    assert touched.all()
    out = ROOT/'data/adaptive-defect'/name
    out.mkdir(parents=True)
    np.save(out/'recall.f64.npy', value)
    write(out/'complete.json', dict(status='complete', fit=bind(fp), partition=fit['partition'],
        recall=bind(out/'recall.f64.npy'), mean=float(value.mean()), owner_records=sorted(records, key=lambda x: x['owner']),
        scope='Owner-restricted B15 against inherited approximate training-source15 identities, global denominator15. Exact FP64 map cutoff ties. A train-only display-policy statistic, not new evaluation truth.',
        training_source_graph=read(ROOT/'data/scale2m/manifest.json')['source_graph'],
        qualification=bind(qp), source=bind(Path(__file__)), registration=bind(rp),
        protected_roles_opened=False, elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('TRAINING DEFECT COMPLETE', name, value.mean(), time.monotonic()-start, flush=True)


if __name__ == '__main__':
    run(sys.argv[1])
