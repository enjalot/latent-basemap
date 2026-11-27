"""Prospective admission for the independent H44 finite seam diagnostic."""
from .common import *
from . import chart_boundary_paths as study
from . import chart_capacity_work_register as budgets
from .scheduler_v3 import admission_lock
from .jobs import spec, enqueue
import ast
import sys


def stages():
    result = []
    def add(step, action, ds='shared', seconds=90, threads=2, memory=4, disk=.002, gpu=False, output=None, deps=()):
        name = f'82-chart-boundary-{step:02d}-{action}-{ds}'
        result.append(dict(id=name, action=action, dataset=ds, seconds=seconds, threads=threads, memory=memory,
            disk=disk, gpu=gpu, fit=False, outputs=[str(output)], dependencies=[dict(path=str(p)) for p in deps]))
        return ROOT/'jobs'/name/'receipt.json'
    q = add(0, 'qualify', seconds=60, disk=.001, output=study.QUAL)
    for ds in ('openalex', 'monet'):
        out = study.directory(ds)
        prep = add(1, 'prepare', ds, output=out/'prepare.json', deps=[q])
        run = add(2, 'run', ds, seconds=600, threads=4, memory=12, disk=.004, gpu=True, output=out/'paths.json', deps=[prep])
        add(3, 'analyze', ds, seconds=120, disk=.002, output=out/'analysis.json', deps=[run])
    return result


def draft():
    p = read(study.piece.REG)
    data = {k:p[k] for k in ('inputs','source_roles','fine_states','kernel')}
    data.update(fits={}, retained_queries={})
    for ds in ('openalex', 'monet'):
        data['fits'][ds] = dict(baseline=p['baseline_fits'][ds],
            depth=bind(ROOT/'hierarchy'/ds/'chart-resolution-depth-v1/depth/fit-d3.json'),
            piecewise=bind(ROOT/'hierarchy'/ds/'chart-piecewise-v1/piecewise/fit-d3.json'))
        data['retained_queries'][ds] = dict(baseline=p['retained_baseline_queries'][ds],
            teacher=read(checked(p['inputs'][ds]['teacher_projection_d3']))['arrays'],
            depth=bind(ROOT/'retentions/closed-resolution-cache-v1'/f'{ds}-depth-queries.npz'),
            piecewise=bind(ROOT/'retentions/closed-chart-controls-v1'/f'{ds}-piecewise-queries.npz'))
        for group in ('fits','retained_queries'):
            for b in data[group][ds].values(): checked(b)
        for fit in data['fits'][ds].values():
            v=read(checked(fit)); checked(v['weights']); checked(v['normalization'])
    paths = list(dict.fromkeys([__file__,study.__file__,budgets.__file__,*[b['path'] for b in p['sources']]]))
    for path in paths: ast.parse(Path(path).read_text())
    return data,paths,stages()


def inspect():
    data,paths,jobs=draft();f=budgets.forecast(jobs)
    print(json.dumps(dict(sources=len(paths),stages=len(jobs),forecast=f,failures=budgets.failures(f)),indent=2))


def register():
    assert not study.REG.exists()
    data,paths,jobs=draft();review=ROOT/'audits/chart-boundary-paths-prospective-review-v1.json'
    assert read(review)['status']=='passed' and read(review)['sources']==[bind(p) for p in paths]
    with admission_lock(ROOT):
        f=budgets.forecast(jobs);assert not budgets.failures(f),budgets.failures(f)
        assert f['prospective_storage_with_all_reservations_and_closeout_gib']+.012<6
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],**data,
            stages=jobs,forecasts=f,prospective_review=bind(review),
            hypothesis='The H39 same-point internal sibling mismatch may appear as a finite jump when an input crosses the actual fixed router boundary. Continuous H25 and depth functions in the same visible parent provide controls. Native insertion supplies a separate anchor-based control.',
            selection='For every one of 32 sibling pairs among the fixed 64 internal leaves, select one minimum float64 source-distance pair from the same 1024 exposed development queries, with stable source-ID ties. Selection uses source vectors and existing owners only. Missing groups or invalid paths are not replaced. Freeze before new path outcomes.',
            path='Exact original endpoints; interior normalized float64 linear interpolation, cast to float32. Use the unchanged 65k root lookup and fixed depth-6 router. Find first forward left/right adjacency on 33 uniform grid nodes; otherwise unresolved. Bisect at most 24 times, record steps0/4/8/12/16/20/24 plus finite-precision/detour stops. No search beyond the selected path.',
            models='Existing native16/262k 3D teacher, H25 baseline, H37 depth and H39 piecewise. Exact existing weights, normalization, root and routing. No fitting, new source graph, dataset, embedding or semantic target.',
            controls='Original endpoint roots and all four maps must exactly match retained arrays. Reverse, singleton and duplicate requests must match outputs and neighbor identities. Each bracket stays inside one parent and on the chosen sibling pair. At each bracket midpoint, also force the two learned H39 heads on exactly the same input to isolate function mismatch.',
            measurements='Retain finite input/root/output gaps, per-parent normalized RMS gaps, both root/local anchor neighbor identities and overlap, all grid owners and bracket widths, actual input vectors and same-point forced-head gaps. Report all paths and missing/failed scope; descriptive fixed-path quantiles only.',
            identifiability='Synthetic interpolations can leave the data manifold. Finite float32 probes cannot prove mathematical continuity or a zero-distance limit. No semantic quality, universal transfer, real navigation frequency or cross-parent coordinate comparison is inferred.',
            uncertainty='No IID confidence interval: paths can share queries or families and were selected for boundary reachability. Exposed development roles only, no confirmation/reserve or seed/draw replication.',
            independence='Independent of H43 loss quality. Full resource admission uses actual closed receipts plus every unfinished reservation; unrelated failures do not scientifically block it.',
            stopping='60s CPU qualification; per dataset90s CPU endpoint selection,600s GPU path evaluation,120s CPU summary. No retries under this identity or automatic endpoint replacements. Numerical cutoff remains hour35, closeout hour36.',
            accounting='All source/PCA I/O, 262k support materialization, root/teacher/model prediction, qualification, failed attempts and analysis charged. Existing fits/teacher data inherited and separately linked. No full reference population reconstructed or retained.',
            validity='Prospective endpoint, path, routing and request invariants; real endpoint parity before synthetic outcomes.',
            mechanism='Finite seam behavior and explicit learned head mismatch.',utility='Diagnostic only; original source-quality/movement/cost profiles remain authoritative.',promotion='Not assessed'))
        for d in jobs:
            args=[d['action']]+([] if d['dataset']=='shared' else [d['dataset']])
            j=spec(d['id'],MODULE+'.chart_boundary_paths',args,threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],fit=False,outputs=d['outputs'],card='U6',experiment=study.EXPERIMENT,registration=study.REG,sources=paths)
            j['research_phase']='larger_followup';j['priority']=16 if d['gpu'] else 10
            enqueue(j,[dict(path=str(study.ENROLLED),status='complete'),*d['dependencies']])
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[d['id'] for d in jobs],forecast=f,created_utc=now()))
    print(json.dumps(dict(registration=bind(study.REG),forecast=f),indent=2))


if __name__=='__main__':
    globals()[sys.argv[1]]()
