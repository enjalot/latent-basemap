"""H48: freeze a stream-batch cost hypothesis without changing the H47 map."""
from .common import *
from . import tapered_root_bulk as study, tapered_root_register as original
from . import chart_capacity_work_register as budgets
from .scheduler_v3 import admission_lock
from .jobs import spec, enqueue
import ast
import sys


def stages():
    result=[]
    for d0 in original.stages():
        d=dict(d0);d['id']=d['id'].replace('85-tapered-root-', '86-tapered-root-bulk-')
        d['outputs']=[p.replace('tapered-root-pipeline-v1','tapered-root-bulk-v1').replace('tapered-root-pipeline-qualification-v1','tapered-root-bulk-qualification-v1') for p in d['outputs']]
        d['dependencies']=[dict(path=x['path'].replace('85-tapered-root-','86-tapered-root-bulk-')) for x in d['dependencies']]
        if d['action']=='project':
            name=f"86-tapered-root-bulk-01-diagnostic-{d['dataset']}"
            result.append(dict(id=name,action='diagnostic',dataset=d['dataset'],window=None,seconds=180,threads=4,memory=16,disk=.001,gpu=True,fit=False,
                outputs=[str(study.directory(d['dataset'])/'bulk-timing.json')],dependencies=list(d['dependencies'])))
            d['dependencies'].append(dict(path=str(ROOT/'jobs'/name/'receipt.json')))
        result.append(d)
    return result


def draft():
    parent=study.old.registry()
    paths=list(dict.fromkeys([__file__,study.__file__,original.__file__,*[b['path'] for b in parent['sources']]]))
    for p in paths:ast.parse(Path(p).read_text())
    return parent,paths,stages()


def inspect():
    parent,paths,jobs=draft();f=budgets.forecast(jobs)
    print(json.dumps(dict(sources=len(paths),jobs=len(jobs),forecast=f,materialization_peak_gib=f['prospective_storage_with_all_reservations_and_closeout_gib']+.037,failures=budgets.failures(f)),indent=2))


def register():
    assert not study.REG.exists();parent,paths,jobs=draft()
    review=ROOT/'audits/tapered-root-bulk-prospective-review-v1.json'
    assert read(review)['status']=='passed' and read(review)['sources']==[bind(p) for p in paths]
    assert read(study.old.QUAL)['status']=='passed'
    for ds in parent['inputs']:
        out=study.old.directory(ds)
        assert read(out/'projection-cost.json')['status']=='resource_limited'
        assert read(out/'projection-attempt.json')['scientific_status']=='unresolved'
        assert not (out/'projection.json').exists()
    with admission_lock(ROOT):
        f=budgets.forecast(jobs);assert not budgets.failures(f),budgets.failures(f)
        assert f['prospective_storage_with_all_reservations_and_closeout_gib']+.037<6
        registration=dict(parent)
        registration.update(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),sources=[bind(p) for p in paths],stages=jobs,forecasts=f,
            prospective_review=bind(review),parent=bind(study.old.REG),inherited_pipeline_qualification=bind(study.old.QUAL),bulk_offsets=list(study.BULK_OFFSETS),
            hypothesis='H47 small requests may overpredict streaming cost because fixed per-owner GPU batch padding and setup are amortized across 20000 rows. Three fixed actual stream batches may support the unchanged 1800-second end-to-end bound; otherwise the comparison remains unresolved.',
            change='Only the prospective cost evidence changes. Same H47 root taper, FP32 nearest neighbors, source roles, native fits, routing, movement, score gates and request invariance. Not a new numerical map or a replication.',
            cost_gates='After CPU qualification, each dataset has one180s GPU diagnostic: one1024 calibration request, then20000 reference rows at offsets0,480000,980000 in stable physical-row order. Full projection forecast is4*maximum bulk compute/20000*(1M+5120)+2*max(inherited4MsourceIO/4,maximum bulk sourceIO/20000*1M)+120. It must fit the original1800s bound minus setup. No fastest timing, batch-size tuning, gate increase or unchanged retry. Every original CPU rank gate stays unchanged.',
            diagnostic_controls='Every sampled old root coordinate and unchanged-owner native coordinate must match retained canonical output exactly. Freeze IDs, physical positions, source hashes, candidate output hashes and owner counts. Full projection must reproduce all sampled candidate hashes exactly. Diagnostic computes no quality outcomes and retains no reference coordinate cache.',
            resources='Full15-stage roster: original H47 bounds plus two180s GPU diagnostics and.002GiB, total1.233333GPU-stage hours and.111GiB storage reservations including metadata. Additional.037GiB one-GPU materialization and.2GiB closeout remain protected. All failed H47 attempts and H48 diagnosis/execution charged separately.',
            stopping='No model fits. New cost hypothesis only after both original H47 cost-limited attempts closed. Each dataset remains independent; failure stops only its dependent comparison. Same1800s projection bounds, no changed quality gates, no automatic extension. Full serial roster must fit the numerical cutoff.',
            relation_to_H47='H47 is a valid execution of its original cost policy and unresolved on utility. H48 tests whether representative stream batches support a bounded execution of that exact registered map. It does not retrospectively amend H47.',
            promotion='Not assessed')
        immutable(study.REG,registration)
        for d in jobs:
            args=[d['action']]+([] if d['dataset']=='shared' else [d['dataset']])+([] if d['window'] is None else [str(d['window'])])
            j=spec(d['id'],MODULE+'.tapered_root_bulk',args,threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],fit=False,
                outputs=d['outputs'],card='U6',experiment=study.EXPERIMENT,registration=study.REG,sources=paths)
            j['research_phase']='larger_followup';j['priority']=12 if d['action'] in ('qualify','diagnostic','project') else 25
            enqueue(j,[dict(path=str(study.ENROLLED),status='complete'),*d['dependencies']])
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[d['id'] for d in jobs],forecast=f,created_utc=now()))
    print(json.dumps(dict(registration=bind(study.REG),forecast=f),indent=2))


if __name__=='__main__':globals()[sys.argv[1]]()
