"""Prospective root-precision/cutoff mechanism continuation after H44."""
from .common import *
from . import root_cutoff_diagnostic as study
from . import chart_capacity_work_register as budgets
from .scheduler_v3 import admission_lock
from .jobs import spec,enqueue
import ast
import sys


def stages():
    result=[]
    def add(step,action,ds='shared',seconds=120,threads=2,memory=4,disk=.001,output=None,deps=()):
        name=f'84-root-cutoff-{step:02d}-{action}-{ds}'
        result.append(dict(id=name,action=action,dataset=ds,seconds=seconds,threads=threads,memory=memory,disk=disk,gpu=False,fit=False,outputs=[str(output)],dependencies=[dict(path=str(p)) for p in deps]))
        return ROOT/'jobs'/name/'receipt.json'
    q=add(0,'qualify',output=study.QUAL)
    for ds in ('openalex','monet'):
        out=study.directory(ds)
        run=add(1,'run',ds,seconds=1200,threads=4,memory=12,disk=.005,output=out/'diagnostic.json',deps=[q])
        add(2,'analyze',ds,seconds=120,memory=4,disk=.002,output=out/'analysis.json',deps=[run])
    return result


def draft():
    p=read(study.paths.REG);inputs={}
    for ds in ('openalex','monet'):
        inputs[ds]=dict(old_paths=bind(study.paths.directory(ds)/'paths.json'),support_prepare=p['inputs'][ds]['support_prepare'],
            fine_state=p['fine_states'][ds],source_roles=p['source_roles'][ds])
        for b in inputs[ds].values():checked(b)
    paths=list(dict.fromkeys([__file__,study.__file__,budgets.__file__,*[b['path'] for b in p['sources']]]))
    for path in paths:ast.parse(Path(path).read_text())
    return inputs,paths,stages()


def inspect():
    inputs,paths,jobs=draft();f=budgets.forecast(jobs)
    print(json.dumps(dict(sources=len(paths),stages=len(jobs),forecast=f,failures=budgets.failures(f)),indent=2))


def register():
    assert not study.REG.exists();inputs,paths,jobs=draft();review=ROOT/'audits/root-cutoff-diagnostic-prospective-review-v1.json'
    assert read(review)['status']=='passed' and read(review)['sources']==[bind(p) for p in paths]
    with admission_lock(ROOT):
        f=budgets.forecast(jobs);assert not budgets.failures(f),budgets.failures(f)
        assert f['prospective_storage_with_all_reservations_and_closeout_gib']+.010<6
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],inputs=inputs,stages=jobs,forecasts=f,prospective_review=bind(review),
            trigger='H44 established finite internal head jumps, but its final root gaps also remain substantial while root-neighbor membership often changes. Native local neighbors do not change. Diagnose overview precision and interpolation separately.',
            hypotheses=['Float32 source-distance arithmetic may shift the routing transition detected by the original finite paths.','The exponential interpolation gives the15th neighbor nonzero weight; replacing that neighbor can cause a finite root jump even in float64 arithmetic.'],
            roles='Exact original H44 endpoint roster and completed brackets from the same exposed development queries. No endpoint replacements, new semantic samples, confirmation, reserve or seed/draw replication.',
            precision_control='Use the original stored float32 source vectors with fixed per-query float64 cosine reductions and stable source-ID order over the same65536 root support. Preserve original interpolation/float32 output and fixed router. Verify original endpoints still have the selected sibling owners; otherwise that pair is unresolved. Repeat only the prospectively bounded33-node grid and24 bisections to locate the changed arithmetic threshold.',
            kernel_control='At identical float64 nearest15 identities/distances in each original-kernel bracket, subtract the15th exponential weight before renormalizing. This zeros the cutoff contribution. Keep original max(distance15-distance1,1e-6) width. If all weights vanish, use explicit uniform fallback and report it. No parameter sweep.',
            comparisons='Evaluate both kernels at the old FP32 final brackets and at new FP64 original-kernel brackets. Retain neighbor14/15 overlap,15th/16th distance gap, cutoff weights, root coordinates and routing changes. Taper is not separately re-bisected or presented as a validated replacement map.',
            validity='Random/duplicate/all-tied cosine fixtures, stable IDs, exact reverse/singleton/reference-permutation behavior, independent float64 distance agreement, original interpolation parity, analytical cutoff-exchange and explicit tied fallback fixtures.',
            identifiability='A precision-induced threshold shift is not evidence that precision eliminates seams. A fixed-neighbor kernel ablation isolates cutoff weight, but changes map coordinates and routing; it does not retain old-map identity or solve learned head mismatch. Finite synthetic probes do not establish continuity or natural frequency.',
            evaluation='Complete finite traces and descriptive path quantiles, with original FP32 findings untouched. No source-neighbor recovery or full-population result, new scientific gate, utility or promotion claim.',
            stopping='120s CPU qualification,1200s CPU run and120s CPU analysis per dataset. Whole inherited source/PCA materialization and failed work charged. No automatic continuation or retry. Fits/numerical/closeout cutoffs unchanged.',
            accounting='CPU-only diagnostic,0 GPU hours. Existing source, root coordinates, tree, H44 traces and model findings inherited separately. Support RAM-only; new traces below.023GiB full bound including overhead.',
            uncertainty='Descriptive selected paths, potentially shared endpoints/families. No IID, simultaneous, fit/draw, semantic or universal-transfer inference.',promotion='Not assessed'))
        for d in jobs:
            args=[d['action']]+([] if d['dataset']=='shared' else [d['dataset']])
            j=spec(d['id'],MODULE+'.root_cutoff_diagnostic',args,threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=False,fit=False,outputs=d['outputs'],card='U6',experiment=study.EXPERIMENT,registration=study.REG,sources=paths)
            j['research_phase']='larger_followup';j['priority']=18
            enqueue(j,[dict(path=str(study.ENROLLED),status='complete'),*d['dependencies']])
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[d['id'] for d in jobs],forecast=f,created_utc=now()))
    print(json.dumps(dict(registration=bind(study.REG),forecast=f),indent=2))


if __name__=='__main__':globals()[sys.argv[1]]()
