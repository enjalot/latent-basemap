"""Freeze the memory/cost tradeoff of resident immutable lookup state."""
from .common import *
from . import resident_windows as study,chart_capacity_work_register as budgets
from .scheduler_v3 import admission_lock
from .jobs import spec,enqueue
import ast
import sys


def stages():
    jobs=[]
    def add(action,ds,seconds,memory,disk,output,deps=()):
        name=f'89-resident-windows-{action}-{ds}'
        jobs.append(dict(id=name,action=action,dataset=ds,seconds=seconds,threads=4,memory=memory,disk=disk,gpu=True,fit=False,outputs=[str(output)],dependencies=[dict(path=str(p)) for p in deps]))
        return ROOT/'jobs'/name/'receipt.json'
    q=add('qualify','shared',180,4,.001,study.QUAL)
    for ds in ('openalex','monet'):
        out=study.directory(ds);p=add('verify',ds,1500,16,.003,out/'verification.json',[q])
        add('performance',ds,240,16,.003,out/'performance.json',[p])
    return jobs


def draft():
    p=study.parent.registry();inputs={}
    for ds,inp in p['inputs'].items():
        inputs[ds]=dict(inp,tapered_projection=bind(study.parent.directory(ds)/'projection.json'))
        assert read(study.parent.directory(ds)/'projection-attempt.json')['scientific_status']=='complete'
        checked(read(checked(inputs[ds]['tapered_projection']))['arrays'])
    paths=list(dict.fromkeys([__file__,study.__file__,budgets.__file__,*[b['path'] for b in p['sources']]]))
    for path in paths:ast.parse(Path(path).read_text())
    return p,inputs,paths,stages()


def inspect():
    p,inputs,paths,jobs=draft();f=budgets.forecast(jobs)
    print(json.dumps(dict(sources=len(paths),stages=len(jobs),forecast=f,failures=budgets.failures(f)),indent=2))


def register():
    assert not study.REG.exists();p,inputs,paths,jobs=draft();review=ROOT/'audits/resident-windows-prospective-review-v1.json'
    assert read(review)['status']=='passed' and read(review)['sources']==[bind(path) for path in paths]
    with admission_lock(ROOT):
        f=budgets.forecast(jobs);assert not budgets.failures(f),budgets.failures(f)
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),
            sources=[bind(path) for path in paths],inputs=inputs,kernel=p['kernel'],stages=jobs,forecasts=f,prospective_review=bind(review),parent=bind(study.parent.REG),
            hypothesis='Repeated source-anchor ID sorting, GPU upload and norm calculation may dominate small window-arrival requests. Retaining frozen lookup state may exchange resident GPU memory and cold preparation for lower warm insertion cost, with exactly unchanged maps.',
            arms='Uncached qualified lookup; resident65k root only; resident root plus all16/64 native-owner source pools. Sorted FP32source rows, stableIDs, norms and owner-row maps are frozen once. Same256-query padded CUDA distance/tie operators and native placement. No approximate index, model training, changed graph or geometry.',
            scope='Both datasets and original16/64 native262k-support maps. Timing uses the original root version, so this is useful independently of the experimental taper. Compatibility also verifies H48tapered maps. Both layouts/all caches remain resident during this prototype including uncached controls; report minimal tensor payload separately from measured peak process/RSS/VRAM.',
            qualification='Random, duplicate-group and all-tied nonzero768Dfixtures, clicked-point self exclusion and stable cutoff/interior ties. Exact nearestIDs/distances versus original kernel; singleton/reverse/duplicate equality. Frozen ASTreview requires identical query-loop operators. Qualified lease required for all CUDA work.',
            identity='Every5120existing query and1Mclean reference in both root versions and both16/64maps: resident-root and all-resident outputs/owners must match retained canonical coordinates bitwise. Original queries independently execute uncached control. Singleton/reverse/duplicate checks precede performance. No new coordinate cache is persisted.',
            cost_gate='Perdataset1500s verification. Fixed20k batches at physical-order offsets0,480000,980000 time allfour resident-mode/root-version requests plus exact output checks. Bound=4*slowest four-request seconds/20000*(1M+5120)+2*max(inheritedH48same1MsourceIO,slowest bulkIO/20000*1M)+120; must fit remaining original1500s. No best timing, batch tuning or gate retry.',
            performance='After successful complete identity proof, separate240s GPU stage per dataset reconstructs state and times original root maps. Cold all-resident16 first point includes module entry/setup. Warm1/32/256/1024rows, each16/64view, three orders: uncached/root/all;all/root/uncached;root/uncached/all. Whole source/PCA/root/routing/native placement and component costs, cache build/payload and peak memory. Every timed coordinate matches exact old output.',
            timing_limits='Three predeclared shared-host observations are descriptive, not production tails or an isolated causal ratio. Source-query fixtures are existing calibration rows; source encoding, coordinate-index lookup/update, rendering and network are excluded. Input-identity witness vectors are loaded outside timed loops; all modes share the same timed request wrapper.',
            quality='No new scientific quality score or gate. Complete coordinate identity inherits exact original profiles for the verified population. No extrapolation to full-corpus cache quality or untested hardware. Request timing repetitions are not fit/draw replication.',
            stopping='One180s GPU qualification, two1500s full verification stages and two240s performance stages. Failed qualification/identity/cost marks dependent cost evidence unresolved, with all attempts charged. Dataset cells are independent. Full1.044444GPU-stage-hour reservation must fit the existing24h ceiling and numerical cutoff; no automatic extension.',
            uncertainty='Same existing inputs, roles, fits and exposed/calibration populations. No confirmation, sealed reserve, new data or embeddings. Cold/warm/memory tradeoff does not establish semantic universality.',promotion='Not assessed'))
        for d in jobs:
            args=[d['action']]+([] if d['dataset']=='shared' else [d['dataset']])
            j=spec(d['id'],MODULE+'.resident_windows',args,threads=4,memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=True,fit=False,
                outputs=d['outputs'],card='U7',experiment=study.EXPERIMENT,registration=study.REG,sources=paths,category='diagnostic')
            j['research_phase']='larger_followup';j['priority']=12 if d['action']!='performance' else 25
            enqueue(j,[dict(path=str(study.ENROLLED),status='complete'),*d['dependencies']])
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[d['id'] for d in jobs],forecast=f,created_utc=now()))
    print(json.dumps(dict(registration=bind(study.REG),forecast=f),indent=2))


if __name__=='__main__':globals()[sys.argv[1]]()
