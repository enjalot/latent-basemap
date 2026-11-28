"""Admit a CPU-only matched global/local portfolio comparison."""
from .common import *
from . import global_window_bridge as study
from . import chart_capacity_work_register as budgets
from .scheduler_v3 import admission_lock
from .jobs import spec,enqueue
import ast
import sys


def stages():
    result=[]
    def add(step,action,ds='shared',cell=None,seconds=120,memory=8,disk=.003,output=None,deps=()):
        name=f'83-global-window-{step:02d}-{action}-{ds}'+('' if cell is None else '-'+cell)
        result.append(dict(id=name,action=action,dataset=ds,cell=cell,seconds=seconds,threads=2,memory=memory,disk=disk,gpu=False,fit=False,outputs=[str(output)],dependencies=[dict(path=str(p)) for p in deps]))
        return ROOT/'jobs'/name/'receipt.json'
    q=add(0,'qualify',seconds=120,memory=4,disk=.001,output=study.QUAL)
    for ds in ('openalex','monet'):
        out=study.directory(ds);scores=[]
        for cell in study.CELLS:
            scores.append(add(1,'score',ds,cell,seconds=900 if cell=='global_all' else 600,memory=12,output=out/(cell+'.json'),deps=[q]))
        add(2,'compare',ds,seconds=300,memory=6,disk=.004,output=out/'contrasts.json',deps=scores)
    return result


def draft():
    p=read(study.charts.REG);inputs={}
    for ds in ('openalex','monet'):
        inp=p['inputs'][ds]
        inputs[ds]={k:inp[k] for k in ('support_prepare','root_projection','cohort_projection','truth')}
        inputs[ds].update(fine_state=p['fine_states'][ds],source_roles=p['source_roles'][ds],
            global_projection=bind(SECONDARY/'projections'/f'{ds}-A4000000-w2048-d3-s42/complete.json'),
            native_profiles=dict(native_16=bind(ROOT/'hierarchy'/ds/'local-support-v1/1000000-d3_dense.json'),
                                 native_64=bind(ROOT/'hierarchy'/ds/'finer-support-v1/1000000-dense.json')))
        for k,b in inputs[ds].items():
            if k!='native_profiles':checked(b)
        pr=read(checked(inputs[ds]['global_projection']));assert pr['status']=='complete' and pr['reference_rows']==1000000
        for b in pr['models']['650874']['coordinates'].values():checked(b)
        for b in inputs[ds]['native_profiles'].values():
            v=read(checked(b));assert v['truth_manifest']==inputs[ds]['truth'] and v['queries']==1024 and v['references']==1000000;checked(v['per_query'])
    paths=list(dict.fromkeys([__file__,study.__file__,budgets.__file__,*[b['path'] for b in p['sources']]]))
    for path in paths:ast.parse(Path(path).read_text())
    return inputs,paths,stages()


def inspect():
    inputs,paths,jobs=draft();f=budgets.forecast(jobs)
    print(json.dumps(dict(sources=len(paths),stages=len(jobs),forecast=f,failures=budgets.failures(f)),indent=2))


def register():
    assert not study.REG.exists();inputs,paths,jobs=draft();review=ROOT/'audits/global-window-bridge-prospective-review-v1.json'
    assert read(review)['status']=='passed' and read(review)['sources']==[bind(p) for p in paths]
    with admission_lock(ROOT):
        f=budgets.forecast(jobs);assert not budgets.failures(f),budgets.failures(f)
        assert f['prospective_storage_with_all_reservations_and_closeout_gib']+.014<6
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],inputs=inputs,stages=jobs,forecasts=f,prospective_review=bind(review),
            question='At the same1M unseen reference identities and exposed queries, how do the strongest existing global3D function and reusable16/64 native3D charts trade quality against boundary coverage?',
            hypothesis='Window restriction may improve ranks of retained neighbors while excluding useful source mass; native local geometry/insertion may change that tradeoff. Earlier unmatched global/local means cannot answer this paired comparison.',
            roster='Both datasets, fixed global4M/width2048/dimension3/650874-update model with retained canonical GPU-FP32 coordinates. Three new CPU evaluations: all references, original16 overview windows, original64 nested windows. Reuse exact H20/H24 native262k-support dense3D profiles only after query/family/reference/truth/eligibility identity checks.',
            primary='Native16-minus-global_all and native64-minus-global_all. Original exploration margins: useful B15 lower95%CI>.005, B2000 lower>=-.005, zero B15 upper<=.01. Coverage/excluded and missed mass always reported separately. No promotion or universal-family decision.',
            controls='For each window count, decompose native-minus-global into restricted-global-minus-global (pure visibility) plus native-minus-restricted-global (bundled geometry, support, fitting and insertion). Verify per-query additive identity. The latter is not a pure equal-capacity geometry or architecture effect.',
            quality='Original FP64 exact map ranks and native source truth. Six budgets use full declared reference population, then clip to eligibility; never rescale denominator by window. Preserve tails/zero, coverage, eligible missed and excluded mass, inverse budget, source excess, density/collisions and fixed source/overview cohorts.',
            calibration='Random/all-tied1/16/64 eligible-pool fixtures with independent exhaustive ranks; unrestricted dense equivalence. Per real cell: first256 calibration queries plus first calibration witness in each64leaf; dense all-target and top15 oracles. Cost forecast4*pilotseconds*1024/pilotrows+60 must fit remaining original900s global or600s restricted bound.',
            roles='Existing1M clean reference prefix and same1024 exposed density families within5120 dev/cal queries. Exact raw query-pack mapping is checked; no fresh outcomes, confirmation, reserve, new dataset/embedding/graph or seed/draw replication.',
            movement='Each original map keeps frozen coordinates and its original request invariants. Do not compare Euclidean displacement between unrelated frames or pretend this establishes smooth chart transitions.',
            costs='CPU-only scoring/source fetch and analysis; inherited fitting/projection/teacher costs remain separately linked. Existing cost scopes differ, so no causal speed ratio. No retired full-population cache regenerated and no new full coordinate cache.',
            stopping='120s qualification; per dataset900s unrestricted score,600s each restricted score,300s comparison. Failed or gated cells remain unresolved; other cells continue independently. No automatic retry, new model selection or full-corpus extrapolation.',
            uncertainty='Conditional2000-family intervals on fixed fits and exposed development. No simultaneous, fit/draw or transfer inference. A paired1M portfolio comparison does not certify the full population.',
            promotion='Not assessed'))
        for d in jobs:
            args=[d['action']]+([] if d['dataset']=='shared' else [d['dataset']])+([] if d['cell'] is None else [d['cell']])
            j=spec(d['id'],MODULE+'.global_window_bridge',args,threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=False,fit=False,outputs=d['outputs'],card='U6',experiment=study.EXPERIMENT,registration=study.REG,sources=paths)
            j['research_phase']='larger_followup';j['priority']=18
            enqueue(j,[dict(path=str(study.ENROLLED),status='complete'),*d['dependencies']])
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[d['id'] for d in jobs],forecast=f,created_utc=now()))
    print(json.dumps(dict(registration=bind(study.REG),forecast=f),indent=2))


if __name__=='__main__':globals()[sys.argv[1]]()
