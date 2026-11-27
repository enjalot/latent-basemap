"""Apply the qualified UMAP placement/scoring pipeline to work controls."""
from .common import *
from .jobs import enqueue,spec
from . import umap_work_fit as training,umap_evaluation as parent
from . import umap_placement_schema as schema,umap_insertion_buffer as buffer
import types
import sys
import numpy as np

REG=ROOT/'registrations/umap-work-evaluation-v1.json'
QUAL=ROOT/'reports/umap-work-evaluation-admission-v1.json'
REPORT=ROOT/'reports/umap-work-evaluation-v1.json'
BASE=ROOT/'scores/umap-work-v1'
PLACE=ROOT/'placements/umap-work-v1'


def context(key):
    r=read(REG);assert r['source']==bind(__file__)
    for b in r['producers']:checked(b)
    checked(r['training']);checked(r['parent_evaluation'])
    return r,next(c for c in r['conditions'] if c['id']==key)


def publish(path,value):
    immutable(path,dict(value,work_evaluation_adapter=bind(REG)))


def placement_routine():
    original=schema.build()[0]
    return types.FunctionType(original.__code__,dict(original.__globals__,
        context=context,REG=REG,QUAL=QUAL,PLACE=PLACE,load=buffer.load,immutable=publish))


def scoring_routine():
    return types.FunctionType(parent.score.__code__,dict(parent.__dict__,
        context=context,REG=REG,BASE=BASE,immutable=publish))


def register():
    science=read(training.REG);old=read(parent.REG);conditions=[]
    for c in science['cells']:
        conditions.append(dict(c,kind='new4m',bindings=[],projection=str(PLACE/c['id']/'receipt.json'),
            panels=parent.PANELS+[('reinsert','heldout'),('reinsert','fitted')]))
    immutable(REG,dict(status='registered',source=bind(__file__),training=bind(training.REG),
        parent_evaluation=bind(parent.REG),conditions=conditions,datasets=old['datasets'],insertion=old['insertion'],
        producers=[bind(m.__file__) for m in [training,parent,schema,buffer,parent.map_score,parent.umap_fit]],
        placement_schema_adaptation=schema.build()[1],
        adapter_scope='Identical qualified placement and score function code objects; rebind only condition lookup, output directories, registration IDs, private writable coordinate loader and receipt publication. Existing independent-request witnesses, source identity validation, exact scalar ranks and source-excess metrics remain mandatory.',
        contrasts=['full200 minus101-epoch common-schedule prefix at4M',
            '101-epoch common-schedule prefix minus completed101-epoch short schedule at4M',
            'completed101-epoch4M short schedule minus historical200-epoch2M: nearly matched total event work'],
        inference='Six B15 contrasts across two datasets,10000 paired development-family draws with95% and99.16666666666667% intervals; other budgets and fitted/conditional-reinsertion panels descriptive.',
        limitations=read(training.work.REG)['limitations'],registered_utc=now()))
    assert placement_routine().__code__ is schema.build()[0].__code__ or placement_routine().__code__.co_code==schema.build()[0].__code__.co_code
    assert scoring_routine().__code__ is parent.score.__code__
    immutable(QUAL,dict(status='passed',registration=bind(REG),source=bind(__file__),
        inherited_insertion_qualification=bind(parent.QUAL),inherited_schema=bind(schema.REG),
        inherited_buffer=bind(buffer.REG),numerical_functions_unchanged=True,
        scope='Adapter admission, not a new-map numerical result. Every new geometry must pass the inherited batch/single/reverse and full-reference rank witnesses at execution.'))
    for c in conditions:
        enqueue(spec('umap-work-place-'+c['id'],MODULE+'.umap_work_evaluation',['place',c['id']],
            threads=4,memory=6,seconds=1800,disk=.03,python=parent.UMAP_PYTHON,outputs=[c['projection']]),
            dependencies=[{**bind(REG),'status':'registered'},dict(path=c['fit'],status='complete')])
        for query,panel in c['panels']:
            control=old['datasets'][c['dataset']]['short']+'-n4m-control'
            enqueue(spec('umap-work-score-'+c['id']+'-'+query+'-'+panel,MODULE+'.umap_work_evaluation',['score',c['id'],query,panel],
                threads=2,memory=8,seconds=1200,disk=.05,outputs=[BASE/c['id']/query/panel/'summary.json']),
                dependencies=[{**bind(REG),'status':'registered'},dict(path=c['projection'],status='complete'),
                    dict(path=str(parent.BASE/control/('dev' if query=='dev' else 'train')/panel/'summary.json'),status='complete')])
    deps=[dict(path=str(BASE/c['id']/q/p/'summary.json'),status='complete') for c in conditions for q,p in c['panels']]
    deps.append(dict(path=str(parent.REPORT),status='complete'))
    enqueue(spec('umap-work-evaluation-report-v1',MODULE+'.umap_work_evaluation',['report'],threads=2,memory=4,
        seconds=600,disk=.01,outputs=[REPORT]),dependencies=deps)
    print('Queued UMAP work-control placement, all panels and six primary contrasts',flush=True)


def place(key):
    context(key);assert read(QUAL)['status']=='passed';placement_routine()(key)


def score(key,query,panel):
    context(key);scoring_routine()(key,query,panel)


def report():
    r=read(REG);assert r['source']==bind(__file__);records=[];values={};contrasts={}
    for c in r['conditions']:
        for query,panel in c['panels']:
            path=BASE/c['id']/query/panel/'summary.json';d=read(path)
            assert d['status']=='complete' and d['registration']==bind(REG)
            values[(c['id'],query,panel)]=parent.load(d['arrays']['recall'])
            records.append(dict(condition=c['id'],treatment=c['treatment'],query=query,panel=panel,
                score=bind(path),recall=d['means'],inverse=d['inverse_summary'],source_distance_excess=d['source_distance_excess']))
    for dataset,metadata in r['datasets'].items():
        cells={c['treatment']:c for c in r['conditions'] if c['dataset']==dataset}
        prefix=cells['prefix']['id'];short=cells['short']['id'];baseline=cells['prefix']['baseline']['id']
        full=read(parent.BASE/baseline/'dev/heldout/summary.json')
        small=read(parent.BASE/(metadata['short']+'-n2m-historical')/'dev/heldout/summary.json')
        p=values[(prefix,'dev','heldout')];s=values[(short,'dev','heldout')]
        deltas=dict(continuation=parent.load(full['arrays']['recall'])-p,
            schedule_bundle=p-s,nearly_matched_work_support=s-parent.load(small['arrays']['recall']))
        groups=parent.load(metadata['groups']);_,inverse=np.unique(groups,return_inverse=True);n=int(inverse.max())+1
        matrix=np.concatenate(list(deltas.values()),axis=1);sums=np.zeros((n,matrix.shape[1]));np.add.at(sums,inverse,matrix)
        counts=np.bincount(inverse);rng=np.random.default_rng(20261026);draws=[]
        for _ in range(10000):
            selection=rng.integers(0,n,n);draws.append(sums[selection].sum(0)/counts[selection].sum())
        draws=np.asarray(draws)
        for i,(name,delta) in enumerate(deltas.items()):
            samples=draws[:,i*6:(i+1)*6]
            contrasts[dataset+'-'+name]=dict(mean=delta.mean(0).tolist(),
                ci95=np.quantile(samples,[.025,.975],axis=0).tolist(),
                ci_bonferroni_six=np.quantile(samples,[.05/12,1-.05/12],axis=0).tolist(),
                families=n,resamples=10000,seed=20261026)
    immutable(REPORT,dict(status='complete',registration=bind(REG),cells=records,contrasts=contrasts,
        event_plan=bind(training.work.PLAN),inference=r['inference'],limitations=r['limitations'],completed_utc=now()))
    print('UMAP work and schedule contrasts complete',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
