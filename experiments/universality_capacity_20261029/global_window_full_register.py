"""Admit a paired comparison from complete full-population sufficient statistics."""
from .common import *
from . import global_window_full as study,chart_capacity_work_register as budgets
from .scheduler_v3 import admission_lock
from .jobs import spec,enqueue
import ast
import sys


def stages():
    return [dict(id=f'88-global-window-full-{ds}',action='run',dataset=ds,seconds=300,threads=2,memory=4,disk=.008,gpu=False,fit=False,
        outputs=[str(study.directory(ds)/'contrasts.json')]) for ds in ('openalex','monet')]


def draft():
    parents=[read(study.coarse.REG),read(study.fine.REG),read(study.global_full.REG),read(ROOT/'registrations/capacity-full-monet-stream-execution-v2.json')]
    inputs={}
    for ds,full in study.COUNTS.items():
        p=parents[0]['inputs'][ds];inputs[ds]=dict(support_prepare=p['support_prepare'],truth=p['cpu_truth'],evaluation=bind(PREV/'data'/ds/'evaluation-v1/complete.json'),
            global_full_verified=bind(ROOT/'capacity-full-corpus'/ds/('stream-execution-v2/verified.json' if ds=='monet' else 'verified.json')),
            profiles={str(n):{'global':bind(ROOT/'density-scores'/f'{ds}-A4000000-w2048-d3-s42-clean-r{n}.json'),
                'native16':bind(study.coarse.directory(ds)/f'{n}-d3-current.json'),'native64':bind(study.fine.directory(ds)/f'{n}-d3-current.json')} for n in (4000000,full)})
        for row in inputs[ds]['profiles'].values():
            for name,b in row.items():
                r=read(checked(b));assert r['status']=='complete'
                checked(r['per_query']['current'] if name=='global' else r['per_query'])
    paths=list(dict.fromkeys([__file__,study.__file__,budgets.__file__,*[b['path'] for p in parents for b in p['sources']]]))
    for path in paths:ast.parse(Path(path).read_text())
    return inputs,paths,stages()


def inspect():
    inputs,paths,jobs=draft();f=budgets.forecast(jobs)
    print(json.dumps(dict(sources=len(paths),stages=len(jobs),forecast=f,failures=budgets.failures(f)),indent=2))


def register():
    assert not study.REG.exists();inputs,paths,jobs=draft();review=ROOT/'audits/global-window-full-prospective-review-v1.json'
    assert read(review)['status']=='passed' and read(review)['sources']==[bind(p) for p in paths]
    with admission_lock(ROOT):
        f=budgets.forecast(jobs);assert not budgets.failures(f),budgets.failures(f)
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),
            sources=[bind(p) for p in paths],inputs=inputs,stages=jobs,forecasts=f,prospective_review=bind(review),
            hypothesis='Native local maps may retain tight-detail advantages as unseen population grows, while their broad-coverage cost can differ by dataset and population. H45 alone at1M cannot establish the full-population tradeoff.',
            exposure='All constituent absolute profiles and H45 results were already exposed. Before new paired intervals or interactions, fix both datasets, both4M/full populations, global width2048/4M/3D model and original16/64 native262k-support maps. No outcome-based roster selection.',
            roster='Twelve existing current-target profiles: three frozen maps times4M/full clean populations times two datasets. Full populations are6275644OpenAlex and69722800MONET. Exact existing1024query/family roster and CPUFP64 source truth. Global coordinates are canonical CPUFP32, native coordinates their qualified GPU path; H45GPU1M results are not silently used as the low-density endpoint.',
            identities='Bind original evaluation and role packs; verify query IDs/positions and family mapping independently, source target offsets/IDs/weights and full-population requested budgets. Inherit exact full-reference source-ID and old-coordinate identity receipts. Same fulltruth manifest is necessary but not sufficient: compare actual target arrays before computing contrasts.',
            analyses='Primary: full native16/global and native64/global in each dataset. Secondary: matched4M system contrasts, native64/native16 at both populations, each system current-target population response and paired system-by-population interactions. Original source/overview boundary and16overview-owner cohorts require at least30rows. Preserve exact per-query contrast arrays.',
            examples='For each full native/global pair, retain illustrative queries at largest B15 gain/loss, largest B2000 gain/loss and largest excluded source mass; stablequeryID breaks ties. Preserve repeated selections, source targetIDs/weights/cutoff, both exact rank intervals and mapTop15IDs. Fixed outcome-selected examples explain mechanisms, not prevalence or semantics; no new source labels or records.',
            gates='Same H45 exploratory usefulness guards per native/global cell: B15 lower95%CI>.005, B2000 lower>=-.005, zeroB15 upper<=.01. No new threshold for interactions, no promotion, no retrospective change. All absolute/tail/coverage/density/inverse/cost profiles remain mandatory.',
            arithmetic_limit='Native source-distance-excess diagnostic uses FP32 cosine; global uses FP64 cosine. Preserve both original absolute diagnostics with labels, but exclude this one feature from paired differences. Source target identities/weights and map-rank arithmetic are matched exactly. Do not recompute source vectors merely to erase this disclosed auxiliary difference.',
            identifiability='Native/global is a complete-system tradeoff, not equal capacity/support/compute or pure geometry. Current-target density interactions combine added competition and source-neighbor replacement. Global fullfixed1M and native fullfixed4M targets are different; no cross-system fixed-target effect or full-population pure visibility decomposition is inferred.',
            qualification='Reuse the qualified original global/native rank implementations and retained oracles. This adapter computes no ranks or map coordinates. Every profile identity and common-feature schema is asserted before paired effects; interaction arithmetic must decompose exactly within1e-12.',
            uncertainty='Existing2000-family bootstrap conditional on fixed fits and1024 exposed development queries, no simultaneous or fit/draw intervals. No replication, confirmation, sealed reserve, transfer or new data access.',
            stopping='Two independent300s CPU analysis stages, zeroGPU, no new projection/cache/fit. Any incompatible identity leaves that dataset unresolved. No gate change or unchanged automatic retry; full reserves must fit campaign limits.',promotion='Not assessed'))
        for d in jobs:
            j=spec(d['id'],MODULE+'.global_window_full',['run',d['dataset']],threads=2,memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=False,fit=False,
                outputs=d['outputs'],card='U6',experiment=study.EXPERIMENT,registration=study.REG,sources=paths,category='diagnostic')
            j['research_phase']='larger_followup';j['priority']=25
            enqueue(j,[dict(path=str(study.ENROLLED),status='complete')])
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[d['id'] for d in jobs],forecast=f,created_utc=now()))
    print(json.dumps(dict(registration=bind(study.REG),forecast=f),indent=2))


if __name__=='__main__':globals()[sys.argv[1]]()
