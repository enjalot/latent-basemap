"""Freeze and admit a bounded CPU-only static-map arrival-index diagnostic."""
from .common import *
from . import window_index_updates as study, chart_capacity_work_register as budgets
from .scheduler_v3 import admission_lock
from .jobs import spec, enqueue
import ast
import sys


def draft():
    parent_path = ROOT/'registrations/hierarchy-strong-window-lookup-v1.json'
    parent = read(parent_path)
    retirement_path = ROOT/'retentions/closed-finer-support-v1/complete.json'
    retirement = read(retirement_path)
    inputs = {}
    for ds, old in parent['inputs'].items():
        entry = [x for x in retirement['retired_artifacts'] if ds in x['original']['path']]
        assert len(entry) == 1 and entry[0]['original'] == old['fine64_arrays']
        inputs[ds] = dict(roles=old['roles'], state=old['fine_state'],
            coarse16=old['coarse16_arrays'], coarse_retention=old['coarse_retention'],
            fine64=entry[0]['retained_exact_prefix_and_queries'], fine_retention=bind(retirement_path),
            old_lookup=bind(ROOT/'hierarchy'/ds/'strong-window-lookup-v1/lookup.json'))
        for b in inputs[ds].values(): checked(b)
    paths = list(dict.fromkeys([__file__,study.__file__,study.kernel.__file__,budgets.__file__,
        *[b['path'] for b in parent['sources']]]))
    for p in paths: ast.parse(Path(p).read_text())
    stages = [dict(id='76-window-index-updates-00-qualify',action='qualify',dataset='shared',
        seconds=120,threads=2,memory=4,disk=.003,gpu=False,fit=False,outputs=[str(study.QUAL)])]
    stages += [dict(id='76-window-index-updates-01-run-'+ds,action='run',dataset=ds,
        seconds=900,threads=2,memory=8,disk=.006,gpu=False,fit=False,
        outputs=[str(study.directory(ds)/'updates.json')]) for ds in inputs]
    return inputs,paths,stages


def inspect():
    inputs,paths,stages = draft(); f = budgets.forecast(stages)
    print(json.dumps(dict(sources=len(paths),forecast=f,admission_failures=budgets.failures(f)),indent=2))


def register():
    assert not study.REG.exists(); inputs,paths,stages = draft()
    review = ROOT/'audits/window-index-updates-prospective-review-v1.json'
    assert read(review)['status'] == 'passed'
    assert read(review)['sources'] == [bind(p) for p in paths]
    with admission_lock(ROOT):
        f = budgets.forecast(stages); assert not budgets.failures(f),budgets.failures(f)
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],inputs=inputs,
            parent=bind(ROOT/'registrations/hierarchy-strong-window-lookup-v1.json'),prospective_review=bind(review),
            stages=stages,forecasts=f,
            question='Can new, already placed points enter a persistent assigned-window index cheaply while preserving exact map-space ordering, own-ID exclusion and every old coordinate?',
            hypothesis='A bounded per-window arrival buffer can avoid rebuilding1M static coordinate indices for small updates. Query overhead should depend on arrivals per window. This is an implementation/cost hypothesis, not a new layout-quality claim.',
            roles='Both existing datasets, native3D16/64 frozen charts, exact retained first1M clean references. The1024 existing calibration positions4096:5120 split prospectively: first512 are cumulative arrivals, remaining512 are disjoint lookups. All1024families distinct, allqueryIDs disjoint frombase. Existingfirstreferenceperowner andfirstarrivedpointperrepresentedowner are numerical witnesses, not new scientific outcomes. No source-neighbor search, embedding read, layout fitting, newdata, confirmation, seed/draw replication or reserve access.',
            cells=dict(windows=[16,64],base_rows=1000000,arrival_snapshots=list(study.SNAPSHOTS),
                strategies=['immutable_base_plus_exact_buffer','full_static_rebuild'],budgets=list(study.BUDGETS),
                query_batches=list(study.BATCHES),dimensions=3),
            algorithm='Base WindowIndex is unchanged. Fetch its topK+1 under FP64distance/stableIDties, remove the query ID, keepK. Merge thoseK with every same-owner nonself buffered row using the same explicit distances/stableIDs. UniqueIDappend validates againstsortedbaseIDs andbufferIDs; atmost512arrivals. Fullrebuild is an independent exact static comparator onbase+arrivals. A complete dense eligible-window oracle qualifiesboth.',
            geometry='Allarrivalcoordinates alreadycomputed bythefrozen native3D insertion function and retainedexactly. Existing coordinates/IDs/owners andqueryarrays musthash-identical before/after. Indexupdates do notchange a chart or overview. Prediction time is outsideappend time and remainsseparatelymeasured inH24/H36.',
            qualification='Random/duplicate/alltied/nearULP3Dfixtures,4/16owners,baseandarrivedclickedpoints plusdisjointIDs atK1/15/64. Exactdense/static/buffered results, ownIDabsence, singleton/reorder/duplicate requests, reversearrivalorder stableIDequality andduplicateappendrejection withoutmutation. Realcells: everyexistingowner plusrepresentedarrivalowners qualifiedat15/250/2000 beforetiming; pairedtimedstrategy outputhashes mustequal for everybatch.',
            evaluation='Fivecumulativearrival snapshots0/1/32/256/512. Measurebasebuild, boundedbufferappend, comparatorconcatenation, fullrebuild, denseoracles separately. Threealternatingorderedsharedhost observations perstrategy atB15/250/2000 and1/32/512lookups; recordcandidatecounts, returnedarrivalcounts, alloutputhashes, ownercounts, payloads andcumulativeprocessRSS. No latencyCI/tail/causalhardwareclaim.',
            stopping='120sCPU2qualification;900sCPU2perdataset. Require120sremainingbeforecell,90sbeforesnapshot. FirstbufferedB2000batch512pilot forecasts3*pilot*53remainingtimings+20; mustfitremaining900s, pilotcounts. Missingqualification/costlimit preservesunresolved/partialcells, no automaticretry or thresholdchange. Independentof H37teacher/lossoutcomes.',
            accounting='NoGPU. Chargeallidentityhashing/loading/construction/oracles/timing/failures. Existingmap/sourceplacement andstaticqualifications are inheritedreferences, not newspending. Fullproposedroster plusallunfinishedfullreservations,actualallocateddisk andcloseoutreserve checkedbeforeenrollment.',
            validity='Numerical/identityqualification required. Failure is not an algorithm-family rejection.',
            mechanism='Separates fixedgeometry maintenance from coordinate placement and largeimmutablebase indexing.',
            utility='A measured exact small-batch arrival contract, with append/query/rebuild tradeoff; no binary usefulness gate.',
            limits='One1Mbase,512arrivalceiling,existingcalibrationdistribution,twoembeddingdatasets. Nofull69.7Mupdate, source-semanticqualitychange, sustainedarrivalstream, deletion/replacement, concurrentrequests, persistedupdateprotocol, consolidationthreshold, encoding/render/network orproductionlatencytails.',
            promotion='Not assessed'))
        for d in stages:
            args=[d['action']]+([] if d['dataset']=='shared' else [d['dataset']])
            j=spec(d['id'],MODULE+'.window_index_updates',args,threads=d['threads'],memory=d['memory'],
                seconds=d['seconds'],disk=d['disk'],outputs=d['outputs'],card='U7',experiment=study.EXPERIMENT,
                registration=study.REG,sources=paths,category='diagnostic')
            j['research_phase']='larger_followup';j['priority']=30
            deps=[dict(path=str(study.ENROLLED),status='complete')]
            if d['action']=='run':deps.append(dict(path=str(ROOT/'jobs'/stages[0]['id']/'receipt.json')))
            enqueue(j,deps)
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),stages=[d['id'] for d in stages],forecasts=f,created_utc=now()))
    print(json.dumps(dict(registration=bind(study.REG),forecast=f),indent=2))


if __name__=='__main__':
    globals()[sys.argv[1]]()
