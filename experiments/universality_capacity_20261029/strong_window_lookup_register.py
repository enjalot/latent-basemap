"""Admit H28 and durably protect its H24cache inputs from pending retirement."""
from .common import *
from . import strong_window_lookup as study, capacity_dimension, chart_capacity_work_register as budgets
from .jobs import spec, enqueue
from .scheduler_v3 import admission_lock
from .operational import contract
import resource
import sys

RETIRE_ID = '08-chart-supervision-01-retire-admit-v1'


def draft():
    parent = read(ROOT/'registrations/hierarchy-window-four-million-v1.json')
    h26 = read(ROOT/'registrations/hierarchy-window-mechanism-v1.json')
    inputs = {}
    for ds in ('openalex', 'monet'):
        out = ROOT/'hierarchy'/ds/'finer-support-v1'
        prepare = read(out/'prepare.json')
        projection = read(out/'projection.json')
        assert prepare['status'] == projection['status'] == 'complete'
        inputs[ds] = dict(fine_prepare=bind(out/'prepare.json'), fine_projection=bind(out/'projection.json'),
            roles=prepare['roles'], fine_state=prepare['state'], fine64_arrays=projection['arrays'],
            coarse_retention=h26['inputs'][ds]['coarse_retention'],
            coarse16_arrays=h26['inputs'][ds]['coarse_arrays'])
        for b in inputs[ds].values():
            checked(b)
    paths = list(dict.fromkeys([__file__, study.__file__, study.kernel.__file__,
        capacity_dimension.__file__, budgets.__file__, *[str(RUNTIME/p) for p in ('jobs.py','scheduler_v3.py','operational.py')],
        *[b['path'] for b in parent['sources']]]))
    for p in paths:
        assert Path(p).is_file()
    jobs = [dict(id='63-strong-lookup-00-qualify', action='qualify', dataset='shared', seconds=120,
        threads=2, memory=4, disk=.003, gpu=False, fit=False, outputs=[str(study.QUAL)])]
    jobs += [dict(id='63-strong-lookup-01-run-'+ds, action='run', dataset=ds, seconds=900,
        threads=2, memory=8, disk=.004, gpu=False, fit=False, outputs=[str(study.directory(ds)/'lookup.json')])
        for ds in inputs]
    return inputs, paths, jobs


def inspect():
    inputs, paths, jobs = draft()
    f = budgets.forecast(jobs)
    print(json.dumps(dict(sources=len(paths), cells=list(study.CELLS), forecast=f,
        admission_failures=budgets.failures(f)), indent=2))


def register():
    start = resource.getrusage(resource.RUSAGE_SELF)
    assert not study.REG.exists()
    inputs, paths, jobs = draft()
    with admission_lock(ROOT):
        f = budgets.forecast(jobs)
        assert not budgets.failures(f), budgets.failures(f)
        original_path = ROOT/'queue'/(RETIRE_ID+'.json')
        assert not (ROOT/'jobs'/RETIRE_ID).exists(), 'Retirement admission already launched'
        original_bytes = original_path.read_bytes()
        old = read(original_path)
        retire_spec = read(checked(old['spec']))
        assert retire_spec['id'] == RETIRE_ID and retire_spec['argv'][2:] == [MODULE+'.chart_supervision_followup', 'retire']
        assert any(not Path(d['path']).exists() for d in old['dependencies']), 'Originalconsumer closure already complete; needs successor review'
        archive = ROOT/'queue-revisions'/(RETIRE_ID+'-before-h28-v1.json')
        assert not archive.exists()
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_bytes(original_bytes)
        assert sha(archive) == sha(original_path)
        extra = [dict(path=str(ROOT/'jobs'/j['id']/'receipt.json')) for j in jobs]
        replacement = dict(old, dependencies=[*old['dependencies'],
            dict(path=str(study.ENROLLED), status='complete'), *extra])
        immutable(study.REG, dict(status='registered', experiment_id=study.EXPERIMENT,
            created_utc=now(), campaign=bind(ROOT/'operational-contract-v2.json'),
            sources=[bind(p) for p in paths], inputs=inputs, stages=jobs, forecasts=f,
            question='How expensive are exact static-coordinate lookups in the stronger dense-support16/64window maps?',
            hypothesis='Finer windows may reduce eligible candidate/index work but changed coordinate configuration and occupancy also affect costs. Index lookup may remain cheap relative to unchanged high-dimensional placement. Direction is not a gate.',
            cells=[dict(geometry=g, references=n, windows=w, dimensions=3) for g,n,w in study.CELLS],
            roles='Bothdatasets, sameH14/H24 clean referenceIDs and calibration positions4096:5120. No scientific outcome tuning, seed/draw replication, newfit, graph, embedding, data, source-neighbor evaluation or confirmation.',
            controls='ExactfrozenH20dense16 andH24dense64 coordinates.16vs64matchedat1M;64density1M→4M. Coarse4Mpayload alreadyretired, so explicitlyno matched16vs64latencyat4M. Queries/referenceIDsdisjoint; no self-exclusion.',
            qualification='Same existingWindowIndex code, new16/64owner synthetic random/duplicate/alltie/nearULP fixtures atK1/15/64, singleton/reorder/duplicate invariance. Everyrealrepresentedowner checkedagainstcomplete denseeligible-window oracle at15/250/2000 beforetiming.',
            evaluation='Separate inputSHAverification, archive/decompression, indexbuild, threeorderedwarm1/32/256/1024queries atB15/B250/B2000 andprocessRSS/payloadbytes. Coordinateshash-exactbefore/after. No latencypercentiles or causal/equalcompute claims.',
            stopping='ThreeboundedCPUstages:120squalification and900sperdataset. Per-cell newbuildrequires120sremaining;1024B2000pilot forecast3×pilot×35+60mustfitremaining900s. Pilotcounts asoneorderedobservation. Failure/costlimit unresolved, no automaticrepeat. Terminalqualification dependency permitsrun torecordunresolved ifqualificationfails.',
            cost_scope='NoGPU. Allinputhashing/loading/oracles/indexconstruction/timing charged. Entirefullroster pluspendingreservations andcloseoutforecastbeforeadmission. H24wholepointinsertionremainsseparate, encoder/PCA/routing/insertion/network/render/indexupdates excluded here.',
            uncertainty='Threeordered shared-host timing observations, not independent scientific replication, confidence intervals or production tails. Fixed1024calibration queries and fittedmaps, only1M/4M populations.',
            promotion='Not assessed',
            artifact_protection=dict(original_queue_path=str(original_path), original_queue_sha256=sha(archive),
                archived_original_queue=bind(archive), unchanged_spec=old['spec'], original_dependencies=old['dependencies'],
                added_dependencies=extra, replacement=replacement,
                reason='H28consumesH24full4Mcache. Preserveoriginalretirementadmission ID/spec/argv/bounds/scientificdesign butaddallH28terminalreceipts beforeitcanrun. This closesartifactconsumers, not a qualitygate. Archivedqueuebytespreserved; no frozen source modified. ExistingH25consumerproofthen observesH28terminal.')))
        # Replace only the unstarted dependency record, before exposing H28 jobs.
        assert original_path.read_bytes() == original_bytes and not (ROOT/'jobs'/RETIRE_ID).exists()
        write(original_path, replacement)
        for d in jobs:
            args = [d['action']] + ([] if d['dataset'] == 'shared' else [d['dataset']])
            j = spec(d['id'], MODULE+'.strong_window_lookup', args, threads=d['threads'], memory=d['memory'],
                seconds=d['seconds'], disk=d['disk'], outputs=d['outputs'], card='U8', experiment=study.EXPERIMENT,
                registration=study.REG, sources=paths, category='diagnostic')
            j['research_phase'] = 'larger_followup'
            dependencies = [dict(path=str(study.ENROLLED), status='complete')]
            if d['action'] == 'run':
                dependencies.append(dict(path=str(ROOT/'jobs'/jobs[0]['id']/'receipt.json')))
            enqueue(j, dependencies)
        immutable(study.ENROLLED, dict(status='complete', registration=bind(study.REG),
            jobs=[d['id'] for d in jobs], revised_retirement_queue=bind(original_path),
            archived_original_queue=bind(archive), forecasts=f, created_utc=now()))
    u = resource.getrusage(resource.RUSAGE_SELF)
    immutable(ROOT/'accounting/strong-window-lookup-preparation-v1.json', dict(card='U8', category='preparation',
        cpu_seconds=max(15., u.ru_utime+u.ru_stime-start.ru_utime-start.ru_stime+1), gpu_stage_seconds=0.,
        scope='Prospective metadata/source/identity review and artifact-consumer closure gate; numericalstages separately charged.', created_utc=now()))
    print(json.dumps(dict(registration=bind(study.REG), forecast=f,
        protected_retirement_queue=bind(original_path)), indent=2))


if __name__ == '__main__':
    globals()[sys.argv[1]]()
