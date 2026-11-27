"""Register one CPU repair of H30 family labels; no coordinate replay."""
from .common import *
from . import cross_parent_seams_execution_v2 as study, cross_parent_seams_evaluate_v2 as evaluation
from . import chart_capacity_work_register as budgets
from .jobs import spec, enqueue
from .scheduler_v3 import admission_lock
import sys


def draft():
    original = study.science.registry()
    reuse = {}
    for ds in original['inputs']:
        out = study.science.directory(ds)
        reuse[ds] = {k:bind(out/v) for k,v in [('projection','projection.json'),('original_analysis','seams.json')]}
        assert read(checked(reuse[ds]['original_analysis']))['scientific_status']=='complete'
    paths = list(dict.fromkeys([__file__, study.__file__, evaluation.__file__, *[b['path'] for b in original['sources']]]))
    jobs = [dict(id='72-cross-parent-family-00-qualify-shared', action='qualify', dataset='shared',
        seconds=60, threads=2, memory=3, disk=.001, gpu=False, fit=False, outputs=[str(study.QUAL)])]
    for ds in original['inputs']:
        jobs.append(dict(id='72-cross-parent-family-01-analyze-'+ds, action='analyze', dataset=ds,
            seconds=240, threads=2, memory=3, disk=.006, gpu=False, fit=False,
            outputs=[str(study.directory(ds)/'seams.json')]))
    return original, reuse, paths, jobs


def register():
    assert not study.REG.exists()
    original, reuse, paths, jobs = draft()
    review = ROOT/'audits/cross-parent-family-prospective-review-v2.json'
    assert read(review)['status']=='passed' and read(review)['sources']==[bind(p) for p in paths]
    with admission_lock(ROOT):
        f = budgets.forecast(jobs)
        assert not budgets.failures(f), budgets.failures(f)
        immutable(study.REG, dict(status='registered', experiment_id=study.EXPERIMENT, created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'), scientific_registration=bind(study.science.REG),
            sources=[bind(p) for p in paths], inputs=original['inputs'], reuse_inputs=reuse,
            prospective_review=bind(review), stages=jobs, forecasts=f,
            diagnosis='H30projection retained the full5120family vector alongside1024selected query IDs/coordinates andselected_positions. Analysis indexed itsfirst1024family labels instead of the selectedpositions. Everyoriginal andcorrected evaluationfamily isdistinct, so pointmeasurements/means/tails andresamplingunitcounts areunchanged; deterministic bootstrap ordering requires correction.',
            change='Select saved family labels with the alreadyfrozen selected_positions and assert equality to the rolemanifest at exactly the selected queryIDs. Use a separate output namespace. Require every nonfamily perquery array to equal the original byte-for-byte; recompute same2000familybootstrap formula/seed oncorrectlabels.',
            unchanged='Every projection, geometry/frame, query/reference role, adjacencychoice, eligibility, measurementformula, cohort, utilityscope, numericaltolerance andscientificclaim scope. No GPUwork, fit, newcoordinates, targetconstruction, freshdraw, confirmation or replication.',
            qualification='Actualsavedfullfamily vector equals originalrolemanifest; selectedpositions andqueryIDs exact; botholdprefix andcorrectselectedfamilies have1024distinct labels. No assertion bypass or interval selection.',
            costs='One60sCPUmetadataqualification andtwo240sCPUanalyses,2threads; originalcharges/evidence remain. One boundedrepair; anynewfailure remainsunresolved withoutunchangedretry.',
            stopping='All3stages forecast before admission using actualplus allpendingfullbounds andoriginalnumericalcutoff; no campaignextension. Oldintervals are superseded explicitly, pointestimatesretained.',
            promotion='Not assessed'))
        for d in jobs:
            args=[d['action']]+([] if d['dataset']=='shared' else [d['dataset']])
            j=spec(d['id'], MODULE+'.cross_parent_seams_execution_v2', args, threads=2, memory=3,
                seconds=d['seconds'], disk=d['disk'], outputs=d['outputs'], card='U8',
                experiment=study.EXPERIMENT, registration=study.REG, sources=paths, category='diagnostic')
            j['research_phase']='larger_followup'
            deps=[dict(path=str(study.ENROLLED),status='complete')]
            if d['action']=='analyze':deps.append(dict(path=str(ROOT/'jobs/72-cross-parent-family-00-qualify-shared/receipt.json')))
            enqueue(j,deps)
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[d['id'] for d in jobs],forecasts=f,created_utc=now()))
    immutable(ROOT/'accounting/cross-parent-family-preparation-v2.json',dict(card='U8',category='preparation',
        cpu_seconds=60.,gpu_stage_seconds=0.,scope='Family-index diagnosis and source-equivalence review, including one failed static generation assertion before file creation; no numerical outcome from that attempt.',created_utc=now()))
    print(json.dumps(dict(registration=bind(study.REG),forecast=f),indent=2))


if __name__=='__main__':
    globals()[sys.argv[1]]()
