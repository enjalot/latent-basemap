"""Admit one changed loss-scale hypothesis after the H42 diagnosis."""
from .common import *
from . import chart_scaled_objective as study,chart_scaled_objective_performance as performance
from . import chart_capacity_work_register as budgets
from .scheduler_v3 import admission_lock
from .jobs import spec,enqueue
import ast
import math
import sys


def stages():
    result=[]
    def add(step,action,ds='shared',seconds=180,threads=2,memory=6,disk=.002,gpu=False,fit=False,output=None,deps=()):
        name=f'81-chart-scaled-{step:02d}-{action}-{ds}'
        result.append(dict(id=name,action=action,dataset=ds,seconds=seconds,threads=threads,memory=memory,disk=disk,gpu=gpu,fit=fit,outputs=[str(output)],dependencies=[dict(path=str(p)) for p in deps]))
        return ROOT/'jobs'/name/'receipt.json'
    q=add(0,'qualify',seconds=120,threads=4,memory=4,disk=.001,gpu=True,output=study.QUAL)
    for ds in ('openalex','monet'):
        out=study.directory(ds);cell=study.cell_dir(ds)
        target=add(1,'targets',ds,seconds=60,memory=2,disk=.001,output=out/'target-attempt.json',deps=[q])
        fit=add(2,'fit',ds,seconds=1200,threads=4,memory=20,disk=.042,gpu=True,fit=True,output=cell/'fit-attempt.json',deps=[target,q])
        project=add(3,'project',ds,seconds=600,threads=4,memory=12,disk=.012,gpu=True,output=out/'projection-attempt.json',deps=[fit])
        score=add(4,'score',ds,seconds=600,memory=12,disk=.002,output=cell/'score-attempt.json',deps=[project])
        add(4,'movement',ds,seconds=180,disk=.002,output=cell/'movement-attempt.json',deps=[project])
        add(5,'compare',ds,seconds=300,disk=.002,output=out/'contrasts.json',deps=[score])
        add(5,'performance',ds,seconds=300,threads=4,memory=12,disk=.002,gpu=True,output=out/'performance.json',deps=[project])
    return result


def draft():
    p=read(ROOT/'registrations/hierarchy-chart-neighbor-objective-v1.json');diagnosis=read(ROOT/'registrations/hierarchy-chart-objective-scale-v1.json')
    data={key:p[key] for key in ('inputs','source_roles','targets','baseline_fits','baseline_profiles','retained_baseline_queries','components','kernel')}
    data.update(scale_diagnostics={},coefficients={},inherited_pair_targets={},unscaled_profiles={})
    for ds in ('openalex','monet'):
        path=ROOT/'hierarchy'/ds/'chart-objective-scale-v1/diagnostic.json';v=read(path);assert v['scientific_status']=='complete';e=v['training_equal_parent_mean']
        data['scale_diagnostics'][ds]=bind(path);data['coefficients'][ds]=.1*(e['best_constant_MSE']-e['baseline_MSE'])/(e['baseline_BCE']-math.log(2.))
        assert 0<data['coefficients'][ds]<.01
        data['inherited_pair_targets'][ds]=bind(ROOT/'hierarchy'/ds/'chart-neighbor-objective-v1/pair-targets.json')
        data['unscaled_profiles'][ds]=bind(ROOT/'hierarchy'/ds/'chart-neighbor-objective-v1/neighborhood/d3-profile.json')
    for key in ('source_roles','targets','baseline_fits','baseline_profiles','retained_baseline_queries','components','inherited_pair_targets','unscaled_profiles','scale_diagnostics'):
        for b in data[key].values():checked(b)
    for inp in data['inputs'].values():
        for b in inp.values():
            if isinstance(b,dict) and set(b)=={'path','sha256'}:checked(b)
    paths=list(dict.fromkeys([__file__,study.__file__,performance.__file__,budgets.__file__,*[b['path'] for r in (p,diagnosis) for b in r['sources']]]))
    for path in paths:ast.parse(Path(path).read_text())
    return data,paths,stages()


def forecast():
    data,paths,jobs=draft();f=budgets.forecast(jobs)
    f['prospective_storage_plus_simultaneous_materialization_gib']=f['prospective_storage_with_all_reservations_and_closeout_gib']+.050
    return f


def inspect():
    data,paths,jobs=draft();f=forecast();print(json.dumps(dict(sources=len(paths),stages=len(jobs),coefficients=data['coefficients'],forecast=f,failures=budgets.failures(f)),indent=2))


def register():
    assert not study.REG.exists();data,paths,jobs=draft();review=ROOT/'audits/chart-scaled-objective-prospective-review-v1.json'
    assert read(review)['status']=='passed' and read(review)['sources']==[bind(p) for p in paths]
    retirement=ROOT/'retentions/closed-neighbor-state-v1/complete.json';assert read(retirement)['status']=='complete' and read(retirement)['both_query_and_pair_rng_retained']
    with admission_lock(ROOT):
        f=forecast();assert not budgets.failures(f),budgets.failures(f);assert f['prospective_storage_plus_simultaneous_materialization_gib']<6
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),
            sources=[bind(p) for p in paths],cells=study.CELLS,coefficient_factor=.1,**data,stages=jobs,forecasts=f,prospective_review=bind(review),completed_retirement=bind(retirement),
            trigger='H41fixed.01recipe worsenedquality andcontractedcharts. H42training-onlycontrol showsa constant beatsH25underthatloss inall16parents. Newchangedhypothesis registeredbeforethisfit; oldnegativefinding remains.',
            hypothesis='Preventingtheorderingterm frompreferringconstantoutputtoH25 maypreserveusefulgeometry whileprovidingsome localordering supervision. Ifqualitystillfails,theH41failure isnotresolvedmerelybythiscalibration. Onechangedrecipebothdatasets; no furtherlambda sweep.',
            coefficient_rule='beta=.1*(bestconstanttrainingMSE-H25trainingMSE)/(H25trainingpairBCE-log2), equalparentmeans fromcompletedH42fulltrainingbank diagnostic. Derivedonlyfromexistingtraininglabels/H25predictions; noquerymetric orH41candidatefit entersnumericformula. Data-dependentcoefficients fixedbeforeanynewupdates.',
            controls='EverythingelseH41exact: twofixedpairbanks/native64NN-derivedprobabilities/temperatures/737856labels,16x128/128function,1845296params,exactH25init/norm,queryRNG301021,pairRNG301041,256queries+positive+negative perparent/update,16384updates,Adam/cosine/clip5. Same3xinputcompute asH41; comparisonwithH25 not equalFLOP. No continuationfromH41finalmodel.',
            primary='New-minus-H25 originalusefulB15lowerCI>.005,B2000lowerCI>=-.005,zeroB15upperCI<=.01; separate allteacherpreservationB15/B250/B2000lowerCI>=-.005,zero<=.01. New-minus-H41 allcohortcontrast secondarymechanism, no newgate.',
            qualification='CloneoriginalH41 numericalqualifier atEACHactualderivedbeta, preservingcoefficient0MSEcontrol andzeroauxgradient. Model/Adam/bothRNGresumeexact,querydrawparity,NNtie/permutation,cannonicalrequest checks. Thisisnumericalqualification, notscientificreplication. Exactinheritedpairbankshashes/proxy; noNNrebuild.',
            evaluation='UnchangedH21fullquality/dense16owneroracle/movement andH37teacherfidelity/radiuscohorts/performance. Addpairednew-minus-H41sourcequalitycontrast. FulltrainingMSE/BCE/order pluscurves. Sameall6budgets/tails/zero/coverage/inverse/sourceexcess/density/collisions/ownerboundarycohorts andwholearrivalcost.',
            roles='Same1Mcleanrefs/5120pack/1024exposed densityfamilies/1024calibrationpositions. Planningrespondstoexposeddevelopmentresults; nofreshconfirmation,reserve,newdataset/embedding/sourcegraph/newrelationshipcollection orseed/drawreplication.',
            stopping='One120sGPUqualification;perdataset60sCPUexactbankreuse,1200sGPUfit,600sGPUprojection,600sCPUscore,180sCPUmovement,300sCPUcomparison,300sGPUperformance. Original4xfit/projection/score costgatesunchanged. No furthercoefficientchange orunchangedretry inthisidentity; failedorlimitedcomparison unresolved. Originalfit/numerical/deadlinecutoffs apply.',
            storage_bounds='Newprospectivebounds fromsame-shapeH41artifacts: eachcheckpoint22153237bytes, twoatomiccopies44306474plusoverhead fits.042GiB; raw1Mref+twoqueryarrays12122880bytes fits.012GiB; scores1728080rawNPZ+<76kBJSON plusheaders fit.002GiB. Comparisonfidelity/results<.002GiB evenwithaddedcontrast; bankproxy.001GiB, no newfullpairbanks. Oldboundsunchanged.',
            accounting='Allnewqualification/reuse/sourceI/O/training/evaluation/failedworkcharged. Inheritedteacherlabels/banks/fulltrainingdiagnostics andoldfits linked separately. Finalnewmodel/optimizer/bothRNG retained. Fullactual+allunfinishedreservations+.2GiBcloseout+.050simultaneousmaterialization checked; no optimisticretirement credit. Independentdatasets/CPUevaluation/GPU withinresourceenvelope.',
            identifiability='Testsoneprospectivelytraining-calibratedcoefficient versus.01 atsamepairrecipe. Doesnotidentifyoptimalcoefficient, isolategraphbankchoice, establishgenuinescale-sharing, transfer oruniversal3Dcapacity.',uncertainty='Conditionalfixedfit/exposedfamilyintervals; notfit/draw/simultaneous inference.',promotion='Not assessed'))
        for d in jobs:
            module=MODULE+'.chart_scaled_objective_performance' if d['action']=='performance' else MODULE+'.chart_scaled_objective'
            args=['run',d['dataset']] if d['action']=='performance' else ['evaluate',d['action'],d['dataset']] if d['action'] in ('score','movement') else [d['action']]+([] if d['dataset']=='shared' else [d['dataset']])
            j=spec(d['id'],module,args,threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],fit=d['fit'],outputs=d['outputs'],card='U4',experiment=study.EXPERIMENT,registration=study.REG,sources=paths)
            j['research_phase']='larger_followup';j['priority']={'qualify':8,'targets':10,'fit':14,'project':20,'performance':30}.get(d['action'],30)
            enqueue(j,[dict(path=str(study.ENROLLED),status='complete'),*d['dependencies']])
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[d['id'] for d in jobs],forecast=f,created_utc=now()))
    print(json.dumps(dict(registration=bind(study.REG),coefficients=data['coefficients'],forecast=f),indent=2))


if __name__=='__main__':globals()[sys.argv[1]]()
