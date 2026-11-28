"""Prospective admission of frozen learned-map population comparisons."""
from .common import *
from . import chart_population as study,chart_capacity_work_register as budgets
from .scheduler_v3 import admission_lock
from .jobs import spec,enqueue
import ast
import numpy as np
import sys


def stages():
    result=[]
    def add(step,action,ds='shared',seconds=180,threads=2,memory=4,disk=.002,gpu=False,output=None,deps=()):
        name=f'78-chart-population-{step:02d}-{action}-{ds}'
        result.append(dict(id=name,action=action,dataset=ds,seconds=seconds,threads=threads,memory=memory,disk=disk,gpu=gpu,fit=False,
            outputs=[str(output)],dependencies=[dict(path=str(p)) for p in deps]))
        return ROOT/'jobs'/name/'receipt.json'
    q=add(0,'qualify',output=study.QUAL)
    for ds in ('openalex','monet'):
        out=study.directory(ds)
        job=add(1,'run',ds,seconds=study.BOUND,threads=4,memory=20,disk=.018,gpu=True,output=out/'attempt.json',deps=[q])
        add(2,'compare',ds,seconds=300,memory=6,disk=.006,output=out/'contrasts.json',deps=[job])
    return result


def draft():
    prior_path=ROOT/'registrations/hierarchy-chart-piecewise-v1.json';p=read(prior_path)
    support=read(ROOT/'registrations/hierarchy-local-support-v1.json')
    lookup=read(ROOT/'registrations/hierarchy-full-window-lookup-v1.json')
    retentions={name:bind(ROOT/'retentions'/name/'complete.json') for name in ('closed-student-state-v1','closed-resolution-cache-v1')}
    data=dict(inputs={},fits={},one_million={},teacher_profiles={},fine_states=p['fine_states'],source_roles=p['source_roles'],retentions=retentions)
    for ds in ('openalex','monet'):
        data['inputs'][ds]={key:support['inputs'][ds][key] for key in ('current_truth','fixed_truth')}
        data['inputs'][ds].update({key:p['inputs'][ds][key] for key in ('support_prepare','root_projection','cohort_projection')})
        data['fits'][ds]=dict(baseline=p['baseline_fits'][ds],depth=bind(ROOT/'hierarchy'/ds/'chart-resolution-depth-v1/depth/fit-d3.json'),
            piecewise=bind(ROOT/'hierarchy'/ds/'chart-piecewise-v1/piecewise/fit-d3.json'))
        data['teacher_profiles'][ds]={pop:bind(ROOT/'hierarchy'/ds/'local-support-v1'/f'{pop}-d3_dense.json') for pop in ('1000000',*study.POPULATIONS)}
        data['one_million'][ds]={}
        for c,sub in [('baseline','chart-supervision-v1/broad_supervision'),('depth','chart-resolution-depth-v1/depth'),('piecewise','chart-piecewise-v1/piecewise')]:
            folder=ROOT/'hierarchy'/ds/sub;projection=read(folder/'projection.json')
            if c=='piecewise':
                queries=projection['arrays']
                with np.load(checked(queries)) as a:reference_hash=study.raw_sha(a['reference_d3'])
                witness=dict(kind='available_exact_reference_array',projection=bind(folder/'projection.json'))
            else:
                ledger=retentions['closed-student-state-v1' if c=='baseline' else 'closed-resolution-cache-v1'];v=read(checked(ledger))
                item=next(x for x in v['retired_artifacts'] if x['original']['path']==projection['arrays']['path'])
                m=next(x for x in item['members'] if x['name']=='reference_d3');reference_hash=m.get('full_array_sha256',m.get('sha256'))
                queries=bind(item['retained_path']) if c=='baseline' else item['retained_queries']
                witness=dict(kind='completed_retirement_content_hash',ledger=ledger,original_projection=bind(folder/'projection.json'))
            data['one_million'][ds][c]=dict(profile=bind(folder/'d3-profile.json'),queries=queries,
                reference_array_sha256=reference_hash,reference_identity_witness=witness)
        for b in data['inputs'][ds].values():checked(b)
        for c,b in data['fits'][ds].items():
            f=read(checked(b));assert f['status']=='complete';checked(f['weights']);checked(f['normalization'])
        for b in data['teacher_profiles'][ds].values():assert read(checked(b))['status']=='complete'
        for c in study.CELLS:checked(data['one_million'][ds][c]['queries']);checked(data['one_million'][ds][c]['profile'])
    paths=list(dict.fromkeys([__file__,study.__file__,budgets.__file__,study.full.__file__,study.exact.__file__,
        *[b['path'] for r in (p,support,lookup) for b in r['sources']]]))
    for path in paths:ast.parse(Path(path).read_text())
    return data,paths,stages()


def forecast():
    data,paths,jobs=draft();f=budgets.forecast(jobs)
    f['prospective_storage_plus_one_largest_materializing_stage_gib']=f['prospective_storage_with_all_reservations_and_closeout_gib']+.018
    return f


def inspect():
    data,paths,jobs=draft();f=forecast()
    print(json.dumps(dict(sources=len(paths),stages=len(jobs),forecasts=f,failures=budgets.failures(f)),indent=2))


def register():
    assert not study.REG.exists();data,paths,jobs=draft();review=ROOT/'audits/chart-population-prospective-review-v1.json'
    assert read(review)['status']=='passed' and read(review)['sources']==[bind(p) for p in paths]
    completed=ROOT/'audits/hierarchy-chart-piecewise-v1-completed-review-v1.json';assert read(completed)['status']=='passed'
    with admission_lock(ROOT):
        f=forecast();assert not budgets.failures(f),budgets.failures(f)
        assert f['prospective_storage_plus_one_largest_materializing_stage_gib']<6
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],cells=study.CELLS,populations=study.POPULATIONS,
            **data,stages=jobs,forecasts=f,prospective_review=bind(review),completed_predecessor=bind(completed),
            question='How do frozen learned3Dchart functions tolerate1M→4Munseenreferencepopulation atunchanged16visiblewindows?',
            hypotheses=['Populationcompetition may erase relativefunction gains evenwhen oldcoordinates stayexact.','H37depth gains maypersist orchange withdensity; H39piecewise losses maypersist orreverse. Allthreefunctions areincluded, notonlythefavorableone.','Fixedoriginal1Mtargets separate addedcandidatecompetition fromreplacementof true sourceneighbors.'],
            controls='H25baseline,H37depth,H39piecewise,exactcompletedweights/norm/canonicalinference. Same16parentvisibility/262kteacher/65kroot/737856labels/16384updates; no newfit. Same source4Mclean prefix and1024exposed densityfamilies; noselectionby4Moutcomes.',
            identifiability='Populationintervention within frozenfunctions. Piecewise has1.02%moreparameters anddifferentpartition/width;depth+.115%anddifferentinitialization. Neither pureparameter/equalFLOPfactorial,norlearnedscalesharing/crossdatasettransfer.',
            roles='Inherited4M source target manifests/current andfixed1M;5120querypack,calibration4096:5120,1024frozenexposed densityqueries. No data/embedding/relationshipcollection,newsourcegraph,seed/drawreplication,confirmation orsealedreserve.',
            validity='Allthree1Mreferenceprefix contenthashes andall5120querycoordinates mustexactlyreproduce originals. Frozenfull4Mparent/finerouting andsourceIDs. Newsyntheticcurrent/fixedtargets,selfexclusion,ties,reorder/duplicatequal; eachrealcell/readout getsfull4M dense16owner top15/alltargetrank oracle.',
            primary='At4Mcurrenttargets: depth-minus-H25 andpiecewise-minus-H25; originalusefulB15lowerCI>.005,B2000lowerCI>=-.005,zeroB15upperCI<=.01. Bothreported regardlessofwhichwins.',
            teacher_preservation='Eachstudent-minus-H20native: B15/B250/B2000lowerCI>=-.005 andzeroB15upperCI<=.01; separate fromrelative improvement. Sameguardsreported forfixed1Mtarget readouts assecondary.',
            diagnostics='Forallthreeplusnative: fixed1Mcompetition,source-targetreplacement,totalpopulationchange. Candidate-minus-baseline4M-versus1Minteractionswithconditionalfamilyintervals,no newgate. Fullsixbudgets/tails/zero/coverage/inverse/sourceexcess/density/collision/ownerboundarycohorts. Prior1Mquerymovement/fidelity andwholearrivalcost unchanged/reused; no new4M teacher-coordinatefidelity claim.',
            stopping='CPUqualification180s; eachdatasetone2400sGPUstageincludingRAMprojectionandall6CPUprofiles; compare300sCPU. Projectiongate4*warm16384allmodels*(4M+5120)/16384+2*old4MsourceIO+600. Afterprojection,all6fullreferencecalibrationtimes forecast4*sum*1024/pilotrows+180. Gatesmustfitremainingstage. Failedqualification/cost remain unresolved; noautomaticretry/partialrosterbasedonquality/deadlineextension.',
            accounting='Newreconstructionof retired H25/H37prefixes isexplicitlyadmitted/charged withinthisstream, notfreeinheritedwork. All4McoordinatesRAMonly; sourcepass sharedacrossthreefunctions; allCPUscoringwhileRAMheld chargedasGPUstageoccupancy. CPUcomparison independentlyqueued. Actualdisk plus everyunfinishedfullreservation+.2GiBcloseout+extra.018materialization checked. Originalfit/teacher/targetconstruction linked as inherited.',
            retention='Retainfinaloldmodels/queryarrays/profiles/registeredinputs; newfull4Mcoordsnotwritten. Retainnewfull/prefix/query/sourcehashes,queries,calibrationoracles,allperquerysufficientstatistics andcosts. Exactreconstructionwillneednewadmission.',
            uncertainty='Conditional2000family intervals, fixedfits/exposeddevelopmentroles; no fit/draw/simultaneous oruniversal-transferclaim. Source-distance arithmetic inherits exact registeredtruth manifests; maprankFP64qualified.',promotion='Not assessed'))
        for d in jobs:
            args=[d['action']]+([] if d['dataset']=='shared' else [d['dataset']])
            j=spec(d['id'],MODULE+'.chart_population',args,threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],fit=False,
                outputs=d['outputs'],card='U3',experiment=study.EXPERIMENT,registration=study.REG,sources=paths)
            j['research_phase']='larger_followup';j['priority']=8 if d['action']=='qualify' else 20 if d['action']=='run' else 30
            enqueue(j,[dict(path=str(study.ENROLLED),status='complete'),*d['dependencies']])
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[d['id'] for d in jobs],forecast=f,created_utc=now()))
    print(json.dumps(dict(registration=bind(study.REG),forecast=f),indent=2))


if __name__=='__main__':globals()[sys.argv[1]]()
