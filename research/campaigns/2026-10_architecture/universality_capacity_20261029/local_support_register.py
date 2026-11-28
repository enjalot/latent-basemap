"""Prospective admission for the fixed16-window support/index intervention."""
from .common import *
from . import local_support as study,local_support_evaluate as evaluation,local_support_performance as performance
from . import finer_atlas,window_population_four_million as parent,native_support,capacity_dimension
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock,campaign_disk_used
from .operational import contract
import shutil,math,sys


def register():
    assert not study.REG.exists();old=parent.registry();fine=finer_atlas.registry();inputs={}
    for ds in ('openalex','monet'):
        inp=fine['inputs'][ds];cached=ROOT/'hierarchy'/ds/'window-four-million-reference-cache-v2'
        baseline={p:{f'd{d}':bind(cached/(p+('-local_attraction.json' if d==2 else '-d3_attraction.json'))) for d in (2,3)} for p in study.POPULATIONS}
        for records in baseline.values():
            for b in records.values():assert read(checked(b))['status']=='complete'
        inputs[ds]={k:inp[k] for k in ('global_fit','overview_prepare','roles_prepare','root_projection','cohort_projection','old_fit_d2','old_fit_d3','old_projection_d2','old_projection_d3','small_truth','current_truth','fixed_truth')}
        inputs[ds].update(baseline_profiles=baseline,support_prepare=bind(native_support.directory(ds)/'prepare.json'))
    paths=[str(__file__),study.__file__,evaluation.__file__,performance.__file__]
    for reg in (finer_atlas.REG,native_support.REG,ROOT/'registrations/hierarchy-window-reference-cache-execution-v2.json'):paths.extend(b['path'] for b in read(reg)['sources'])
    paths=list(dict.fromkeys(map(str,paths)));jobs=[]
    def need(p,status='complete'):return dict(path=str(p),**({} if status is None else dict(status=status)))
    def draft(step,action,ds='shared',args=(),seconds=180,threads=2,memory=8,disk=.003,gpu=False,fit=False,outputs=(),deps=()):
        jid=f'52-local-support-{step:02d}-{action}-{ds}'+('-'+'-'.join(args) if args else '')
        jobs.append(dict(id=jid,action=action,dataset=ds,args=list(args),seconds=seconds,threads=threads,memory=memory,disk=disk,gpu=gpu,fit=fit,outputs=list(map(str,outputs)),dependencies=list(deps)));return ROOT/'jobs'/jid/'receipt.json'
    draft(0,'qualify',seconds=180,threads=4,memory=4,disk=.006,gpu=True,outputs=[study.QUAL])
    for ds in inputs:
        out=study.directory(ds);prep=out/'prepare.json'
        draft(1,'prepare',ds,seconds=600,threads=4,memory=10,disk=.015,gpu=True,outputs=[prep],deps=[need(study.QUAL,'passed')])
        gr=draft(2,'graphs',ds,seconds=1800,threads=4,memory=10,disk=.035,gpu=True,outputs=[out/'graphs.json'],deps=[need(prep)])
        projections={}
        for dim in (2,3):
            fr=draft(3,'fit',ds,[str(dim)],seconds=1800,memory=12,disk=.008 if dim==2 else .012,fit=True,outputs=[out/f'fit-d{dim}-attempt.json'],deps=[need(prep),need(gr,None)])
            projections[dim]=draft(4,'project',ds,[str(dim)],seconds=3600,threads=4,memory=16,disk=.07 if dim==2 else .10,gpu=True,outputs=[out/f'projection-d{dim}-attempt.json'],deps=[need(prep),need(fr,None)])
            draft(6,'movement',ds,[str(dim)],seconds=180,memory=6,disk=.003,outputs=[out/f'movement-d{dim}.json'],deps=[need(prep),need(projections[dim],None)])
        for pop in study.POPULATIONS:
            attempts=[]
            for model in study.MODELS:
                attempts.append(draft(5,'attempt',ds,[pop,model],seconds=600 if pop=='1000000' else 1800,memory=12,disk=.003,outputs=[out/(pop+'-'+model+'-attempt.json')],deps=[need(prep),need(projections[int(model[1])],None)]))
            draft(7,'compare',ds,[pop],seconds=300,memory=6,disk=.004,outputs=[out/(pop+'-contrasts.json')],deps=[need(prep),*[need(p,None) for p in attempts]])
        draft(8,'density',ds,seconds=300,memory=6,disk=.004,outputs=[out/'density-contrasts.json'],deps=[need(out/(p+'-contrasts.json')) for p in study.POPULATIONS])
        draft(6,'performance',ds,seconds=600,threads=4,memory=12,disk=.003,gpu=True,outputs=[out/'performance.json'],deps=[need(prep),*[need(p,None) for p in projections.values()]])
    with admission_lock(ROOT):
        bounds=capacity_dimension.forecast(jobs);actual=campaign_disk_used(ROOT)/GIB;pending=[]
        for p in (ROOT/'queue').glob('*.json'):
            j=read(checked(read(p)['spec']))
            if not (ROOT/'jobs'/j['id']/'receipt.json').exists():pending.append(j)
        newdisk=sum(j['disk'] for j in jobs)+.02;peak=actual+sum(j['disk_gib'] for j in pending)+newdisk+.2
        assert peak<6,(actual,peak);assert shutil.disk_usage('/data').free/GIB-(peak-actual)>=60;assert shutil.disk_usage('/data2').free/GIB>=60 and shutil.disk_usage('/').free/GIB>=20
        scores=[j for j in jobs if j['action']=='attempt'];serial=sum(j['seconds']+20 for j in [*pending,*jobs] if j not in scores);schedule=serial+sum(math.ceil(sum(j['seconds']==b for j in scores)/4)*(b+20) for b in (600,1800))
        clock=datetime.now(timezone.utc).timestamp();assert clock+schedule<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        prefit=sum(j['seconds']+20 for j in [*pending,*jobs] if j not in scores and j['action'] in ('qualify','prepare','graphs','fit','project'));assert clock+prefit<datetime.fromisoformat(contract()['new_fit_cutoff_utc']).timestamp()
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),parent=bind(parent.REG),sources=[bind(p) for p in paths],inputs=inputs,
            question='Can denser training support and insertion anchors recover more unseen detail behind the same16fixed overview windows?',
            hypothesis='More training support can improve or harm local geometry; denser source anchors can independently change unseen placement. Separate those sequential effects with fixed candidate coverage, in2D and3D across OpenAlex/MONET.',
            design='65536→262144 reserved nestedAtraining support; unchanged native2Doverview/depth4tree/reference-queryrootcoordinates. Addedtraining rows placedthroughfrozenoldroot. Old65536trainingrootrows remainfittedcoordinatesexact. Within16leaf exactsource15graphs; pinned200epochs/fullleafnegativepool/seed42; same32stepattraction. Bothdimensionsindependent.',
            cells='Oldgeometry+oldanchors inheritedH14; new262kgeometry+old65kanchors; same262kgeometry+all262kanchors. Two newvariants per dimension; onlyattraction placement. No newbarycentricqualitycells/objectivesweep.',
            identifiability='Sequential support thenindexdensity decomposition, not fullfit/indexfactorial. Fittedsupportchangesgraph/negativepopulation/scale/fuzzywork/convergence, notpurecapacity or equalcompute. Independentchartfits are notlearnedsharing/contextsupervision. No re-fit from arriving references.',
            hypotheses=['H20a fixed-anchor geometry effect','H20b denser-anchor insertion effect','H20c dimension interactions','H20d fixed-target competition versus new source targets','H20e version/seam/cost tradeoffs at fixed16windows'],
            roles='Same1024exposed densityfamilies,1024calibration/all5120queries,clean1M/4Mprefixes and fixed1Mtargets at4M. ExistingAtraining262144prefix only, fullfamilydisjointness rechecked. No fresh/sealed/confirmation/replication/newdatasets/embeddings.',
            qualification='Inherited exactFP64partition metric and64owner fixtures; everyrealprofile firstcalqueryper16owner independentlydensechecksfullreference ranks/top15. NewGPUold/dense16owner lookup and2D/3Dplacement fullsort/self/duplicate/reorder/singleton fixture. Oldsourceprefix/root/owners and baselinecoverage exact.',
            inherited_qualification=dict(scoring=bind(finer_atlas.QUAL),search=bind(finer_atlas.fast.QUAL)),kernel=old['kernel'],gates=old['gates'],prepare_seconds=600,graph_seconds=1800,projection_seconds=3600,
            evaluation='24newfullprofiles, allsixbudgets/tails/zero/coverage/inverse/source-excess/density/payload/boundarycohorts. Sixpairedcomparisons plus dimensioncontrols/interactions. Fixed-old-target monotonicity for fixedbudgets. 2000conditionalfamilybootstrap; no simultaneous/fit/drawconfirmation.',
            performance='Complete source/PCA+root65klookup+16routing+old/denseanchors+32stepplacement. Freshworkerfirstrequest and3orderedwarm observations1/32/256/1024. Minimalbundlebytes separatefromprototypepeak; encoder/index/render/networkexcluded; staticindexnewgeometryunmeasured.',
            seams='Allold/newchartalignments fittedoncommon original65536training rows to fixedroot; same16siblingregions. Root/child/siblingdisagreement andversion/indexmovement. 3Drootz0gauge; no continuous/semanticseamguarantee.',
            promotion='Not assessed',stopping='Oneattemptperstage; no unchangedretry/gate/bound/role/parameterrelaxation. 4xtrainingroot/graph/placement andcalibration-score forecasts plusdeclaredoverhead mustfit. Graphfailurelimitsdependentfits only; dimensions independent. Fitted-controldiagnostic or alternateobjective would need newidentity. Fitcutoffhour32,numerics35,closure36.',
            accounting='Allsupportreads/added-rootplacement/newgraphs/fits/projections/quality/failures newcharged; originalfits/targets/roles inherited. Fullnewbounds reserved; no prospective cleanupcredit.',
            forecasts=dict(**bounds,actual_storage_gib=actual,new_retained_gib_bound=newdisk,prospective_storage_with_all_reservations_and_closeout_gib=peak,serial_non_score_and_four_worker_score_phases_seconds=schedule,fit_cutoff_conservative_seconds=prefit,
                basis='New262k local graph andtwoindexprojection needlarger bounds thanH18:1800sgraph/1800sfit/3600sprojection. Entirecontrolrosterforecasted, no outcome-conditionedbudget. Actualbytes+fullunfinished/newreservations+.2GiBcloseout; allnon-scorestages serialized, fourCPU2/12GiBscorewaves; aggregate runtime guards unchanged.'),stages=jobs))
        for d in jobs:
            action=d['action'];module=MODULE+'.local_support_performance' if action=='performance' else MODULE+'.local_support'
            args=['run',d['dataset']] if action=='performance' else (['dispatch',action,d['dataset'],*d['args']] if action in ('attempt','compare','density','movement') else [action]+([] if d['dataset']=='shared' else [d['dataset']])+d['args'])
            j=spec(d['id'],module,args,threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],fit=d['fit'],outputs=d['outputs'],card='U8',experiment=study.EXPERIMENT,registration=study.REG,sources=paths);j['research_phase']='larger_followup';j['priority']=100 if action in ('prepare','graphs') else 80 if action=='project' else 70;enqueue(j,[need(study.ENROLLED),*d['dependencies']])
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[j['id'] for j in jobs],forecast=bounds,created_utc=now()))
    print(json.dumps(read(study.REG)['forecasts'],indent=2))

if __name__=='__main__':globals()[sys.argv[1]]()
