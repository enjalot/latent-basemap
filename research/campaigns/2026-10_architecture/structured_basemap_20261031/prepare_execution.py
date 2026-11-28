"""Measured complete controls path; preparation never admits numerical work."""
from .durable_common import *
from . import operations_v2 as op
from datetime import timedelta
import math,sys
import numpy as np

REG=ROOT/'registrations/phase-a-execution-v1.json'
FORECAST=ROOT/'registrations/phase-a-measured-forecast-v1.json'
SCIENCE=ROOT/'registrations/phase-a-science-v1.json'


def ceil30(value):return math.ceil(value/30)*30
def dep(path):return dict(path=str(path),status='complete')


def prepare(mode='preview'):
    assert mode in ['preview','freeze']
    forecast_path=FORECAST if mode=='freeze' else ROOT/'drafts/phase-a-measured-forecast-v1.json'
    registration_path=REG if mode=='freeze' else ROOT/'drafts/phase-a-execution-v1.json'
    persist=immutable if mode=='freeze' else write
    science=read(SCIENCE);repair=read(ROOT/'registrations/phase-a-cost-score-repair-v1.json')
    source_map={b['path']:b for b in repair['sources']}
    for name in ['fits.py','projections.py','profiles.py','contrasts.py','learning.py','capacity_table.py','production_admit.py','prepare_execution.py','test_analysis_controls.py']:
        b=bind(RUNTIME/name);source_map[b['path']]=b
    inputs={};inherited_profiles={};qualification=[];targets={};fit_costs={};score_costs={};analysis_costs={}
    for ds in ['openalex','monet']:
        graph=ROOT/'phase-a/graphs'/f'{ds}-A-2000000-v1'
        targets[ds]={name:bind(graph/(name+'.json')) for name in ['graph','fuzzy']}
        for key in ['graph','fuzzy']:
            value=read(checked(targets[ds][key]));assert value['status']=='complete'
            qualification.append(bind(ROOT/'jobs'/f'A-cost-{key}-{ds}-v1/receipt.json'))
        score_costs[ds]=read(ROOT/'phase-a/cost-scores'/f'{ds}-repair-v1/cost.json')
        analysis_costs[ds]=read(ROOT/'phase-a/cost-scores'/f'{ds}-repair-v1/analysis-cost.json')
        qualification.append(bind(ROOT/'jobs'/f'A-cost-score-{ds}-v4/receipt.json'))
        for w in [1024,2048]:
            fit_costs[ds,w]=read(ROOT/'phase-a/cost-fits'/f'{ds}-w{w}-v1/cost.json')
            for kind in ['fit','archive']:qualification.append(bind(ROOT/'jobs'/f'A-cost-{kind}-{ds}-w{w}-v2/receipt.json'))
        for n in [1000000,4000000]:
            for w in [1024,2048]:
                for u in [323102,650874,round(323102*n/2000000)]:
                    for policy in ['clean','serving']:
                        for refs in [1000000,4000000]:
                            p=PREV/'scores'/f'{ds}-n{n}-w{w}-u{u}-{policy}-r{refs}.json'
                            b=bind(p);assert read(p)['status']=='complete';inherited_profiles[str(p)]=b
        for n in [1000000,4000000]:
            p=PREV/'data'/ds/f'projections-n{n}-v1/complete.json';b=bind(p);source_map[b['path']]=b
    assert len(inherited_profiles)==96
    for b in inherited_profiles.values():source_map[b['path']]=b
    for b in qualification:assert read(checked(b))['status']=='complete'
    jobs=[];measurements={};fit_jobs={};projection_jobs={};profile_jobs={};cohort_inventory={}
    from .contrasts import registered_groups
    for ds in ['openalex','monet']:
        cohort_inventory[ds]={}
        for policy in ['clean','serving']:
            truth=read(PREV/'data'/ds/f'truth-{policy}-v1/complete.json')
            q,groups,regions=registered_groups(ds,np.asarray(truth['query_pack_positions'],np.int64))
            cohort_inventory[ds][policy]=dict(group_count=len(groups),groups={k:len(v) for k,v in groups.items()},regions=regions)
        b=bind(PREV/'data'/ds/'source-regions-v1/complete.json');source_map[b['path']]=b

    def task(ident,module,args,seconds,memory,outputs,scopes=None,gpu=False,new_disk=.01,retained=.001,dependencies=(),**extra):
        seconds=ceil30(seconds)
        # At2s sampling, reserve12% supervisor/monitor CPU, plus60s fixed;
        # actual charge remains allocated worker wall plus measured overhead.
        job=dict(id=ident,phase='A',kind='production',workers=1,library_threads=1,gpu=gpu,seconds=seconds,memory_gib=memory,
            device_gib=27 if gpu else 0,new_disk_gib=new_disk,retained_gib_bound=retained,
            cpu_seconds_bound=math.ceil(seconds*1.12+60),gpu_seconds_bound=seconds+20 if gpu else 0,sample_seconds=2,
            argv=[PYTHON,'-m',MODULE+'.'+module,*map(str,args)],disk_paths=list(map(str,scopes or outputs)),outputs=list(map(str,outputs)),
            dependencies=list(dependencies),**extra)
        jobs.append(job);return ident

    for ordinal,ds in enumerate(['openalex','monet']):
        for j,w in enumerate([1024,2048]):
            c=fit_costs[ds,w];events=c['periodic_timing_events'];rate=max(v['steady_seconds_per_update'] for v in c['windows'])
            periodic=22*max(v['seconds'] for v in events if v['name']=='rank_refresh')+6*max(v['seconds'] for v in events if v['name']=='curve')+22*max(v['seconds'] for v in events if v['name']=='serialization')
            fixed=c['elapsed_seconds']-c['fit_seconds'];steady=650874*rate
            seconds=ceil30(fixed+1.50*(steady+periodic)+180)
            #180s is explicit cold-import/source hashing/final exposure-write
            # margin, separate from the measured cold and variable terms.
            cell=next(v for v in science['cells'] if v['dataset']==ds and v['width']==w)
            folder=ROOT/'phase-a/fits'/cell['id'];ident=f'A-prod-{ordinal*3+j+1:02d}-fit-{ds}-w{w}'
            prior=[]
            if ordinal and j==0:prior=[dep(ROOT/'jobs'/'A-prod-03-project-openalex/receipt.json')]
            if j:prior=[dep(ROOT/'jobs'/fit_jobs[ds,1024]/'receipt.json')]
            fit_jobs[ds,w]=task(ident,'fits',['run',cell['id']],seconds,14,[folder/'fit.json'],[folder],gpu=True,new_disk=1.7 if w==2048 else 1.4,
                retained=.82 if w==2048 else .65,dependencies=prior,is_fit=True,
                sampler_environment=dict(GROUPED_NEGATIVES='0',ENDPOINT_REUSE='0',PER_BATCH_EDGE_THRESHOLD='400000000'))
            measurements[ident]=dict(measurement=bind(ROOT/'phase-a/cost-fits'/f'{ds}-w{w}-v1/cost.json'),worst_steady_seconds_per_successful_update=rate,
                fixed_cold_seconds=fixed,steady_seconds=steady,periodic_seconds=periodic,variable_headroom=1.5,explicit_finalization_margin_seconds=180,
                periodic_counts=dict(rank_refreshes=22,curve_observations=6,serialization_bound=22),host_peak_gib=c['host_process_maxrss_kib']/1024**2,
                memory_basis='Full actual2M source/edge/sampler/resume state measured;14GiB host and27GiB full device reserved. Periodic state adds only bounded scalar history beyond the measured2M exposure tensors.',
                pilot_checkpoint_bytes=c['latest_checkpoint']['bytes'])
        reader=max(fit_costs[ds,w]['load_seconds'] for w in [1024,2048])/2000000*8000000
        infer=sum(max(fit_costs[ds,w]['projection_calibration_seconds'])/16384*2*(8000000+6656+32768) for w in [1024,2048])
        seconds=ceil30(120+1.5*(reader+infer))
        output=ROOT/'phase-a/data'/ds/'projections-n2000000-v1/complete.json'
        projection_jobs[ds]=task(f'A-prod-{ordinal*3+3:02d}-project-{ds}','projections',['run',ds,2000000],seconds,6,[output],
            [output.parent,ROOT/'phase-a/projections'/f'{ds}-n2000000-v1'],gpu=True,new_disk=.27,retained=.25,
            dependencies=[dep(ROOT/'jobs'/fit_jobs[ds,w]/'receipt.json') for w in [1024,2048]])
        measurements[projection_jobs[ds]]=dict(source_reader_seconds=reader,model_projection_seconds=infer,variable_headroom=1.5,fixed_startup_and_latency_seconds=120,
            basis='8M canonical source rows loaded once across4models; measured worst actual2M source load rate and worst of2full16384-calibration fixed4096FP32 forwards per width. Includes query/alignment rows. Source order and scatter bound separately by headroom.',
            coordinate_payload_bytes=4*(8000000+6656+32768)*2*4)
        for w in [1024,2048]:
            m=next(v for v in score_costs[ds]['trained_geometry_measurements'] if v['width']==w)
            windows=m['windows'];rank=max(v['rank_seconds'] for v in windows)/1024
            other=max(v['profile_inverse_bootstrap_seconds']+v['source_excess_seconds']+v['serialization_seconds'] for v in windows)/1024
            gather=score_costs[ds]['largest_source_gather']['seconds'];density=m['density_full_reference_seconds']
            for u in [323102,650874]:
                for policy in ['clean','serving']:
                    #Full6656 cost bound for both roles and both reference sizes:
                    #this avoids unmeasured scaling discounts and protects tails.
                    seconds=ceil30(60+1.5*((rank+other)*6656+gather+density))
                    for refs in [1000000,4000000]:
                        name=f'{ds}-n2000000-w{w}-u{u}-{policy}-r{refs}'
                        output=ROOT/'phase-a/scores'/(name+'.json');arr=output.with_suffix('.npz')
                        ident='A-profile-'+name;profile_jobs[name]=task(ident,'profiles',['score',ds,2000000,w,u,policy,refs],seconds,6,[output],[output,arr],
                            new_disk=.04,retained=.006,dependencies=[dep(ROOT/'jobs'/projection_jobs[ds]/'receipt.json')])
                        measurements[ident]=dict(measurement=bind(ROOT/'phase-a/cost-scores'/f'{ds}-repair-v1/cost.json'),cost_model_queries=6656,cost_model_references=4000000,
                            actual_queries=6656 if policy=='clean' else 1024,actual_references=refs,worst_rank_seconds_per_query=rank,worst_other_seconds_per_query=other,
                            full100k_source_gather_seconds=gather,full4M_density_seconds=density,variable_headroom=1.5,fixed_import_hash_seconds=60,
                            limitation='Inherited trained2D geometry measurement; new geometry can change rank cost. Complete remaining roster reserved. Timeout preserves incomplete status; no auto retry or family rejection.')

    def profile_deps(ds,cells,policies,refs_list):
        result=[]
        for n,w,u in cells:
            if n!=2000000:continue
            for policy in policies:
                for refs in refs_list:
                    ident=profile_jobs[f'{ds}-n{n}-w{w}-u{u}-{policy}-r{refs}'];result.append(dep(ROOT/'jobs'/ident/'receipt.json'))
        return result

    for ds in ['openalex','monet']:
        analysis=analysis_costs[ds];boot=max(analysis['bootstrap']['two_complete_windows_seconds'])
        #Count all eligible frozen role/region groups before outcomes; reserve
        #one full6656-family,12contrast cost for every smaller group as well.
        group_count=max(v['group_count'] for v in cohort_inventory[ds].values())
        contrast_seconds=ceil30(60+1.5*group_count*(boot+analysis['bootstrap']['delta_stack_seconds']))
        geometry_seconds=ceil30(30+1.5*max(analysis['geometry']['full_pair_seconds'],2*analysis['collision']['full_tie_neighbor_pass_seconds']))
        cells=[(n,w) for n in [1000000,2000000,4000000] for w in [1024,2048]]
        for u in [323102,650874]:
            for policy in ['clean','serving']:
                for refs in [1000000,4000000]:
                    name=f'{ds}-u{u}-{policy}-r{refs}'
                    task('A-capacity-'+name,'contrasts',['capacity',ds,u,policy,refs],contrast_seconds,4,[ROOT/'phase-a/contrasts'/(name+'.json')],new_disk=.016,retained=.008,
                        dependencies=profile_deps(ds,[(n,w,u) for n,w in cells],[policy],[refs]))
                name=f'density-interaction-{ds}-u{u}-{policy}'
                task('A-'+name,'contrasts',['density',ds,u,policy],contrast_seconds,4,[ROOT/'phase-a/contrasts'/(name+'.json')],new_disk=.016,retained=.008,
                    dependencies=profile_deps(ds,[(n,w,u) for n,w in cells],[policy],[1000000,4000000]))
            for label,coef in science['contrasts'].items():
                if sum(v!=0 for v in coef)!=2:continue
                name=f'{ds}-u{u}-{label}';out=ROOT/'phase-a/geometry'/(name+'.json')
                task('A-geometry-'+name,'contrasts',['geometry',ds,u,label],geometry_seconds,2,[out],[out,out.with_suffix('.npz')],new_disk=.006,retained=.0015,
                    dependencies=[dep(ROOT/'jobs'/projection_jobs[ds]/'receipt.json')] if any(coef[i] for i,(n,w) in enumerate(cells) if n==2000000) else [])
        for n,w in cells:
            for policy in ['clean','serving']:
                for refs in [1000000,4000000]:
                    name=f'work-{ds}-n{n}-w{w}-{policy}-r{refs}'
                    task('A-'+name,'contrasts',['work',ds,n,w,policy,refs],contrast_seconds,4,[ROOT/'phase-a/contrasts'/(name+'.json')],new_disk=.005,retained=.0015,
                        dependencies=profile_deps(ds,[(n,w,u) for u in [323102,650874]],[policy],[refs]))
            name=f'{ds}-n{n}-w{w}-long-minus-short';out=ROOT/'phase-a/geometry'/(name+'.json')
            task('A-geometry-'+name,'contrasts',['geometry_work',ds,n,w],geometry_seconds,2,[out],[out,out.with_suffix('.npz')],new_disk=.006,retained=.0015,
                dependencies=[dep(ROOT/'jobs'/projection_jobs[ds]/'receipt.json')] if n==2000000 else [])
        for policy in ['clean','serving']:
            for refs in [1000000,4000000]:
                name=f'dose-{ds}-{policy}-r{refs}'
                task('A-'+name,'contrasts',['dose',ds,policy,refs],contrast_seconds,4,[ROOT/'phase-a/contrasts'/(name+'.json')],new_disk=.016,retained=.008,
                    dependencies=profile_deps(ds,[(n,w,round(323102*n/2000000)) for n,w in cells],[policy],[refs]))
        learning_seconds=ceil30(60+1.5*24*boot)
        task('A-learning-'+ds,'learning',['run',ds],learning_seconds,3,[ROOT/'phase-a/learning'/(ds+'.json')],new_disk=.03,retained=.008,
            dependencies=[dep(ROOT/'jobs'/fit_jobs[ds,w]/'receipt.json') for w in [1024,2048]])
        measurements['analysis-'+ds]=dict(measurement=bind(ROOT/'phase-a/cost-scores'/f'{ds}-repair-v1/analysis-cost.json'),
            contrast_seconds=contrast_seconds,bootstrap_full_shape_seconds=boot,reported_groups_bound=group_count,geometry_seconds=geometry_seconds,
            geometry_full_tie_two_pass_seconds=2*analysis['collision']['full_tie_neighbor_pass_seconds'],learning_seconds=learning_seconds,
            learning_basis='12panel comparisons for6cells; reserve24full6656x216-feature bootstrap calls, exceeding256x9 panel work and metadata/exposure aggregation. Fixed60s covers imports/retained-array reads.',variable_headroom=1.5)
    task('A-capacity-table','capacity_table',['run'],180,3,[ROOT/'phase-a/report/capacity-table.json'],[ROOT/'phase-a/report'],new_disk=.05,retained=.02,
        dependencies=[dep(ROOT/'jobs'/ident/'receipt.json') for ident in profile_jobs.values()])
    counts=dict(fits=4,projections=2,new_profiles=32,inherited_common_profiles=64,inherited_dose_profiles=32,
        capacity=16,work=48,dose=8,density=8,geometry=48,learning=2,capacity_table=1)
    assert len(jobs)==sum(counts[k] for k in ['fits','projections','new_profiles','capacity','work','dose','density','geometry','learning','capacity_table'])
    actual=op.spending('A');cpu=sum(s['cpu_seconds_bound'] for s in jobs);gpu=sum(s['gpu_seconds_bound'] for s in jobs)
    retained=op.retained_commitment('A')+sum(s['retained_gib_bound'] for s in jobs)
    assert actual['gpu_stage_seconds']+gpu<=16*3600 and actual['cpu_seconds']+cpu+6*3600<=172*3600 and retained<=6
    serial=sum(s['seconds']+20 for s in jobs);wall_stop=datetime.now(timezone.utc)+timedelta(seconds=serial+8*3600+6*3600)
    assert wall_stop<=datetime.fromisoformat(read(ROOT/'state.json')['numerical_started_utc'])+timedelta(hours=96)
    freeze=dict(status='measured_pending_independent_admission',phase='A',complete_path=True,science=bind(SCIENCE),created_utc=now(),
        qualification_receipts=qualification,measurements=measurements,roster_counts=counts,remaining_cpu_seconds_bound=cpu,remaining_gpu_stage_seconds_bound=gpu,
        qualification_and_administration_spent_at_freeze=actual,administrative_cpu_seconds_reserve=6*3600,protected_closeout_cpu_seconds=8*3600,
        closeout_scope='Complete artifact/receipt/retirement audit, full synthesis/figures, independent completion review, architecture decision record; no new model/graph work. Account actual review/report CPU separately.',
        serial_remaining_seconds_bound=serial,wall_stop_utc=wall_stop.isoformat(),numerical_stop_utc=(wall_stop-timedelta(hours=8)).isoformat(),wall_basis='Conservative serial upper bound from all measured-stage timeouts, plus8h protected closeout and6h finite coordination/review slack. Controller enforces the numerical cutoff8h before final report stop. Independent queues can finish earlier. No GPU hours charged for unlocked waiting.',
        concurrency=dict(numerical_workers=4,library_threads=1,one_heavy_gpu=True,host_gib=32,device_gib=27,
            liveness='14GiB full2M trainer + two6GiB full-reference scorers + one<=4GiB analysis =30GiB. Projection6GiB plus independent CPU jobs. Exact disjoint write scopes; source inputs shared read-only.'),
        storage=dict(retained_gib_commitment=retained,physical_gib_upper_bound=8.1,
            basis='Existing1.882GiB conservative target/pilot receipts; two.65GiB and two.82GiB complete raw-resume/inference/exposure fits; .5GiB projections; bounded profiles/geometry/analysis/table. While one fit is live, replace its retained slot with1.4/1.7GiB scratch including two rolling full states and atomic write copy. Worst concurrent CPU writes<.13GiB plus metadata margin fits8.1GiB. No production archive/decompress copies required.',
            raw_checkpoint_retention='All4final raw resumable checkpoints remain; archive qualification was cost-only and its pilot bytes are retired. Raw retention fits the measured6GiB envelope; no archive is scientifically required.',
            phase_B='All retained A artifacts remain charged to combined10GiB retained/12GiB physical limits.'),
        table_cost_basis='Metadata aggregation of96profiles/<=672rows and2fixed six-panel figures;180s fixed reporting allocation inside the protected/reporting margins; no additional scoring.',
        stopping='No shortened horizons. No automatic numerical retries. A resource stop leaves comparison unfinished and requires a prospective identity/forecast/review for continuation. The complete remaining roster stays reserved; never borrow B hours.')
    persist(forecast_path,freeze)
    persist(registration_path,dict(status='registered_pending_independent_production_admission' if mode=='freeze' else 'draft_not_admissible',phase='A',experiment_id=science['experiment_id'],created_utc=now(),
        science=bind(SCIENCE),scorer_inventory=bind(ROOT/'registrations/phase-a-scorer-inventory-v1.json'),measured_forecast=bind(forecast_path),
        cells=science['cells'],roles={ds:v['manifest'] for ds,v in science['training_roles'].items()},targets=targets,
        initialization_fingerprints={'1024':'ec4675ab66b808fd','2048':'8538783503be70ef'},initialization_fingerprint_scope='Inherited truncated64-bit parameter SHA, identical across all8baseline cells; checked before production updates.',
        sources=list(source_map.values()),inherited_profiles=inherited_profiles,fit_jobs={f'{ds}-w{w}':ident for (ds,w),ident in fit_jobs.items()},projection_jobs=projection_jobs,profile_jobs=profile_jobs,
        job_roster=jobs,roster_counts=counts,cohort_inventory=cohort_inventory,graph_exposure='Per-row/family counts plus deterministic lower bounds for successful unique-edge/fuzzy-weight exposure from exact uniform-permutation attempted/successful event counts, including skipped batches. No unobserved exact coverage claim.',
        geometry_boundary='A zero fit-panel or reference-check RMS leaves similarity/normalization undefined; preserve native distances and exact stable-ID neighbors. A collapsed candidate-check panel remains evaluable when the fitted transform and reference normalization exist.',
        continuation='No automatic continuation. A separately reviewed same-science resume record must bind selected complete state, attempted/global and successful clocks, and exact owned orphan/temp rollback inventory before any replay.',
        comparison_scope='Full registered fixed-work, dose, density, movement, learning/exposure and six-budget profile inventories. One exposed stream/seed. Validity, mechanism, utility and promotion remain separate.'))
    return dict(registration=bind(registration_path),forecast=bind(forecast_path),jobs=len(jobs),gpu_hours_bound=(actual['gpu_stage_seconds']+gpu)/3600,
        cpu_hours_bound=(actual['cpu_seconds']+cpu+14*3600)/3600,retained_gib=retained,wall_stop=wall_stop.isoformat())


def specifications(core_review_path):
    review=read(core_review_path);assert review['status']=='passed' and not review['unresolved_material_objections']
    assert review['registration']==bind(REG) and review['measured_forecast']==bind(FORECAST)
    r=read(REG);bindings=[]
    for plan in r['job_roster']:
        spec=dict(plan,registration=bind(REG),measured_forecast=bind(FORECAST),admission_review=bind(core_review_path),sources=r['sources'])
        path=ROOT/'specs'/(spec['id']+'.json');immutable(path,spec);bindings.append(bind(path))
    manifest=ROOT/'registrations/phase-a-production-specs-v1.json'
    immutable(manifest,dict(status='pending_exact_spec_queue_review',registration=bind(REG),measured_forecast=bind(FORECAST),core_review=bind(core_review_path),specs=bindings,created_utc=now()))
    return manifest


if __name__=='__main__':print(globals()[sys.argv[1]](*sys.argv[2:]))
