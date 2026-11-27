"""Freeze the one subsequent cost-only tranche and its target substage."""
from .durable_common import *
import numpy as np
import sys


def inventory():
    records=[]
    for ds in ['openalex','monet']:
        erp=PREV/'data'/ds/'evaluation-v1/complete.json';er=read(erp)
        q=np.load(checked(er['queries']));roles=read(PREV/'data'/ds/'roles.json')
        for policy in ['clean','serving']:
            tp=PREV/'data'/ds/f'truth-{policy}-v1/complete.json';tr=read(tp)
            positions=np.asarray(tr['query_pack_positions'],np.int64)
            ids=np.load(checked(roles['records']['reference_'+policy]['ids']),mmap_mode='r')
            for refs in [1000000,4000000]:
                for width in [1024,2048]:
                    for update in [323102,650874]:
                        ident=f'{ds}-n2000000-w{width}-u{update}-{policy}-r{refs}'
                        coordinates=ROOT/'phase-a/projections'/f'{ds}-n2000000-v1'/f'w{width}-u{update}'
                        records.append(dict(profile_id=ident,dataset=ds,support=2000000,width=width,checkpoint=update,
                            query_count=len(positions),reference_count=refs,query_ids_ordered_sha256=hashlib.sha256(q['ids'][positions].tobytes()).hexdigest(),
                            query_positions_sha256=hashlib.sha256(positions.tobytes()).hexdigest(),query_pack=er['queries'],
                            reference_ids_ordered_sha256=hashlib.sha256(ids[:refs].tobytes()).hexdigest(),reference_role=roles['records']['reference_'+policy],
                            eligibility='Original source truth family exclusions; full reference, no view restriction',view='full',transform='native',dimension=2,
                            truth_complete=bind(tp),truth_record=tr['records'][str(refs)],
                            source_truth_arithmetic='Inherited CUDA-FP32 complete fractional boundary ties; no new truth selection',
                            projection_producer=f'A-project-{ds}-n2000000-v1',query_coordinates=str(coordinates/'queries.npy'),
                            reference_coordinates=str(coordinates/f'reference-{policy}.npy'),
                            projection_arithmetic='GPU FP32 fixed4096 padded batches, noTF32, exact inherited projection-v2 contract',
                            scorer='Pinned exact_map_rank_tree FP64 reranking + score_exact + inherited profiles/inverse_budgets/family bootstrap',
                            required_metrics=['six absolute/fractional budgets','p05/p50/p95 recovery','zero recovery','inverse10/25/50/75/90 with unreachable counts',
                                'coverage/exclusion/eligible missed','source-region and query-role profiles','source distance excess','density/collisions/tie multiplicity'],
                            owner=dict(phase='A',cpu_workers=1,library_threads=1,gpu=False),
                            cache_lifetime='Index and selected-source gather are process RAM only, released at scorer exit; coordinates retained until all scores and geometry validate.'))
    assert len(records)==32
    path=ROOT/'registrations/phase-a-scorer-inventory-v1.json'
    immutable(path,dict(status='registered_before_full_size_cost_measurements',created_utc=now(),
        scientific_registration=bind(ROOT/'registrations/phase-a-science-v1.json'),new_profiles=records,
        inherited_profiles='The64 exact bound receipts in phase-a-science-v1 are the previously exposed common-work controls. No fresh confirmation role.',
        mandatory_other_analyses='All12 paired contrasts x2sources x2updates x2policies x2reference counts, long-short and density interactions, dose/learning/exposure/cost views, alignment-fit/check movement as registered in science-v1. Full consumer-specific adapters are independently bound before production admission.'))
    return path


def prepare():
    inv=inventory()
    paths=set((REPO/'basemap').rglob('*.py'))
    for relative in ['experiments/benchmark_20261019','experiments/scale_explained_20261026','experiments/universality_capacity_20261028']:
        paths.update((REPO/relative).glob('*.py'))
    paths.update([REPO/'experiments/universality_capacity_20261029/scheduler_v3.py',REPO/'experiments/sandbox/image_map_pipeline.py',REPO/'experiments/sandbox/knobs_2m.py'])
    paths.update(RUNTIME/p for p in ['common.py','durable_common.py','operations_v2.py','sources.py','canonical_input.py','graphs.py','prepare_cost.py','test_operations_v2.py'])
    bindings=[bind(p) for p in sorted(paths) if p.is_file()]
    target=ROOT/'registrations/phase-a-targets-v1.json'
    inherited=read(PREV/'registrations/U0-support-graphs-v4.json')
    immutable(target,dict(status='registered_conditional_cost_only_candidates',experiment_id='SB-A-2M-target-candidates-v1',created_utc=now(),
        source=bind(RUNTIME/'graphs.py'),sources=bindings,graph=inherited['graph'],roles=inherited['roles'],
        datasets=['openalex','monet'],support=2000000,role='train_A_2000000',
        candidate_reuse='Full actual2M graph/fuzzy targets may be accepted only by later independently reviewed complete production admission. Conditional reuse is hash-qualified and charged once to phaseA. No pilot model may initialize production.',
        gates_unchanged=True,source_arithmetic='One-thread canonical neural-environment reader; all MONET row digests verified before cuVS; anonymous shared memory only.'))
    roster=[]
    for ds in ['openalex','monet']:
        roster += [dict(id=f'A-cost-graph-{ds}-v1',component='actual2M graph',gpu=True,seconds=300 if ds=='openalex' else 1450,
                        host_gib=30,new_disk_gib=.25,retained_gib=.23),
                   dict(id=f'A-cost-fuzzy-{ds}-v1',component='actual2M fuzzy targets and component/degree audit',gpu=False,seconds=600,
                        host_gib=16,new_disk_gib=.72,retained_gib=.69)]
        for width in [1024,2048]:
            roster.append(dict(id=f'A-cost-fit-{ds}-w{width}-v1',component='full2M resident train/optimizer/rank refresh/observer/export/checkpoint/canonical projection timings',
                gpu=True,seconds=300 if ds=='openalex' else 1200,host_gib=30,new_disk_gib=3,retained_gib=.004))
        roster.append(dict(id=f'A-cost-score-{ds}-v1',component='full4M trained-map calibration index/rank/density; tied/clustered synthetic stress;100k-row canonical source gather',
            gpu=False,seconds=1800,host_gib=8,new_disk_gib=.05,retained_gib=.004))
    roster.append(dict(id='A-cost-archive-v1',component='cold exact resume archive compression/decompression, hashes and physical peak',
        gpu=False,seconds=600,host_gib=4,new_disk_gib=2,retained_gib=.004))
    for v in roster:v.update(workers=1,library_threads=1,cpu_seconds_bound=v['seconds']+100,gpu_seconds_bound=v['seconds']+50 if v['gpu'] else 0)
    assert sum(v['gpu_seconds_bound'] for v in roster)<=7200 and sum(v['cpu_seconds_bound'] for v in roster)<=21600
    reg=ROOT/'registrations/phase-a-cost-tranche-v1.json'
    immutable(reg,dict(status='registered_cost_only_tranche_target_substage_pending_review',experiment_id='SB-A-fullsize-cost-v1',created_utc=now(),
        scientific_registration=bind(ROOT/'registrations/phase-a-science-v1.json'),scorer_inventory=bind(inv),target_registration=bind(target),
        first_qualification_review=bind(ROOT/'reviews/controls-first-qualification-review-v1.json'),
        qualification_tranche=dict(id='A-fullsize-cost-v1',ordinal=2,phase='A',prospective_cost_only_continuation=True,
            gpu_seconds_cap=7200,cpu_seconds_cap=21600,wall_seconds_cap=28800,workers_cap=4,host_gib_cap=32,device_gib_cap=27,
            scratch_gib_cap=6,retained_receipts_mib_cap=64,retained_artifacts_gib_cap=2,
            owned_scratch_directories=[str(ROOT/'phase-a')]),
        complete_measurement_roster=roster,sources=bindings,
        targets_only_substage='Only4 target specs are presently implemented/bound for independent review. Remaining cost tasks retain this fixed scope and bounds but need their own exact adapter/spec review before queue admission. No production job is authorized by this registration.',
        measurement_design=dict(training='Each of4cells exercises2M data,actualfuzzy graph,full16384batch,two1024-step steady windows after128warm updates;2176 total pilot updates under650874LR horizon;accelerated1024refresh interval measured separately;curve/checkpoint/export path. Pilotweights discarded.',
            scorer='Both sources: calibration1024 only, full4M inherited trained reference coordinates at both widths; synthetic4M tied/clustered stress. No development quality used in admission. Measure100k source-row gather bound for6656x15 diagnostic.',
            archives='Use hashed pilot exact-resume checkpoint after trainer exit; measure compression+read/decompression with simultaneous input/output copies, then retire scratch.',
            forecast='All four complete650874 trajectories, projection of8M references per source across4states,32 new profiles, all mandatory analysis consumers and8CPUh protected closeout. Apply>=1.25 variable headroom and explicit fixed costs; bounded measured critical path<=96h from first numerical. No assumed unmeasured path.'),
        prior_basis=dict(openalex_4M_graph_seconds=92.0924,monet_4M_graph_seconds=517.2498,
            caveat='Inherited graph measurements used different thread allocations. They set only bounded cost-probe stops, never production admission.',
            current_monet_20k_one_thread_windows_seconds=[6.607780,7.261441],current_openalex_20k_seconds=[.219162,.268023],
            first_synthetic_wide128_plain_seconds=2.8268),
        simultaneous_memory_inventory=dict(graph='5.72GiB shared canonical input; sortedrole/selectors/source maps and worker buffers; CuPy full2M input+NNDescent/rerank/exactaudit working sets. Reserve30GiB totalhost/27GiB fulldevice, sample.5s and allocator witnesses.',
            fuzzy='knn240MB;UMAP input384MB;CSR/COO/conversion/components/degree/npz writes. Reserve16GiB host; <=.72GiB additional disk.',
            training='2M canonical host+GPU source;completeedge/sampler/rank/permutation/exposure;fullbatchactivations+optimizer/scaler;CPUcheckpointcopies;two rolling checkpoints+exports. Reserve30GiBhost/27GiBdevice/3GiBlive disk.',
            scorer='4M2D savedcoordinates, FP64tree/index/rank scratch,fulltruthties,calibrationrows,100ksourcegather.8GiBhost. No whole reference source-gather cache.',
            concurrency='Disjoint write scopes and max4workers32GiBhost. Graph/train30GiB serialize against16/8GiB fuzzy/scorer; independent CPU work admitted only if combined caps fit.'),
        retained_plan='Two graph/fuzzy candidates<=1.84GiB plus<=.024GiB cost reports;pilotmodelweights/checkpoints retire only after named archive measurements. Combined physical<=6GiB scratch+64MiB records. No predecessor deletions assumed.',
        stopping='One prospective tranche only; finite task and aggregate caps; no automatic retries. Invalid, exhausted or incomplete measurement leaves production unadmitted and controls unfinished. Targets do not confer production status. Architecture budgets remain untouched.'))
    for v in roster:
        if v['component'].startswith('actual2M'):
            ds=v['id'].split('-')[3];mode='build' if v['gpu'] else 'fuzzy'
            folder=ROOT/'phase-a/graphs'/f'{ds}-A-2000000-v1'
            output=folder/('graph.json' if v['gpu'] else 'fuzzy.json')
            spec=dict(id=v['id'],phase='A',kind='qualification',tranche_id='A-fullsize-cost-v1',registration=bind(reg),
                sources=bindings,workers=1,library_threads=1,gpu=v['gpu'],seconds=v['seconds'],memory_gib=v['host_gib'],
                device_gib=27 if v['gpu'] else 0,new_disk_gib=v['new_disk_gib'],retained_gib_bound=v['retained_gib'],
                cpu_seconds_bound=v['cpu_seconds_bound'],gpu_seconds_bound=v['gpu_seconds_bound'],sample_seconds=.5,
                disk_paths=[str(folder)],outputs=[str(output)],
                argv=['/data/latent-basemap/cuml-env/bin/python' if v['gpu'] else PYTHON,'-m',MODULE+'.graphs',mode,ds,'2000000'],
                dependencies=[] if v['gpu'] else [dict(path=str(folder/'graph.json'),status='complete')])
            immutable(ROOT/'specs'/(v['id']+'.json'),spec)
    return reg


if __name__=='__main__':print(prepare())
