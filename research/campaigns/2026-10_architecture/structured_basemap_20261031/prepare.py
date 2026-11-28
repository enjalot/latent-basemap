"""Prospective registration, with no numerical task launched by this module."""
from .common import *
import sys


def science():
    original=read(PREV/'registrations/U2-capacity-support-v1.json')
    contracts={name:bind(PREV/'registrations'/(name+'.json')) for name in [
        'U2-capacity-support-v1','U2-evaluation-panels-v1','U2-projection-v2',
        'U2-quality-profiles-v1','U2-paired-contrasts-v1','U0-support-graphs-v4']}
    roles={ds:read(PREV/'data'/ds/'roles.json') for ds in ['openalex','monet']}
    cells=[dict(id=f'{ds}-A2000000-w{w}-d2-s42',dataset=ds,n=2000000,actual_n=roles[ds]['records']['train_A_2000000']['rows'],
                width=w,dimension=2,seed=42,stop_update=650874,short_update=323102,dose_update=323102,
                parameter_count={1024:3545346,2048:12595714}[w]) for ds in roles for w in [1024,2048]]
    assert all(c['actual_n']==2000000 for c in cells)
    profiles=[]
    for ds in roles:
        for n in [1000000,2000000,4000000]:
            for w in [1024,2048]:
                for u in [323102,650874]:
                    for policy in ['clean','serving']:
                        for refs in [1000000,4000000]:
                            name=f'{ds}-n{n}-w{w}-u{u}-{policy}-r{refs}'
                            p=(ROOT/'phase-a' if n==2000000 else PREV)/'scores'/(name+'.json')
                            profiles.append(dict(id=name,dataset=ds,support=n,width=w,update=u,policy=policy,references=refs,
                                role='new' if n==2000000 else 'inherited_exposed_development',
                                receipt={'path':str(p)} if n==2000000 else bind(p)))
    assert len(profiles)==96
    order=[(n,w) for n in [1000000,2000000,4000000] for w in [1024,2048]]
    contrasts={}
    for a,b in [(1000000,2000000),(2000000,4000000),(1000000,4000000)]:
        for w in [1024,2048]:
            contrasts[f'support_{a}_{b}_w{w}']=[int((n,ww)==(b,w))-int((n,ww)==(a,w)) for n,ww in order]
        contrasts[f'width_support_interaction_{a}_{b}']=[(int(n==b)-int(n==a))*(1 if w==2048 else -1) for n,w in order]
    for n in [1000000,2000000,4000000]:
        contrasts[f'width_at_{n}']=[int(nn==n)*(1 if w==2048 else -1) for nn,w in order]
    path=ROOT/'registrations/phase-a-science-v1.json'
    immutable(path,dict(status='registered_scientific_comparison_pending_measured_admission',experiment_id='SB-A-2M-controls-v1',
        created_utc=now(),amendment=bind(DESIGN/'required-2m-controls-20261031.md'),inherited_contracts=contracts,
        inherited_audit=bind(ROOT/'reviews/controls-inherited-audit-v1.json'),cells=cells,
        training_roles={ds:dict(manifest=bind(PREV/'data'/ds/'roles.json'),record=roles[ds]['records']['train_A_2000000']) for ds in roles},
        construction=original['construction'],
        operational_adaptations='One numerical-library thread per worker; new isolated namespace and bounded supervisor. Byte-qualified original source arithmetic and unchanged training/scoring math. Resume must preserve all optimizer/scheduler/scaler/sampler/RNG/observation state.',
        source_targets='Two actual2M k15 source graphs, NNDescent degree64/intermediate128/max20/threshold.001 and exact256-query FP32 source qualification mean>=.95,p10>=.90; rerank on normalizedFP32 source. Original pinned UMAP0.6 fuzzy construction. No4M graph slicing.',
        data_roles='Only previously exposed development/fitted/calibration queries and existing training/reference roles. Confirmation remains sealed. No selection of query families or model checkpoints after outcomes.',
        profiles=profiles,new_profiles=32,inherited_common_profiles=64,
        learning='Retain original10/25/50/75/100% observations, short323102 and dose323102. Compare full inherited curves, dose checkpoints and exposure with same panels; do not treat duplicate2M dose as an additional fit.',
        projection='All8 new inference states on frozen6656-query pack, alignment-fit/check and exact clean/serving4M reference identities. FP32 fixed4096 padded batches/noTF32; parity and warm timing on full calibration16384. 1M references are exact prefixes. No full-corpus projection.',
        arithmetic='Reuse original CUDA-FP32 source truth; exact FP64 tree map ranks on saved GPU-FP32 projections. Full fractional boundary ties and family exclusions. Preserve inherited source-excess CPU-FP32 rowwise arithmetic distinction. Do not mix later density CPU-FP64 truth into these contrasts.',
        contrast_order=order,contrasts=contrasts,
        contrast_roster='12 contrasts for each source x short/long x clean/serving x1M/4M reference; all available registered cohorts. Also long-minus-short for each6-cell matrix, support-reference interactions, original dose views. Do not conflate training-support growth with reference-density growth.',
        uncertainty='2000 paired family bootstrap resamples, seed271028, conditional on fixed fit/support; preserve inherited pointwise95% intervals, no multiplicity/promotion/discovery-count inference.',
        geometry='Reflected similarity fitted on16384 alignment-fit only; native/aligned radius-normalized displacement and15-neighbor overlap on independent16384 check. Each9 support/width pair x2 checkpoints x2sources; add within-cell long-minus-short.',
        complete_profile='All B15/B250/B2000 and .01/.1/1% budgets; zero recovery, inverse10/25/50/75/90 and unreachable; coverage/excluded/eligible-missed; region/cohort source excess; density/collision/rank ties; movement; full projection/serving/training/source construction costs; exposure and graph mass. Endpoint arrays or inference checkpoints alone do not satisfy completion.',
        four_decisions=['implementation_validity','mechanism_evidence','application_utility','promotion_readiness'],
        gates=original['gates'],scientific_stopping='All four full650874 trajectories and all mandatory analyses required. No shortened fallback or borrowing architecture hours. Invalid/underexposed/work-limited remains unresolved; narrow negatives never reject a family.',
        resource_authority=bind(ROOT/'ledger.json'),
        resource_caps=dict(gpu_stage_hours=16,cpu_core_hours=180,protected_closeout_cpu_hours=8,workers=4,library_threads=1,host_gib=32,device_gib=27,retained_gib=6,physical_gib=9),
        production_admission='Entire path measured at intended one-thread concurrency, >=1.25 variable headroom plus separately measured fixed costs; finite critical-path wall stop <=96h from first numerical task; independent registration review before production. Reconstruct/reproject retired arrays only when a named consumer requires them.',
        completion_barrier='Versioned controls-completion and independent passed review, all cell/scorer/contrast/learning/resource/artifact inventories valid, no live control jobs; then record consequences and begin B automatically with its separate48GPUh/240CPUh.'))
    return path


def first_probe(revision='v2'):
    science_path=ROOT/'registrations/phase-a-science-v1.json';assert science_path.exists()
    sources=set(RUNTIME.glob('*.py'))
    sources.update((REPO/'basemap').rglob('*.py'))
    for relative in ['experiments/benchmark_20261019','experiments/scale_explained_20261026','experiments/universality_capacity_20261028']:
        sources.update((REPO/relative).glob('*.py'))
    sources.update([REPO/'experiments/universality_capacity_20261029/scheduler_v3.py',REPO/'experiments/sandbox/image_map_pipeline.py',REPO/'experiments/sandbox/knobs_2m.py'])
    paths=[p for p in sorted(sources) if p.is_file()]
    registration=ROOT/'registrations'/('phase-a-qualification-'+revision+'.json')
    immutable(registration,dict(status='registered_cost_and_validity_only',experiment_id='SB-A-qualification-'+revision,created_utc=now(),
        scientific_comparison=bind(science_path),sources=[bind(p) for p in paths],
        supersedes_before_execution=bind(ROOT/'registrations/phase-a-qualification-v1.json'),
        revision_reason='Independent review identified avoidable simultaneous fixture checkpoint storage. Stream-retire hashed, fully consumed synthetic checkpoints/inference exports; no numerical attempt or changed scientific recipe.',
        qualification_tranche=dict(id='A-first-probe-'+revision,ordinal=1,phase='A',gpu_seconds_cap=360,cpu_seconds_cap=3600,wall_seconds_cap=1800,
            workers_cap=2,host_gib_cap=8,device_gib_cap=27,scratch_gib_cap=1,retained_receipts_mib_cap=64,
            owned_scratch_directories=[str(ROOT/'phase-a'/('qualification-'+revision))]),
        data='First40000 rows of each exact2M training role for canonical reader; synthetic8192x768 for training; inherited fitted/calibration learning panels for observation. No development quality outcome used.',
        endpoints=['MONET exact per-row frozen FP16 PCA digests under one-thread originalNumPy arithmetic','Two reader rate windows per source',
            'Wide2048 fullbatch16384 plain/observed/prefix/resumed128-update synthetic trajectory; bitwise weights/optimizer/schedule/scaler/RNG/sampler and exposure equality',
            'Inference export/reload and original learning-curve callback RNG preservation'],
        limitations='Not production admission, not full2M graph/training/scorer memory liveness or a long-horizon rate estimate.',
        failure='No automatic numerical retry; immutable failed receipt charged. One separately registered measured cost-only tranche may follow within controls envelope. Scratch fixture states discarded after validation; never used as production initialization.'))
    specs=[]
    for ds in ['openalex','monet']:
        specs.append(dict(id=f'A-qual-reader-{ds}-{revision}',argv=[PYTHON,'-m',MODULE+'.qualification','reader',ds,revision],gpu=False,
            seconds=600,memory_gib=3,device_gib=0,new_disk_gib=.001,outputs=[str(ROOT/'reports'/f'qualification-reader-{ds}-{revision}.json')],dependencies=[]))
    specs.append(dict(id='A-qual-resume-'+revision,argv=[PYTHON,'-m',MODULE+'.qualification','resume',revision],gpu=True,seconds=300,
        memory_gib=5,device_gib=27,new_disk_gib=.94,outputs=[str(ROOT/'reports'/('qualification-resume-'+revision+'.json'))],
        dependencies=[dict(path=str(ROOT/'reports'/f'qualification-reader-{ds}-{revision}.json'),status='complete') for ds in ['openalex','monet']]))
    for spec in specs:
        spec.update(phase='A',kind='qualification',workers=1,library_threads=1,retained_gib_bound=.002,
            tranche_id='A-first-probe-'+revision,registration=bind(registration),sources=[bind(p) for p in paths],
            cpu_seconds_bound=spec['seconds']+50,gpu_seconds_bound=350 if spec['gpu'] else 0)
        immutable(ROOT/'specs'/(spec['id']+'.json'),spec)
    # Prepared specs are not queued until independent controller review passes.
    return registration


if __name__=='__main__':print(globals()[sys.argv[1]]())
