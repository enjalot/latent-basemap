"""Bind remaining cost adapters; no automatic queue admission."""
from .durable_common import *


def prepare():
    tranche=ROOT/'registrations/phase-a-cost-tranche-v1.json';r=read(tranche)
    sources={b['path']:b for b in r['sources']}
    for name in ['cost_fit.py','cost_score.py','prepare_measurements.py','admit.py']:
        b=bind(RUNTIME/name);sources[b['path']]=b
    sources=list(sources.values())
    fits=ROOT/'registrations/phase-a-cost-fit-v1.json'
    immutable(fits,dict(status='registered_pending_independent_adapter_review',experiment_id='SB-A-cost-fit-v1',created_utc=now(),
        tranche=bind(tranche),sources=sources,roster=[dict(dataset=ds,width=w,support=2000000,dimension=2,seed=42) for ds in ['openalex','monet'] for w in [1024,2048]],
        successful_updates=2176,lr_horizon=650874,steady_windows=[[128,1152],[1152,2176]],refresh_period=1024,production_refresh_period=29813,
        math='Same production constructor, full16384batch, complete actual2M source graph, sampler, optimizer/scaler/exposure, fixed rank-direction streams. Accelerated refresh is only a path-cost stress; its weights are discarded. Synchronization and monotonic observations do not consume RNG.',
        observation='Original fitted/calibration curve evaluator at128/2176, checkpoints every1024 and observation events, inference exports128/2176, cold inference reload and exact state SHA, fixed4096FP32 projection on16384 calibration vectors with reverse parity; warm latency1/256/4096.',
        retention='Only cost records and consumed-artifact hashes remain. Latest pilot resume checkpoint lives until its paired archive consumer validates full decompression/cold load; all scratch model/checkpoint/archive bytes then retired. Next pilot depends on prior archive receipt.',
        archive_subdivision=dict(reservation_id='A-cost-archive-v1',reason='Four sequential consumers avoid accumulating four raw pilot checkpoints and allow CPU archive work after GPU release.',
            count=4,each_seconds=125,each_cpu_seconds_bound=175,total_cpu_seconds_bound=700,
            original_reserved_cpu_seconds=r['complete_measurement_roster'][-1]['cpu_seconds_bound'],
            method='Inherited gzip level1 single-thread. Raw+compressed+restored copies, independent SHA+length check, cold CPU torch.load fullstate, hash-ledger then retire; no continuation from pilot weights.'),
        no_production_admission=True))
    scoring=ROOT/'registrations/phase-a-cost-score-v1.json'
    inherited={}
    for ds in ['openalex','monet']:
        er=read(PREV/'data'/ds/'evaluation-v1/complete.json');pr=read(PREV/'data'/ds/'projections-n4000000-v1/complete.json')
        inherited[ds]=dict(evaluation=bind(PREV/'data'/ds/'evaluation-v1/complete.json'),calibration_range=er['query_ranges']['calibration'],
            truth=bind(PREV/'data'/ds/'truth-clean-v1/complete.json'),
            models={str(w):pr['models'][f'w{w}-u650874'] for w in [1024,2048]})
    immutable(scoring,dict(status='registered_pending_independent_adapter_review',experiment_id='SB-A-cost-score-v1',created_utc=now(),
        tranche=bind(tranche),sources=sources,inherited=inherited,
        profiles='Two full4M trained maps per source (inherited4M small/wide common long checkpoint),1024 calibrationqueries only, each repeated twice for cost. Native2D/clean reference. No dev quality read for admission.',
        metrics='ExactFP64 tree/rerank, all6budgets, complete ties, inverse10/25/50/75/90, summary,2000 family bootstrap, top15 CPUFP32 source excess, compressed result-array serialization, full4M density/collision pass.',
        stress='Full4M coincident map and256 repeated clusters,4 synthetic queries each with15unit-weight truth IDs; exact expected rank/tie/recall assertions. No truncated boundary ties.',
        source_gather='100000 fixed authorized clean reference rows; upper bound for6656x15unique selected rows; byte-qualified MONET PCA, no whole source gather.',
        drift='Inherited map timing is an estimate, not a runtime guarantee for new geometry. Reserve whole remaining scoring allowance and finite per-job stops; failed/time-limited profiles remain incomplete.',
        no_production_admission=True))
    previous_archive=None
    for v in r['complete_measurement_roster']:
        if v['id'].startswith('A-cost-fit-'):
            ds=v['id'].split('-')[3];w=int(v['id'].split('-')[4][1:]);folder=ROOT/'phase-a/cost-fits'/f'{ds}-w{w}-v1'
            deps=[dict(path=str(ROOT/'jobs'/f'A-cost-fuzzy-{ds}-v1/receipt.json'),status='complete')]
            if previous_archive:deps.append(dict(path=str(ROOT/'jobs'/previous_archive/'receipt.json'),status='complete'))
            s=dict(id=v['id'],phase='A',kind='qualification',tranche_id='A-fullsize-cost-v1',registration=bind(tranche),sources=sources,
                workers=1,library_threads=1,gpu=True,seconds=v['seconds'],memory_gib=v['host_gib'],device_gib=27,
                new_disk_gib=v['new_disk_gib'],retained_gib_bound=v['retained_gib'],cpu_seconds_bound=v['cpu_seconds_bound'],gpu_seconds_bound=v['gpu_seconds_bound'],
                sample_seconds=.5,disk_paths=[str(folder)],outputs=[str(folder/'cost.json')],
                argv=[PYTHON,'-m',MODULE+'.cost_fit','run',ds,str(w)],dependencies=deps)
            immutable(ROOT/'specs'/(s['id']+'.json'),s)
            previous_archive=f'A-cost-archive-{ds}-w{w}-v1'
            a=dict(s,id=previous_archive,reservation_id='A-cost-archive-v1',gpu=False,seconds=125,memory_gib=4,device_gib=0,
                new_disk_gib=2,retained_gib_bound=.001,cpu_seconds_bound=175,gpu_seconds_bound=0,
                outputs=[str(folder/'archive-cost.json')],argv=[PYTHON,'-m',MODULE+'.cost_fit','archive',ds,str(w)],
                dependencies=[dict(path=str(ROOT/'jobs'/s['id']/'receipt.json'),status='complete')])
            immutable(ROOT/'specs'/(a['id']+'.json'),a)
        if v['id'].startswith('A-cost-score-'):
            ds=v['id'].split('-')[3];folder=ROOT/'phase-a/cost-scores'/ds
            s=dict(id=v['id'],phase='A',kind='qualification',tranche_id='A-fullsize-cost-v1',registration=bind(tranche),sources=sources,
                workers=1,library_threads=1,gpu=False,seconds=v['seconds'],memory_gib=v['host_gib'],device_gib=0,
                new_disk_gib=v['new_disk_gib'],retained_gib_bound=v['retained_gib'],cpu_seconds_bound=v['cpu_seconds_bound'],gpu_seconds_bound=0,
                sample_seconds=.5,disk_paths=[str(folder)],outputs=[str(folder/'cost.json')],
                argv=[PYTHON,'-m',MODULE+'.cost_score','run',ds],dependencies=[])
            immutable(ROOT/'specs'/(s['id']+'.json'),s)
    return dict(fit_registration=bind(fits),score_registration=bind(scoring))


if __name__=='__main__':print(prepare())
