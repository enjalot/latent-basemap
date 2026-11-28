"""Admission for the owner's 36-hour first Universality and Capacity batch."""
from .common import *
import shutil
import subprocess


def main():
    for root in (ROOT, SECONDARY):
        for name in ('registrations','reports','audits','data','fits','graphs','figures','accounting','specs','queue','jobs','code'):
            (root/name).mkdir(parents=True,exist_ok=True)
    DOCS.mkdir(parents=True,exist_ok=True)
    (DOCS/'evidence').mkdir(exist_ok=True)
    predecessor=Path('/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/round2-closeout-v1.json')
    close=read(predecessor)
    assert close['campaign_status']=='round2_closed' and all(close['ceiling_checks'].values())
    coordination=read(LABS/'coordination/gpu-basemap-design-space.json')
    assert not coordination['current'] and not coordination['pending']
    services={}
    for unit in ['basemap-design-space.service','basemap-design-space-round2.service']:
        services[unit]={k:subprocess.run(['systemctl','--user',k,unit],capture_output=True,text=True).stdout.strip() for k in ['is-active','is-enabled']}
        assert services[unit]['is-active']!='active'
    policy=LABS/'guides/plan-basemap-universality-capacity-20261027.md'
    cap=dict(gpu_stage_hours_cap=34,cpu_core_hours_cap=864,cpu_threads_total_cap=24,
             host_memory_job_aggregate_gib=96,host_available_floor_gib=20,vram_cap_gib=30,
             new_disk_bytes_cap=20*GIB,initial_working_disk_bytes_cap=20*GIB,
             data_free_floor_gib=60,root_free_floor_gib=20,paid_cloud_budget_usd=0)
    immutable(ROOT/'campaign.json',dict(schema='basemap-universality-capacity-batch1-v1',
        name='Basemap Universality and Capacity — first 36-hour batch',
        authorization='Owner October28: switch to the capacity and universality plan; complete as much as possible in the next36hours, then check in and schedule the next batch. No authority beyond this batch.',
        start_utc='2026-10-28T01:03:20+00:00',deadline_utc='2026-10-29T13:03:20+00:00',
        new_fit_cutoff_utc='2026-10-29T11:03:20+00:00',new_work_cutoff_utc='2026-10-29T12:33:20+00:00',
        clock_policy='Anchored to the first recorded clock after the request; preparation counts and does not reset the36-hour clock.',
        resources=cap,closeout_reserve=dict(cpu_core_hours=12,disk_gib=.5,gpu_stage_hours=0),
        plan=bind(policy),handoff=bind(LABS/'guides/handoff-basemap-universality-capacity-20261027.md'),
        evaluation_framework=bind(LABS/'guides/basemap-exploration-evaluation.md'),
        predecessor_closure=bind(predecessor),entry_page=str(DOCS/'README.md'),
        source=bind(__file__),artifact_roots=[str(ROOT),str(SECONDARY)],
        resource_policy='New batch only:34GPU-stage hours,864CPU-core hours,20GiB allocated total. Plan420/6000 are outer planning ceilings, not a target or an extension. Both data volumes keep60GiB free; root20GiB. Failed attempts, graph/target construction, projection, scoring and preparation count. Inherited artifacts/costs remain separate. No cloud.',
        storage_policy='Primary metadata/results on data2; graphs/checkpoints may use data. Per-volume growth reserved before admission. No new full-corpus embedding copies. Only this campaign verified reconstructible scratch may be retired, with receipts; previous campaigns stay intact.',
        stop_policy='Every job must fit its worst-case bound before the relevant completion cutoff. Full fits finish by hour34; evaluation by35.5. Save resumable state throughout. At36hours close this batch operationally and prepare progress/next-cost report. Unfinished cells remain resource limited, never scientific negatives.',
        scientific_policy='U0 gates affected measurements/data only. Full650874-successful-update common schedules;323102 prefixes and dose checkpoints; meaningful learning curves. No short proxy substitutes for main matrix. Fixed exploratory margins, no promotion. Preserve everyU0-U8 completion requirement in the open-question ledger.',
        role_policy='Existing corpora only. Identity-only access to inherited protected role metadata is allowed for exclusion. Never open predecessor fresh numerical outcomes/reserve. New confirmation metadata selected and sealed before fits; confirmation outcomes not admitted in batch1.',
        prior_owner_preference='Prior round preferred cross-dataset idea testing over replication. Batch1 prioritizes two-space capacity/support contrasts; U1/U8 replication remains required for the full plan and separately reported pending, not silently removed.',
        no_subagent_delegation=True))
    free={p:shutil.disk_usage(p).free for p in ['/','/data','/data2']}
    assert free['/']>20*GIB and min(free['/data'],free['/data2'])>60*GIB
    immutable(ROOT/'audits/predecessor-and-admission-v1.json',dict(status='complete',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),predecessor=bind(predecessor),services=services,
        own_previous_coordination=bind(LABS/'coordination/gpu-basemap-design-space.json'),free_bytes=free,
        scientific_reconciliation={
          'historical_draws':'Similar old0.1%-budget means do not imply geometric stability. Corrected alignedRMS/radius:MiniLM.681–.887,CLIP.620–.650; incomplete historical exact-truth/family certification.',
          'scale_explained':'2M/4M gain depends on work, schedule and negative window. New matrix uses common650874 schedule and successful-update refresh clock; old fits do not match new supports and are not substituted.',
          'design_space':'Teacher students near constrained coordinate floors still retrieve poorly; local/global competition and target incompatibility precede larger students. Short-time propagation contaminated by arbitraryID self-atom, time16 utility unresolved. Direct source-neighborhood architecture questions remain independent.',
          'density':'September four frozen3D heads lose tight retrieval at103.8M; not a training-capacity contrast. Recompute truth by tier and retain fixed-target competition separately.'},
        inherited_cost_scope='Prior DesignSpace aggregate3.387611339GPU-stage h/19.000876438CPU-core h; not charged again. Existing embeddings/PCA/identity sidecars and historical graphs are separately bound dependencies; unavailable original embedding costs remain unknown. New scans, graphs and fits charged here.',
        protected_outcomes_opened=False))
    write(LABS/'coordination/gpu-basemap-universality-capacity.json',dict(agent='basemap-universality-capacity',updated=now(),current=[],pending=[],requests=[],responses=[],notes='Owner-authorized36-hour batch; U0 preparation. Predecessor closed. Exclusive jobs use dual legacy locks and OFD lease.'))
    immutable(ROOT/'accounting/preparation-v1.json',dict(id='initial-review-and-registration',category='preparation',card='U0',cpu_seconds=900,gpu_stage_seconds=0,basis='Conservative15CPU-minute allowance for initial shell inspections, source copying, registration and documentation; numerical children have separate measured receipts.'))
    documents={
      'README.md':'''# Basemap Universality and Capacity

**First batch active:** October27,9:03p.m. to October29,9:03a.m. Eastern (October28 01:03–October29 13:03UTC). The owner authorized36hours of progress, followed by a check-in and a separately scheduled next batch. This is a partial execution of the many-day plan.

[Research report](report.md) · [Hypothesis/register](register.md) · [Learning journal](journal.md) · [Daily digest](daily-2026-10-28.md) · [Capacity table](capacity-table.csv) · [Open questions](open-questions.md) · [Operations/resources](operations.md) · [Evidence manifest](evidence/manifest.json)

The first batch prioritizes adequate full-length fits across OpenAlex DenseOn768 and MONET DINO PCA768. Data support, parameter count, work, output dimension and reference density remain separate axes. Initial work audits populations, measures throughput and qualifies learning-curve/resume instrumentation before admitting the main roster. U0–U8 requirements stay visible even where36hours cannot complete them.

[Dated scientific plan](../../../guides/plan-basemap-universality-capacity-20261027.md) · [Handoff](../../../guides/handoff-basemap-universality-capacity-20261027.md) · [Completed predecessor](../basemap-design-space/round2/README.md)

Runtime: `gsv:/home/enjalot/code/latent-basemap/experiments/universality_capacity_20261028/`. Artifacts: `gsv:/data2/latent-basemap-research/universality-capacity-20261028/` and `gsv:/data/latent-basemap/sandbox/universality-capacity-20261028/`. Local resources only. Limits:34GPU-stage hours,864CPU-core hours,20GiB new storage,60GiB free on each data volume. The36-hour clock includes preparation; it will not be extended silently.
''',
      'register.md':'''# Hypotheses and follow-up register

Batch1 is exploratory. Every result reports validity, mechanism, utility and promotion separately; promotion is not assessed. New hypotheses/repairs receive new immutable identities. No quality outcomes exist yet.

| Card | Question and controls | Batch1 disposition / dependencies |
|---|---|---|
| U0 | Can roles be family/exact-vector disjoint, historical geometry interpreted correctly, measurements qualified, and full fits afforded? | Admitted preparation; audit, fixtures and per-width cost calibration precede affected main jobs. |
| U1 | Are draw means, geometry and query failures interchangeable? Same-seed across A/B/C; independent42/43/44 fits, pinned UMAP42/43. | Reserve disjoint roles now. Full crossed blocks pending; first-batch capacity breadth takes priority under the owner's exploratory preference. No fit-robustness claim from one seed. |
| U2 | Does n×P at matched W change useful quality, and are curves still improving? | Primary first-batch execution. Start outcome-blind with1M/4M at widths1024/2048 in both spaces, then admit large-width matched contrasts if calibrated remaining cost permits. All650874 updates,323102 prefixes, dose checkpoints and10/25/50/75/100% diagnostics. Exact roster frozen after throughput calibration, before candidate outcomes. |
| U3 | Does the graph/locality or negative sampler change the n intervention? | Audit graph recall/radii/degrees, sampled ranks, exposure and refresh clock with U2. Changed-window/variable-k fits conditional on available time; never block U4. |
| U4 | Is larger network capacity different from higher output dimension/target learnability? | Qualify output heads; one matched4M/16D comparison across both spaces can be admitted after the core capacity contrasts. Current teacher failures justify no unchanged larger distillation fit. |
| U5 | Which rare or distant regions does random sampling miss? | Source-defined cohorts and exposure profiles now. Balanced/withheld replacement fits pending unless enough time remains for matched work. Metadata gaps constrain semantic claims. |
| U6 | Does reference competition defeat fine resolution? | Freeze clean/serving reference roles and dense-query subset now. Exact1M/4M evaluation first; largest-corpus scan admitted only after a measured256-query cost forecast. Full100M remains required for full-plan completion. |
| U7 | Which model/task/quality operating ranges are supported? | Maintain parameter/byte/latency and requirement curves; initial capacity table explicitly pending. Risk predictors require calibration-only fitting and untouched evaluation. |
| U8 | Does a central boundary survive draws/fits and confirmation; can it predict8M? | Reserve MONET8M A extension and future confirmation metadata now. Outcome opening/large replication not admitted in batch1. No beyond4M sufficiency claim without the8M check. |

Frozen interpretation margins:0.005 absoluteB15 useful change/equivalence band;10% relation-error reduction;20% cost reduction. Exploratory retention flags:−0.005 at broader recall budgets, +0.01 zero-recovery rate, +10%p95 source-distance excess; these are profile flags, not promotion gates. Family-paired95% descriptive intervals, with full registered contrast counts and separate draw/fit uncertainty. Confirmation requires a later frozen contrast family/multiplicity rule. Viewer displacement is reported as full radius-normalized curves; no numerical stability pass is invented before control geometry.

Optimization trigger: last-quarter relation-error improvement>1% orB15 gain>0.001 means optimization potentially unfinished. At most three preregistered LR candidates per width on calibration-only data, and one matched-pair longer continuation per space at most2×Wlong; forecast and new identity required. No unchanged open-ended sweep. Full training versus validation curves and support/exposure counts accompany the endpoints.
''',
      'report.md':'''# What model capacity supports

No new quality conclusion yet. This36-hour batch establishes the population and measurement contract, then executes as much of the full-length capacity/support plan as fits. Completion of a queue will not imply completion of the scientific plan.

## Population generalization
Pending new family-disjoint roles and identical-reference fitted/unseen comparisons.

## Draw interchangeability
Historical mean similarities remain conditional on old metrics and three draws; crossed new fits pending.

## Geometric reproducibility
Historical normalized residuals are substantial, despite small unnormalized Procrustes deviations. New heldout alignment and neighbor/error agreement pending.

## Coverage
Source-defined cohorts, inclusion probabilities and actual supervision are being registered.

## Distribution transfer
Fixed-size withheld-group controls are required by U5 and not yet run.

## Density robustness
Small-reference quality does not establish100M browsing quality. Clean unseen-reference and serving-population ladders remain separate.

## Capacity efficiency
The widths1024/2048/4096 are specified as3.545M/12.596M/47.212M parameters; instantiated counts and throughput must pass U0. Full650874-update curves are required. No smaller proxy fit will stand in for them.

## Operational reliability
Application capacity rows will name population, dimensions, training/work, reference count, quality/tails, uncertainty, bytes and latency. Unsupported ranges remain explicit.
''',
      'journal.md':'''# Learning journal

## 2026-10-28 — Batch admitted after predecessor closure

What did we test? No new quality experiment yet; audited the plan, predecessor closure and available resources. What changed? The owner switched to a36-hour capacity/universality batch. What did we learn? The full plan forecasts21days and420GPU-stage hours; its main neural endpoints require650874successful updates, not short students. How certain? This is documented execution scope and historical evidence, not a new empirical result. What remains? Eligible disjoint role construction, exact per-width costs and a feasible main roster. Distinguishing observation: U0 throughput/exposure and identity audits determine which full contrasts can finish. Spending: preparation allowance recorded; numerical stages will have measured receipts.
''',
      'daily-2026-10-28.md':'''# October28 daily digest

The36-hour first batch is active. Changed conclusion: no new capacity result yet; predecessor failures do not justify scaling incompatible teacher targets. Direct source-neighborhood capacity is independent. Main uncertainty is how many complete learning curves fit after population/measurement qualification. Budgets are ceilings, with20GiB new storage and both60GiB floors preserved. Next: audit roles, qualify measurements/resumption and calibrate widths, then freeze a two-space main roster. Live spending and jobs are in [operations](operations.md).
''',
      'open-questions.md':'''# Open questions and next-batch work

All U0–U8 questions remain scientifically open at admission. Batch1 prioritizes full learning curves and two-space support×capacity contrasts. The complete1M crossed draw/seed block, all24size/width endpoints, pinned UMAP comparisons, target-radius and absolute-window controls,8/16D capacity controls, coverage/withheld fits, full MONET density, reliability, fresh confirmation and the8M support prediction are not silently waived. At check-in this file will distinguish completed evidence from partial, invalid and resource-limited cells and provide measured missing-cost estimates.

The previous teacher coordinate floors justify stopping unchanged student scaling within those tested targets; they do not reject global teachers. Propagation target learnability and geometry utility remain different. Historical full-density collapse is not a test of new larger-capacity heads.
''',
      'capacity-table.csv':'encoder,model_id,parameters,weight_bytes,training_rows,training_families,successful_updates,unique_anchors,unique_positive_endpoints,unique_negative_endpoints,output_dimensions,reference_rows,query_role,task,B15,B250,B2000,zero_B15,query_uncertainty,draw_seed_scope,insertion_latency_ms,status,limitation\n',
    }
    for name,content in documents.items():
        target=DOCS/name
        if not target.exists():target.write_text(content)
    write(DOCS/'evidence/manifest.json',dict(schema='universality-capacity-evidence-index-v1',status='active',campaign=bind(ROOT/'campaign.json'),admission=bind(ROOT/'audits/predecessor-and-admission-v1.json'),registrations=str(ROOT/'registrations'),job_receipts=str(ROOT/'jobs'),reports=str(ROOT/'reports'),code_objects=str(ROOT/'code/objects'),cost_ledger=str(ROOT/'accounting'),confirmation_outcomes_opened=False))
    print(str(DOCS/'README.md'))


if __name__=='__main__':main()
