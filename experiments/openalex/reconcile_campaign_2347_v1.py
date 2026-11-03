"""Reconcile completed late studies and the preserved fresh-replication correction."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,shutil
R=Path(__file__).parent
L=Path('/home/enjalot/code/latent-labs')
C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
    p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
stamp=datetime.now(timezone.utc).isoformat()
comparison=read(R/'comparison.json');campaign=comparison['fidelity_campaign']
assert campaign['storage_plan_gib_with_registered_followups']==374.05
for key,study in [('partial_midpoint','partial-midpoint-v1'),('placement_throughput','placement-throughput-v1')]:
    p=C/study;review=read(p/'post-completion-review-v1.json');assert review['status']=='passed'
    terminal=p/('production-terminal.json' if key=='partial_midpoint' else 'terminal.json')
    t=read(terminal);assert t['status']=='complete'
    campaign[key].update(status='complete_independently_reviewed',root=str(p),summary=str(p/'summary.json'),
        summary_sha256=sha(p/'summary.json'),review=str(p/'post-completion-review-v1.json'),
        review_sha256=sha(p/'post-completion-review-v1.json'),terminal=str(terminal),
        elapsed_seconds=t['seconds'],all_processes_actually_exited=True)
campaign['partial_midpoint'].update(result='Both fixed midpoints fail the full screen; retain2D100/3D10.',
    no_more_dose_subdivisions_admitted=True,figures=str(C/'partial-midpoint-final-figures-v1'))
throughput=read(C/'placement-throughput-v1/summary.json')
campaign['placement_throughput'].update(eight_thread_speedup={d:throughput['dimensions'][d]['median_8thread_speedup'] for d in ['2','3']},
    full_selected_dose_eight_thread_path_measured=False,all_five_update_states_and_maps_bit_exact=True)
review=C/'partial-midpoint-v1/post-completion-review-v1.json'
campaign['selected_development_maps'].update(latest_unchanged_selection_review=str(review),latest_review_sha256=sha(review))
fresh=C/'fresh-query-replication-v2';intent=C/'fresh-query-replication-intent-v2/intent.json'
campaign['fresh_query_replication'].update(status='GPU_native_replay_passed_placement_replay_running',
    root=str(fresh),code=str(C/'fresh-query-replication-code-v2'),
    preserved_failure=str(C/'fresh-query-replication-v1/qualification-terminal.json'),
    correction_intent=str(intent),correction_intent_sha256=sha(intent),
    qualification_launch=read(fresh/'qualification-launch.json'),
    native_replay=str(fresh/'native-complete.json'),native_replay_sha256=sha(fresh/'native-complete.json'),
    witness_requirement_relaxed=False,same5000_query_identities=True,new_quality_computed=False,
    shared_storage_gib=2,no_deadline_extension=True)
campaign['campaign_frontier']={'root':str(C/'campaign-frontier-figures-v3'),'endpoints':56,'studies':14,
    'review':str(C/'campaign-overview-review-v1.json'),'review_sha256':sha(C/'campaign-overview-review-v1.json'),
    'cross_study_significance_claimed':False}
campaign['cost_summary']={'path':str(C/'campaign-cost-summary-v1.json'),'sha256':sha(C/'campaign-cost-summary-v1.json'),
    'selected125M_optimization_only_hours_4threads':25381.3919109298/3600,
    'selected125M_optimization_only_hours_8threads':17429.216126630203/3600,
    'complete_delivery_ETA':False}
campaign['last_reconciled_utc']=stamp;campaign['observed_free_disk_gib']=shutil.disk_usage(C).free/2**30
snapshot=C/'next-directions-support4m-v17.json';assert not snapshot.exists()
write(snapshot,{'status':'active_progress','utc':stamp,'previous_goal_turn':'progress',
    'campaign_deadline_utc':'2026-10-18T00:25:27Z',
    'selected_maps':read(review)['selected_exploratory_development_maps'],
    'partial_midpoint':campaign['partial_midpoint'],'neural_continuation':campaign['nce_weight_continuation'],
    'throughput':campaign['placement_throughput'],'fresh_replication':campaign['fresh_query_replication'],
    'frontier':campaign['campaign_frontier'],'costs':campaign['cost_summary'],
    'storage_plan_gib':374.05,'free_disk_gib':campaign['observed_free_disk_gib'],
    'next_actions':['Finish exact3D placement replay, then recheck measured-cost admission before fresh-query production.',
        'If admitted, verify new sourceNN and exhaustive truth, score fixed7 maps, replay45-contrast family, independently audit exits and results.',
        'Complete production handoff and final campaign record through original cutoff; final5K remain sealed.'],
    'final_test_queries_used':False,'full125M_projected':False})
campaign['latest_campaign_snapshot']=str(snapshot);write(R/'comparison.json',comparison)

entry='''
## 2026-10-17, 23:47 UTC — late experiments close; fresh-query replay corrected

**Machine:** GSV · **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/partial-midpoint-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-weight-continuation-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/placement-throughput-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/fresh-query-replication-v2/`.

The fixed midpoint study completes in252.17s; all54 contrasts, six control screens, state/map hashes and process exits pass independent review. Neither endpoint changes selection. 2D125 gains only0.4560/0.3973 percentage points of original/dense B15 over2D100, below the required0.5 in both. 3D15 gains0.7240/1.2320 points over3D10 but loses0.5200 points of original B250 versus4M-affine, exceeding the0.5 retention limit. No further dose subdivision is admitted. Retain2D100/3D10, with tight recovery16.3027%/10.4120% and17.9133%/12.2013% respectively.

All four fixed neural continuations also finish and are independently audited. Their37.02-minute whole-study elapsed time includes a35.04-minute GPU stage, which includes projection and serialization and is not a utilization measurement. Both constant-weight and annealed200K NCE endpoints fail the joint native/4M/parent screen in both dimensions. Constant-weight extra dose improves tight means slightly; annealing recovers broad metrics while losing tight recovery. Model parameters reach500K cumulative updates. This does not reopen unchanged training to1M; its separate400K marginal test remains negative.

The4/8/8/4 CPU benchmark completes in612.36s. All coordinate, gain, momentum and exported FP32 arrays match exactly for five extra updates from the selected states. Median eight-thread speedup is1.2676x in2D and1.4995x in3D. Linear selected-dose optimization-only extrapolation to125,130,657 rows is7.05h serial at4threads or4.84h at8threads. This excludes source downloads, NN construction/search, native inference, affine initialization, frame setup, state I/O, export, titles and validation. The full selected dose at8threads and anchor-member policy remain unqualified. These are not complete delivery ETAs. Two timings per thread count do not define a confidence interval.

The consolidated frontier contains56 endpoints from14 audited families. Every plotted vector and the cost report's source hashes/arithmetic pass an independent overview review. Actual midpoint, NCE continuation and corrected frontier PNGs have been inspected. The supplied2D atlas remains a descriptive external comparator: its fitting membership is unknown. Reused development scores are not independent confirmation.

A separate5K query replication was registered before choosing IDs or viewing scores. Queries are sampled from the qualified pool after the first15M positions and exclude stored training/research roles; the same250K/2M reference coordinates are retained. The original attempt stops before quality because CPU native inference does not bit-match the saved GPU evaluator. A preserved successor restores the original GPU FP32/16384-row procedure and passes all16,384 old reference rows exactly in both dimensions. No parity tolerance, query identities, model, anchors, score or selection rule changes. Placement replay and subsequent production remain gated. The revised forecast uses the measured index-build portion of the earlier program, excluding its unnecessary4M graph/2M query searches; it reserves15min for fitting and8min for scoring, plus2min qualification, within the original deadlines. Both attempts share the original2GiB allowance. No fresh-query quality is available at this update.

The campaign remains active until October17,8:25PM EDT /7:25PM fixed EST. Final5K stay sealed and full125M projection remains a subsequent phase. Planned campaign storage is374.05GiB; approximately286GiB are free against the150GiB floor. The fixed maps and complete frozen artifacts remain available for handoff.
'''
for p in [L/'research/reviews/2026-10-17-openalex-local-fidelity.md',L/'logs/process/2026-10-14_openalex-denseon-preflight.md']:
    assert '23:47 UTC — late experiments close' not in p.read_text()
    with p.open('a') as f:f.write('\n'+entry)
p=L/'logs/topics/basemap.md';s=p.read_text()
topic='''
### OpenAlex, 23:47 UTC — selected maps hold; late families audited

**Machine:** GSV · **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/next-directions-support4m-v17.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/campaign-frontier-figures-v3/`.

Both midpoint placement candidates and all four NCE continuations fail their complete screens; retain2D100/3D10. The CPU throughput comparison gives1.27x/1.50x speedup at8threads with exact five-update states. Selected-dose optimization-only125M estimates are7.05h at4threads or4.84h at8; downloads/search/export are excluded. A fresh5K replication preserves its failed CPU replay and now matches the original GPU native coordinates exactly, with placement qualification still in progress. Final5K remain sealed; campaign cutoff8:25PM EDT/7:25PM fixed EST. [Detailed process record](../process/2026-10-14_openalex-denseon-preflight.md).

'''
idx=s.find('\n## 2026-10-15');assert idx!=-1
p.write_text(s[:idx]+'\n'+topic+s[idx:])
p=L/'guides/research-guide.md';s=p.read_text();a=s.index('> **OpenAlex update (2026-10-17, 23:13 UTC):**');b=s.index('\n',a)
s=s[:a]+'> **OpenAlex update (2026-10-17, 23:47 UTC):** Audited selection remains2D100/3D10 after both midpoint and all four NCE continuation screens fail. Original/dense tight recovery is16.3027%/10.4120% and17.9133%/12.2013%. Supplied2D scores15.1160%/10.3067% are descriptive external comparisons. A separate5K replication is qualifying after correcting CPU inference to the original GPU procedure; no fresh-query quality yet. Eight threads give1.27x/1.50x five-step speedups with exact outputs. Optimization-only125M estimate4.84–7.05h excludes downloads/search/export. Final5K sealed; full125M pending. Cutoff October17,8:25PM EDT/7:25PM fixed EST. See the [research review](../research/reviews/2026-10-17-openalex-local-fidelity.md) and [process log](../logs/process/2026-10-14_openalex-denseon-preflight.md).'+s[b:];p.write_text(s)
p=R/'README.md';s=p.read_text();a=s.index('## Fidelity campaign update');b=s.index('\nThe unchanged 2M neural dose branch',a)
s=s[:a]+'''## Fidelity campaign update — October 17, 23:47 UTC

The selected development maps remain2D100/3D10 after both midpoint placement
and all four neural continuation candidates fail their complete screens.
Original/dense tight recovery is16.3027%/10.4120% in2D and17.9133%/12.2013%
in3D. Supplied2D scores15.1160%/10.3067% are descriptive external comparisons;
its fitting population is unknown. Fresh5K replication is qualifying after
correcting CPU inference to the saved GPU procedure, with no new quality yet.

Eight-thread placement is1.27x/1.50x faster in the fixed five-step benchmark,
with exact outputs. Selected-dose125M optimization-only estimates are4.84–7.05h;
downloads, source NN, initialization, export and validation are excluded.
The consolidated frontier and cost arithmetic are independently reviewed.
Campaign cutoff remains October17,8:25PM EDT/7:25PM fixed EST. Full125M
projection remains pending and final5K tests stay sealed.
''' +s[b:];p.write_text(s)
for filename,note in [
('0033-openTSNE.md','The fixed midpoint follow-up retains2D100/3D10: 2D125 misses the0.5pp incremental gain screen;3D15 loses0.5200pp original B250 against4M-affine, beyond the0.5pp limit. Five-update4/8/8/4 thread trials give1.2676x/1.4995x median8thread speedups with bit-identical full states/maps. This is a local benchmark, not full125M or full-dose8thread qualification. Fresh-query replay exposed CPU/GPU native rounding; the successor reproduces the original16384-row GPU batch exactly without weakening parity.'),
('0209-tsne-to-umap-contrastive.md','All four fixed constant/annealed continuations finish at200K NCE updates (500K original-model updates), in37.02min whole-study time. All126 contrasts and final controls are independently audited. Constant-weight extra dose improves tight means modestly but misses the required incremental gains; annealing regains broader recovery while sacrificing tight scores. All four joint screens fail. This is finite-noise local evidence on reused development queries, not a paper reproduction or a justification for unchanged1M updates.')]:
    p=L/'research/markdowns'/filename
    with p.open('a') as f:f.write('\n\n**Local OpenAlex follow-up, October17,23:47UTC:** '+note+' [Measured results and limitations](../reviews/2026-10-17-openalex-local-fidelity.md).\n')
print(json.dumps({'snapshot':str(snapshot),'utc':stamp,'selected':'2D100/3D10','storage_plan_gib':374.05}))
