"""Consolidate outcomes and preserved attempt history before the fixed cutoff."""
from datetime import datetime,timezone
from pathlib import Path
import collections,hashlib,json,shutil
R=Path(__file__).parent;ROOT=Path('/data/openalex-denseon/20261012T073823Z')
C=ROOT/'research/fidelity-20261017';L=Path('/home/enjalot/code/latent-labs')
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def new(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2);f.write('\n')
def write(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def run():
    now=datetime.now(timezone.utc);stamp=now.isoformat();clock=now.strftime('%H:%M')
    audit=read(C/'campaign-preclose-audit-v1.json');assert audit['status']=='substantive_evidence_verified_pending_deadline'
    inventory=[]
    for folder in sorted(C.iterdir()):
        if not folder.is_dir() or any(w in folder.name for w in ['code','env','figure','intent','literature-source']):continue
        for p in sorted(folder.glob('*.json')):
            if not any(w in p.name for w in ['terminal','summary','comparison','complete','decision','failure','refusal','outcome']):continue
            try:d=read(p)
            except (ValueError,OSError):continue
            if not isinstance(d,dict):continue
            timings={k:v for k,v in d.items() if k in ['seconds','seconds_total','seconds_this_process','elapsed_seconds','seconds_before_audit'] and isinstance(v,(int,float))}
            inventory.append({'program':folder.name,'file':str(p),'sha256':sha(p),'status':d.get('status',d.get('decision')),
                'top_level_measured_timing_fields':timings,'final_test_queries_used':d.get('final_test_queries_used'),
                'reason':d.get('reason',d.get('error'))})
    recoveries={
        'affinity-sampler-gpu-v1':'affinity-sampler-gpu-v2',
        'deferred-native-density-v1':'deferred-native-density-v2',
        'compact-tsne-state-canary-v1':'compact-tsne-state-canary-v2',
        'native-refinement-3d-v1':'native-refinement-3d-v2',
        'native-refinement-3d-v2':'native-refinement-3d-score-v3',
        'refinement-dose-v1':'refinement-dose-v2',
        'support4m-refinement-v1':'support4m-refinement-v2',
        'matched-size-dose-v1':'matched-size-dose-recovery-v2',
        'native-free-coordinate-v1':'native-free-coordinate-v2',
        'identity-depth-feasibility-v1':'identity-depth-feasibility-v2',
        'identity-depth-training-v1':'identity-depth-training-v2',
        'affinity-scale-preflight-v1':'affinity-scale-preflight-v2',
        'window-anchor-diagnostic-v1':'window-anchor-diagnostic-v2',
        'large-tsne-2m-v1':'large-tsne-3d-completion-v1',
        'fresh-query-replication-v1':'fresh-query-replication-v2',
        'fresh-query-replication-v2':'fresh-query-replication-v4',
        'fresh-query-replication-v3':'fresh-query-replication-v4'}
    for a,b in recoveries.items():assert (C/a).is_dir() and (C/b).is_dir()
    ledger={'status':'observed_artifact_inventory_not_a_blanket_quality_certificate','utc':stamp,
        'records':inventory,'known_recovery_links':recoveries,
        'scope':'Top-level program terminal/result/decision receipts; some programs have additional nested fits and numerical qualifications. Failed attempts remain failed even where a separate successor succeeds.',
        'timing_scope':'Raw recorded phase timings have different coverage and overlap. Do not sum these into campaign wall time.',
        'complete_requirement_audit':str(C/'campaign-preclose-audit-v1.json'),
        'source_sha256':sha(Path(__file__))}
    new(C/'campaign-attempt-ledger-v1.json',ledger)
    fresh=read(C/'fresh-query-replication-v4/summary.json');means=fresh['means'];cost=read(C/'campaign-cost-summary-v2.json')
    selected=read(C/'partial-midpoint-v1/post-completion-review-v1.json')['selected_exploratory_development_maps']
    report={'status':'research_results_verified_final_monitoring_window_active','utc':stamp,
        'campaign_start_utc':'2026-10-17T00:25:27Z','campaign_deadline_utc':'2026-10-18T00:25:27Z',
        'user_facing_cutoff':'SaturdayOctober17,8:25PM EDT /7:25PM fixed EST',
        'selected_recipe':'2M-trained300K native heads; short-refined4M anchors; bounded affine start; independent fixed-anchor conditional t-SNE100updates2D/10updates3D.',
        'selected_maps':selected,'fresh_query_replication':{'rows':5000,'means':means,
            'all4_native_affine_gain_and_retention_screens_pass':True,
            'review':str(C/'fresh-query-replication-v4/post-completion-review-v1.json'),
            'review_sha256':sha(C/'fresh-query-replication-v4/post-completion-review-v1.json'),
            'no_tuning_after_replication':True,'provider_dense_tight_difference_unresolved':True,
            'provider_fitting_membership':'unknown','full125M_retrieval_measured':False},
        'unchanged_neural_dose':audit['requirements']['dose_and_periodic_scores'],
        'original_same_anchor_tsne':audit['requirements']['same_anchor_tsne'],
        'important_negative_results':[
            '400K unchanged dose gives unresolved marginal tight gains;3D wider/cohort retention fails. No1M unchanged continuation admitted.',
            '12M matched300K does not pass the tight-gain screen against2M; graph construction/exposure differ.',
            'Constant and annealed NCE continuation, deeper heads, free coordinates, window refinement, changed affinities and source-space LLE do not jointly pass their fixed practical controls.',
            'Longer conditional placement improves tight recovery at the expense of broader/cohort retention; fixed midpoints leave selection unchanged.'
        ],
        'figures':{'native_dose':str(C/'dose-final-400k-figures-v2/constant-dose-through400k.png'),
            '56_endpoint_frontier':str(C/'campaign-frontier-figures-v3/tight-broad-frontier.png'),
            'fresh_replication':str(C/'fresh-query-replication-figures-v1/recovery-curves.png')},
        'costs':{'report':str(C/'campaign-cost-summary-v2.json'),'sha256':sha(C/'campaign-cost-summary-v2.json'),
            'selected125M_placement_optimization_only_hours':{'4CPU':25381.3919109298/3600,'8CPU':17429.216126630203/3600},
            'complete_delivery_ETA':False,'GPU_stage_time_is_not_utilization':True},
        'storage':{'free_bytes':shutil.disk_usage(C).free,'floor_bytes':150*2**30,'registered_plan_gib':374.05,
            'selected2D3D_coordinate_arrays_bytes':125130657*20,'full_FP16_embeddings_bytes':125130657*768*2,
            'full_source_embedding_cache_fits_above_floor':False,'production_strategy':'Bounded streaming; shared title pages; no abstract corpus.'},
        'library':audit['requirements']['literature_library'],
        'monitoring':{'fitting_and_final_evaluation_finished':True,'live_original_monitors_at_audit':audit['requirements']['full_24h_window_and_shutdown']['live_campaign_python_processes'],
            'final_goal_completion_requires_cutoff_and_actual_monitor_exits':True},
        'full_project_work_remaining':['Full125M streaming projection of requested2M/4M/12M by2D/3D comparisons and replicated recipe.',
            'Anchor-member production rule and complete8CPU selected-dose qualification.',
            'Shared titles-only dataset package, representative cluster labels and external search-to-map navigation adapter.'],
        'production_handoff':str(C/'production-handoff-v2.json'),
        'attempt_ledger':str(C/'campaign-attempt-ledger-v1.json'),
        'requirement_audit':str(C/'campaign-preclose-audit-v1.json'),
        'final_test_queries_used':False,'full125M_projected':False,'objective_marked_complete':False}
    new(C/'campaign-closeout-report-v1.json',report)
    comparison=read(R/'comparison.json');campaign=comparison['fidelity_campaign']
    campaign.setdefault('historical_progress_pointers',[]).append({'utc':stamp,'progress':campaign['progress'],'queue_status':campaign['queue_status']})
    progress=C/'campaign-final-review-progress.json'
    write(progress,{'status':'final_review_monitoring_until_original_deadline','utc':stamp,'report':str(C/'campaign-closeout-report-v1.json'),
        'deadline_utc':'2026-10-18T00:25:27Z','live_monitors_at_audit':report['monitoring']['live_original_monitors_at_audit'],
        'fit_and_evaluation_jobs_complete':True,'final_test_queries_used':False})
    campaign.update(progress=str(progress),queue_status='All fitted/scored families reviewed; five original CPU monitors remain live until the unchanged cutoff.',
        final_dose_curves=str(C/'dose-final-400k-figures-v2'),
        closeout_report=str(C/'campaign-closeout-report-v1.json'),attempt_ledger=str(C/'campaign-attempt-ledger-v1.json'),
        preclose_audit=str(C/'campaign-preclose-audit-v1.json'),last_reconciled_utc=stamp)
    campaign['large_anchor_tsne']['completion_successor']={'root':str(C/'large-tsne-3d-completion-v1'),
        'status':'complete_independently_audited','summary_sha256':sha(C/'large-tsne-3d-completion-v1/summary.json'),
        'audit_sha256':sha(C/'large-tsne-3d-completion-v1/result-audit.json'),
        'original_window_status_preserved':True}
    write(R/'comparison.json',comparison)
    p=R/'README.md';s=p.read_text();anchor='The unchanged 2M neural dose branch ends at 400K updates.'
    addition=f'''The [closeout report]({C}/campaign-closeout-report-v1.json) and
[requirement audit]({C}/campaign-preclose-audit-v1.json) reconcile the original
scope with completed results. The [final native dose curves]({C}/dose-final-400k-figures-v2/constant-dose-through400k.png)
include all nine measured points from 15K through 400K. Five original monitoring
processes remain active until the cutoff; fitting and final scoring are complete.

'''
    assert anchor in s;p.write_text(s.replace(anchor,addition+anchor,1))
    entry=f'''
## 2026-10-18, {clock} UTC — original campaign requirements checked before cutoff

**Machine:** GSV · **Assets:** `gsv:{C}/campaign-preclose-audit-v1.json`, `gsv:{C}/campaign-closeout-report-v1.json`, `gsv:{C}/campaign-attempt-ledger-v1.json`, `gsv:{C}/dose-final-400k-figures-v2/`.

The preclose audit checks334 evidence files against the original scope and recorded user steering. Both initial p30 t-SNE fits use exactly the same291,556 training-prefix anchors, disjoint from evaluation, and finish2250 iterations with all750/1250/2250 milestones scored. Both unchanged neural paths reach400K successful updates with all immutable model/checkpoint/projection hashes retained. The recorded02:59UTC amendment made1M conditional after the user's question about experimental breadth; the final100K marginal decision closes that unchanged branch. Literal1M training was not completed and is not claimed. Its remaining cost estimate is5.83h raw fitting for both dimensions or7.16h with the recorded margin.

The original live dose chart stopped at300K. A separate final figure now includes15K–400K without rewriting that history, and draws the supplied2D comparison only in2D panels. Its means are checked against saved per-query scores and the audited400K summary. Actual PNG inspection caught crowded endpoint labels; a preserved successor fixes them and shares y limits per budget. The final figure is visually reviewed.

All160 stored OpenAlex GPU-watch records are closed, with largest sampled whole-device allocation27.199GB and lowest recorded free disk306.878GB. These include earlier preparation and are sampled guard records, not proof of continuous utilization. The current free-space floor passes. Relevant literature notes are present and indexed; the library contains283 notes.

The original priority controller, primary scoring watcher, density scorer, cohort watcher and overview watcher are still live, confirmed byPID/start-tick identities. They retain their original cutoff and no fitting work remains in their queues. Earlier statements that experiment jobs had finished refer to fits/evaluations; these monitoring processes have not yet exited. The final goal remains active until the24-hour window ends and their actual exits are verified. No new quality tuning follows the successful fresh-query replication.
'''
    for p in [L/'research/reviews/2026-10-17-openalex-local-fidelity.md',L/'logs/process/2026-10-14_openalex-denseon-preflight.md']:
        with p.open('a') as f:f.write('\n'+entry)
    p=L/'logs/topics/basemap.md';s=p.read_text();i=s.index('\n## 2026-10-17')
    topic=f'''\n### OpenAlex, {clock} UTC — preclose requirement audit passes\n\n**Machine:** GSV · **Assets:** `gsv:{C}/campaign-preclose-audit-v1.json`, `gsv:{C}/campaign-closeout-report-v1.json`.\n\nThe334-file review verifies same-anchor t-SNE, both400K neural paths, the recorded conditional1M decision, fresh-query quality, preserved artifacts, costs and library updates. A final15K–400K curve fills the older live chart's presentation gap. Five original CPU monitoring processes remain live until00:25:27UTC; final closure awaits their actual exits. No new fits or fresh-query tuning.\n\n'''
    p.write_text(s[:i]+topic+s[i:])
    print(json.dumps({'report':str(C/'campaign-closeout-report-v1.json'),'inventory_records':len(inventory),
        'programs_with_inventory':len(set(r['program'] for r in inventory)),'campaign_still_active':True,'utc':stamp}))
if __name__=='__main__':run()
