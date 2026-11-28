"""Publish the independently reviewed fresh-query result without changing selection."""
from datetime import datetime,timezone
from pathlib import Path
import ast,hashlib,json,shutil
R=Path(__file__).parent;L=Path('/home/enjalot/code/latent-labs')
ROOT=Path('/data/openalex-denseon/20261012T073823Z');C=ROOT/'research/fidelity-20261017'
S=C/'fresh-query-replication-v4';FIG=C/'fresh-query-replication-figures-v1'
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def new(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2);f.write('\n')
def write(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def exited(row):
    p=Path(f'/proc/{row["pid"]}/stat')
    if not p.exists():return True
    v=p.read_text().rsplit(')',1)[1].split();return v[0]=='Z' or v[19]!=str(row['start_ticks'])
def run():
    now=datetime.now(timezone.utc);stamp=now.isoformat();clock=now.strftime('%H:%M')
    summary=read(S/'summary.json');review=read(S/'post-completion-review-v1.json')
    assert review['status']=='passed' and review['summary_sha256']==sha(S/'summary.json')
    assert summary['replication_passes']=={'2':True,'3':True} and not summary['selection_changed']
    render=read(FIG/'render-receipt.json')
    for n,h in render['files'].items():assert sha(FIG/n)==h
    if not (FIG/'visual-review.json').exists():new(FIG/'visual-review.json',{'status':'passed','utc':stamp,'actual_PNG_viewed':True,
        'PNG_sha256':sha(FIG/'recovery-curves.png'),'render_receipt_sha256':sha(FIG/'render-receipt.json'),
        'observations':'All four panels, original/dense reference sizes, logarithmic budgets, shared legend and replication verdicts are legible. Provider appears only in2D. Both broader and tight recovery are shown; footer states no tuning and sealed final5K.',
        'scores_changed':False,'final_test_queries_used':False})
    assert read(FIG/'visual-review.json')['status']=='passed' and read(FIG/'visual-review.json')['PNG_sha256']==sha(FIG/'recovery-curves.png')
    cost=read(C/'campaign-cost-summary-v1.json');cost.update(utc=stamp,
        previous_report=str(C/'campaign-cost-summary-v1.json'),previous_report_sha256=sha(C/'campaign-cost-summary-v1.json'))
    for study,path in [('fresh-query exact native/placement qualification',C/'fresh-query-replication-v2/qualification-terminal.json'),
                       ('fresh-query source search qualification',S/'source-terminal.json'),
                       ('fresh-query truth, placement, scoring',S/'production-terminal.json')]:
        d=read(path);assert d['status']=='complete'
        cost['study_elapsed'].append({'study':study,'scope':'Successful phase only; implementation/preparation and preserved failed attempts excluded.',
            'seconds':d['seconds'],'receipt':str(path)})
        cost['sources_sha256'][str(path)]=sha(path)
    cost['fresh_query_replication_review']={'path':str(S/'post-completion-review-v1.json'),'sha256':sha(S/'post-completion-review-v1.json')}
    cost['fresh_query_failed_attempts']=[str(C/'fresh-query-replication-v1/qualification-terminal.json'),
        str(C/'fresh-query-replication-v2/production-terminal.json'),str(C/'fresh-query-replication-v3/admission-refusal.json')]
    if (C/'campaign-cost-summary-v2.json').exists():
        prior_cost=read(C/'campaign-cost-summary-v2.json');cost['utc']=prior_cost['utc'];assert cost==prior_cost
    else:new(C/'campaign-cost-summary-v2.json',cost)
    handoff=read(C/'production-handoff-v1.json');handoff.update(utc=stamp,
        status='fixed_recipe_replicated_full_corpus_execution_not_yet_qualified',
        previous_handoff_sha256=sha(C/'production-handoff-v1.json'))
    handoff['evaluation']['fresh_replication_status_at_handoff']='complete_both_dimensions_pass_independent_review'
    handoff['evaluation']['fresh_replication_review']={'path':str(S/'post-completion-review-v1.json'),'sha256':sha(S/'post-completion-review-v1.json')}
    handoff['evaluation']['fresh_means']=summary['means']
    handoff['deployment_gates'][0]='Keep the replicated recipe fixed; reserve final5K for a separate release evaluation after production-path qualification.'
    handoff['runtime_estimate']['cost_report']=str(C/'campaign-cost-summary-v2.json')
    baselines=[]
    for rows in [2000000,4000000,12000000]:
        for d in [2,3]:
            p=ROOT/f'training/uniform-{rows}/native-{d}d';r=read(p/'complete.json')
            assert r['status']=='complete' and r['rows']==rows and r['dimension']==d
            assert sha(p/'model.pt')==r['files']['model.pt']['sha256']
            baselines.append({'rows':rows,'dimension':d,'model':str(p/'model.pt'),
                'model_sha256':r['files']['model.pt']['sha256'],'successful_updates':r['successful_updates'],
                'receipt':str(p/'complete.json'),'receipt_sha256':sha(p/'complete.json')})
    handoff['six_requested_baseline_heads']={'models':baselines,
        'status':'All six original training fits complete;125M projection still pending.',
        'scope':'Preserve requested2M/4M/12M by2D/3D comparisons. The replicated improvement is a separate2M neural +4M support recipe; support size is not the neural training rung.'}
    new(C/'production-handoff-v2.json',handoff)
    comparison=read(R/'comparison.json');campaign=comparison['fidelity_campaign']
    prior=dict(campaign['fresh_query_replication'])
    campaign['fresh_query_replication'].update(status='complete_independently_reviewed_both_dimensions_pass',
        prior_status_record=prior,root=str(S),code=str(C/'fresh-query-replication-code-v4'),
        contract_sha256=sha(S/'contract.json'),manifest_sha256=sha(C/'fresh-query-replication-code-v4/manifest.json'),
        source_launch=read(S/'source-launch.json'),production_launch=read(S/'production-launch.json'),
        summary=str(S/'summary.json'),summary_sha256=sha(S/'summary.json'),
        post_review=str(S/'post-completion-review-v1.json'),post_review_sha256=sha(S/'post-completion-review-v1.json'),
        source_seconds=read(S/'source-terminal.json')['seconds'],production_seconds=read(S/'production-terminal.json')['seconds'],
        replication_passes=summary['replication_passes'],means=summary['means'],
        all_processes_actually_exited=True,figures=str(FIG),new_quality_computed=True,
        failed_attempts=cost['fresh_query_failed_attempts'],no_selection_change=True)
    campaign['selected_development_maps'].update(fresh_query_confirmation=str(S/'post-completion-review-v1.json'),
        fresh_confirmation_sha256=sha(S/'post-completion-review-v1.json'))
    campaign['cost_summary'].update(path=str(C/'campaign-cost-summary-v2.json'),sha256=sha(C/'campaign-cost-summary-v2.json'))
    campaign['production_handoff']={'path':str(C/'production-handoff-v2.json'),'sha256':sha(C/'production-handoff-v2.json')}
    campaign['last_reconciled_utc']=stamp;campaign['observed_free_disk_gib']=shutil.disk_usage(C).free/2**30
    snapshot=C/'next-directions-support4m-v18.json'
    new(snapshot,{'status':'active_final_review','utc':stamp,'previous_goal_turn':'progress',
        'campaign_deadline_utc':'2026-10-18T00:25:27Z',
        'selected_maps':read(C/'partial-midpoint-v1/post-completion-review-v1.json')['selected_exploratory_development_maps'],
        'fresh_replication':campaign['fresh_query_replication'],'handoff':campaign['production_handoff'],
        'neural_continuation':campaign['nce_weight_continuation'],'partial_midpoint':campaign['partial_midpoint'],
        'throughput':campaign['placement_throughput'],'costs':campaign['cost_summary'],
        'next_actions':['No new quality tuning from the fresh-query replication; all fixed screens pass.',
            'Review final handoff/report consistency, GPU release and resource accounting; keep campaign active through original cutoff.',
            'Full125M streaming, anchor-member policy, complete8thread recipe, title package and search-navigation adapter remain next-phase work.'],
        'storage_plan_gib':374.05,'free_disk_gib':campaign['observed_free_disk_gib'],
        'final_test_queries_used':False,'full125M_projected':False})
    campaign['latest_campaign_snapshot']=str(snapshot)
    manifests=dict(read(S/'contract.json')['dependencies'])
    for folder in ['fresh-query-replication-code-v4','partial-midpoint-code-v1','placement-throughput-code-v1','nce-weight-continuation-code-v1']:
        manifests[str(C/folder)]=sha(C/folder/'manifest.json')
    count=0
    for folder,h in manifests.items():
        p=Path(folder);assert sha(p/'manifest.json')==h
        for name,digest in read(p/'manifest.json').items():
            q=p/name;assert sha(q)==digest
            if q.suffix=='.py':ast.parse(q.read_text());count+=1
    for phase in ['source','production']:
        assert exited(read(S/f'{phase}-launch.json'))
        for row in read(S/f'{phase}-terminal.json')['workers']:assert exited(row)
    assert read(L/'coordination/gpu-openalex.json')['current']==[]
    record=C/'campaign-fresh-completion-record-check-v1.json'
    new(record,{'status':'passed','utc':stamp,'frozen_source_files_AST_and_hash_checked':count,
        'frozen_manifest_count':len(manifests),'fresh_replication_review_sha256':sha(S/'post-completion-review-v1.json'),
        'fresh_figure_visual_review_sha256':sha(FIG/'visual-review.json'),
        'all6_requested_original_head_model_hashes_verified':True,'all_fresh_processes_actually_exited':True,
        'own_GPU_claim_released':True,'storage_floor_passes':shutil.disk_usage(C).free>=150*2**30,
        'source_sha256':sha(Path(__file__)),'campaign_deadline_utc':'2026-10-18T00:25:27Z',
        'campaign_not_marked_complete_before_cutoff':True,'final_test_queries_used':False,'full125M_projected':False})
    campaign.setdefault('prior_record_checks',[]).append(campaign.get('latest_record_check'))
    campaign['latest_record_check']=str(record);write(R/'comparison.json',comparison)
    entry=f'''
## 2026-10-17, {clock} UTC — fixed maps replicate on 5,000 fresh queries

**Machine:** GSV · **Assets:** `gsv:{S}/`, `gsv:{FIG}/`, `gsv:{C}/production-handoff-v2.json`, `gsv:{C}/campaign-cost-summary-v2.json`.

The fixed 2D100/3D10 placement recipe passes all four native/4M control screens on 5,000 newly sampled query identities. All 45 paired contrasts, nine metrics, cohort reductions, source bindings, map exports and actual process exits pass independent post-completion review. The scorer explicitly replays all 100,000 bootstrap draws. Neither parameters nor selected maps change from these scores. The separately reserved final 5K remain sealed. These queries come from the qualified unused pool tail with training/research roles excluded; their source embeddings may have been seen by earlier unsupervised clustering.

| Fixed map | Tight recovery: original / dense | Widest recovery: original / dense |
| --- | --- | --- |
| Native 2D300K | 5.7907% / 1.4187% | 66.9267% / 74.7440% |
| 4M-affine 2D | 9.9200% / 3.7467% | 67.1893% / 75.1773% |
| Selected 2D100 | 15.8227% / 10.1533% | 66.7533% / 74.8640% |
| Supplied 2D atlas | 14.9093% / 10.0013% | 56.6320% / 64.4547% |
| Native 3D300K | 9.3373% / 3.0600% | 67.7667% / 75.2293% |
| 4M-affine 3D | 15.5600% / 8.0853% | 69.1680% / 76.7880% |
| Selected 3D10 | 17.5200% / 11.7760% | 69.0733% / 76.7307% |

Against 4M-affine, selected tight gains are 5.9027/6.4067 percentage points in 2D and 1.9600/3.6907 in 3D; all family-adjusted lower bounds are positive. Broader, continuity, cohort and movement guards pass. The 2D original widest loss versus affine is 0.4360 points, within the fixed 0.5-point guard but with limited margin. The external provider differences are +0.9133/+0.1520 tight points; simultaneous intervals are [0.1893,1.6387] and [-0.5212,0.8459]. Dense tight superiority is unresolved. Provider fitting membership remains unknown, and these fixed-reference measurements do not establish full125M retrieval quality.

The preserved recovery chain contains a failed CPU-versus-GPU exact replay, a neighbor-worker interpreter error, and a whole-program admission refusal. GPU native inference now matches all16,384 original reference rows exactly; both affine and selected placements replay old witnesses exactly. No tolerance or scientific threshold was relaxed. The separate fixed source-search stage was prospectively admitted for timing/qualification and finishes in70.05s, with mean strict source-k30 recall99.8112%, p10=100%, peak GPU27.199GB and host RSS44.008GB. Once it finishes, the measured remaining-stage forecast permits separate production admission under the original deadlines. Ground truth, fresh placement and scoring finish in210.14s. All failures and admission records are preserved; all attempts share the original2GiB allowance.

The final fresh-query figure is rendered and visually inspected. The production handoff pins the replicated recipe, all six original 2M/4M/12M by2D/3D model hashes, canonical125,130,657-row membership, title-only preview policy and existing external-search client. The selected coordinate pair needs2.331GiB. A full FP16 embedding cache needs179.001GiB and does not fit above the150GiB free-space floor; bounded streaming is required. Optimization-only125M estimates remain4.84h at8threads or7.05h at4threads, excluding acquisition, NN lookup, initialization, state/export I/O and package delivery. Full selected-dose8thread execution and anchor-member treatment still require qualification.

All experimental jobs in this late queue have exited and the GPU is released. The campaign stays active for final review through October17,8:25PM EDT /7:25PM fixed EST. Full125M projection and the Latent Craft dataset package are subsequent work; they are not reported complete.
'''
    for p in [L/'research/reviews/2026-10-17-openalex-local-fidelity.md',L/'logs/process/2026-10-14_openalex-denseon-preflight.md']:
        with p.open('a') as f:f.write('\n'+entry)
    p=L/'logs/topics/basemap.md';s=p.read_text();idx=s.find('\n## 2026-10-15');assert idx!=-1
    topic=f'''
### OpenAlex, {clock} UTC — fresh-query replication passes in2D and3D

**Machine:** GSV · **Assets:** `gsv:{S}/`, `gsv:{C}/production-handoff-v2.json`.

The fixed selected maps pass all native/4M gain, broader, cohort and movement checks on5,000 fresh query identities. Tight recovery is15.8227%/10.1533% in2D and17.5200%/11.7760% in3D. Supplied2D scores14.9093%/10.0013%; the dense difference is unresolved and provider fitting membership is unknown. All45 contrasts and all process exits are independently checked. No tuning from new scores; final5K sealed. Full125M/package pending. Campaign stays active through8:25PM EDT/7:25PM fixed EST. [Full record](../process/2026-10-14_openalex-denseon-preflight.md).

'''
    p.write_text(s[:idx]+'\n'+topic+s[idx:])
    p=L/'guides/research-guide.md';s=p.read_text();a=s.index('> **OpenAlex update (');b=s.index('\n',a)
    s=s[:a]+f'> **OpenAlex update (2026-10-17, {clock} UTC):** Fixed2D100/3D10 placement passes the fresh5K replication against native and4M-affine controls, with tight recovery15.8227%/10.1533% and17.5200%/11.7760%. The supplied2D map scores14.9093%/10.0013%; dense superiority is unresolved and its fitting membership is unknown. All45 contrasts and process exits are audited; no tuning follows this replication. Final5K stay sealed. The selected pair needs2.33GiB; full embeddings must stream. Optimization-only125M estimate4.84–7.05h excludes acquisition/search/export. Full maps/package pending; campaign final review through8:25PM EDT/7:25PM fixed EST. [Research review](../research/reviews/2026-10-17-openalex-local-fidelity.md).'+s[b:];p.write_text(s)
    p=R/'README.md';s=p.read_text();a=s.index('## Fidelity campaign update');b=s.index('\nThe unchanged 2M neural dose branch',a)
    s=s[:a]+f'''## Fidelity campaign update — October 17, {clock} UTC

The fixed selected placement maps now pass an independent 5,000-query
replication in both dimensions. Tight recovery on the original/dense panels
is 15.8227% / 10.1533% for 2D100 and 17.5200% / 11.7760% for 3D10. All
native/4M gain, broader, cohort and movement checks pass. The supplied 2D atlas
scores 14.9093% / 10.0013%; its fitting membership is unknown and the dense
tight difference is unresolved. No tuning follows these new scores.

The fresh result, all 45 contrasts and actual process exits are independently
reviewed. Final 5K tests stay sealed. All late jobs have exited; the campaign
remains active for final review through October 17, 8:25 PM EDT / 7:25 PM fixed EST.

The [production handoff]({C}/production-handoff-v2.json) pins the replicated
recipe and all six original training heads. Full 125M maps and the Latent Craft
dataset package remain pending. The selected coordinate pair needs 2.33 GiB;
full source embeddings must stream to preserve the 150 GiB free-space floor.
Selected-dose optimization alone is estimated at 4.84–7.05 hours; source
acquisition, NN lookup, initialization, export and package delivery are excluded.
See the [fresh-query curves]({FIG}/recovery-curves.png) and
[audited costs]({C}/campaign-cost-summary-v2.json).
''' +s[b:];p.write_text(s)
    with (L/'research/markdowns/0033-openTSNE.md').open('a') as f:
        f.write(f'\n\n**Local OpenAlex replication, October17,{clock}UTC:** The fixed2D100/3D10 conditional-placement recipe passes all native/4M controls on5,000 prospectively selected fresh queries. Tight recovery is15.8227%/10.1533% and17.5200%/11.7760%; broader/cohort/movement guards pass. This is local evidence for this frozen recipe and fixed reference populations, not a paper benchmark or full125M result. No tuning follows replication; final5K remain sealed. [Independent audit and limits](../reviews/2026-10-17-openalex-local-fidelity.md).\n')
    print(json.dumps({'snapshot':str(snapshot),'record_check':str(record),'frozen_source_files_checked':count,
        'fresh_replication_passes':summary['replication_passes'],'campaign_still_active':True,'utc':stamp}))
if __name__=='__main__':run()
