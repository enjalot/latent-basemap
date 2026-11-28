"""Requirement-by-requirement campaign audit, with an enforced final time gate."""
from datetime import datetime,timezone
from pathlib import Path
import argparse,collections,hashlib,json,os,shutil,time
import numpy as np
ROOT=Path('/data/openalex-denseon/20261012T073823Z');C=ROOT/'research/fidelity-20261017'
R=Path(__file__).parent;L=Path('/home/enjalot/code/latent-labs')
DEADLINE=1792283127
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def live_workers():
    found=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name)==os.getpid():continue
        try:
            argv=(p/'cmdline').read_bytes().decode(errors='replace').split('\0')
            scripts=[a for a in argv[1:] if a.endswith('.py') and (a.startswith(str(C)) or a.startswith(str(R)))]
            if argv and 'python' in argv[0] and scripts:
                v=(p/'stat').read_text().rsplit(')',1)[1].split()
                if v[0]!='Z':found.append({'pid':int(p.name),'start_ticks':v[19],'state':v[0],'scripts':scripts})
        except OSError:pass
    return found
def run(final):
    started=time.monotonic();sources={};checks={}
    def get(p):sources[str(p)]=sha(p);return read(p)
    def hashed(p,want):
        actual=sha(p);assert actual==want,(str(p),actual,want);sources[str(p)]=actual
    contract=get(C/'contract.json');assert contract['deadline_utc']=='2026-10-18T00:25:27Z'
    assert contract['start_utc']=='2026-10-17T00:25:27Z'
    assert datetime.fromisoformat(contract['deadline_utc'].replace('Z','+00:00')).timestamp()==DEADLINE
    if final:assert time.time()>=DEADLINE,'The full requested campaign window has not ended.'
    amendment=get(C/'priority-v1/contract.json')
    assert amendment['deadline_utc']==contract['deadline_utc'] and 'conditional' in amendment['decision']
    checks['scope_and_target']={'status':'verified','original_target':1000000,
        'user_steering':amendment['user_steering'],'recorded_amendment':amendment['decision'],
        'interpretation':'Toward1M with an explicit evidence-based continuation decision; do not claim1M was completed.',
        'full125M_projection':'Explicitly outside this24h research contract; still pending in the original project scope.'}
    p=ROOT/'research/local-fidelity-v1/placement';graph=get(C/'tsne-graph/complete.json')
    search=get(p/'search-complete.json');ids=np.load(p/'anchor_store_rows.u32.npy')
    hashed(p/'anchor_store_rows.u32.npy',graph['anchor_ids_sha256'])
    assert len(ids)==291556 and len(np.unique(ids))==len(ids) and ids.min()>=260000
    assert graph['shared_search_receipt_sha256']==sha(p/'search-complete.json')
    training=np.load(ROOT/'training/uniform-2000000/graph/store_rows.u32.npy')
    np.testing.assert_array_equal(ids,training[:len(ids)])
    fits=[]
    for d in [2,3]:
        f=C/f'tsne/p30-{d}d-s0';done=get(f/'complete.json')
        assert done['status']=='complete' and done['completed_iterations']==2250
        assert done['anchor_rows']==291556 and done['graph_sha256']==sha(C/'tsne-graph/complete.json')
        hashed(f/'state.pkl',done['checkpoint_sha256'])
        for step in [750,1250,2250]:
            q=f/f'i{step:05d}';r=get(q/'complete.json');assert r['completed_iterations']==step and r['status']=='complete'
            hashed(q/'anchors.f32.npy',r['coordinate_sha256'])
            assert get(q/'scoring-complete.json')['status']=='complete'
            for mode in ['mean10_tau001','mode30_tau005_nojitter']:
                score=get(q/mode/'score.json');assert score['status']=='complete' and not score['final_test_queries_used']
                hashed(q/mode/'recall.f64.npy',score['recall_sha256'])
        fits.append({'dimension':d,'anchors':291556,'steps':2250,'fit_seconds':done['seconds_this_process'],
            'backend':done['negative_gradient_method'],'milestones_scored':[750,1250,2250]})
    checks['same_anchor_tsne']={'status':'verified','training_prefix_and_eval_disjoint_ids_exact':True,'fits':fits}
    dose=[]
    for d in [2,3]:
        steps=[50000,75000,100000,150000,200000,300000,400000]
        for step in steps:
            branch=f'constant-{d}d' if step<=300000 else f'continued-{d}d-400k-v1'
            p=C/'dose'/branch/f'u{step:07d}';receipt=get(p/'complete.json')
            assert receipt['status']=='complete' and receipt['completed_total']==step and receipt['dimension']==d
            for n,h in receipt['files'].items():hashed(p/n,h)
            dose.append({'dimension':d,'total_updates':step,'segment_start':receipt['segment_start_updates'],
                'successful_additional_updates':receipt['segment_successful_updates'],'fit_seconds':receipt['fit_seconds']})
    finaldose=get(C/'dose-extension-400k-v1/summary.json');dosaudit=get(C/'dose-extension-400k-v1/result-audit.json')
    assert dosaudit['status']=='passed' and dosaudit['summary_sha256']==sha(C/'dose-extension-400k-v1/summary.json')
    for d in [2,3]:
        state=dosaudit['endpoint_audits'][f'{d}d-400k']['state']
        assert state['completed_total']==400000 and state['optimizer_steps']==[400000.0]
        assert state['checkpoint_matches_export'] and state['serialized_rng_state_present']
    decision=get(C/'dose-extension-400k-v1/post400-review-v1.json');assert not decision['unchanged_1M_continuation_admitted']
    checks['dose_and_periodic_scores']={'status':'verified_with_recorded_conditional_stop','final_unchanged_updates_per_dimension':400000,
        'segments':dose,'why_not1M':decision['reason'],'literal1M_reached':False,
        'one_million_remaining_raw_fit_hours_both_dimensions':decision['400K_to1M_both_fit_forecast_seconds']/3600,
        'guarded_remaining_fit_hours_both_dimensions':decision['forecast_with20percent_and600seconds']/3600,
        'final_chart':str(C/'dose-final-400k-figures-v2/constant-dose-through400k.png')}
    for name in ['dose-final-400k-figures-v2','campaign-frontier-figures-v3','fresh-query-replication-figures-v1']:
        f=C/name;render=get(f/'render-receipt.json');visual=get(f/'visual-review.json');assert visual['status']=='passed'
        for n,h in render['files'].items():hashed(f/n,h)
    fresh=C/'fresh-query-replication-v4';summary=get(fresh/'summary.json');review=get(fresh/'post-completion-review-v1.json')
    assert review['status']=='passed' and review['summary_sha256']==sha(fresh/'summary.json')
    assert summary['replication_passes']=={'2':True,'3':True} and summary['selection_changed']==False
    assert len(summary['contrasts'])==5 and summary['bootstrap_family_size']==45
    selected=get(C/'partial-midpoint-v1/post-completion-review-v1.json')['selected_exploratory_development_maps']
    for d,r in selected.items():hashed(Path(r['coordinates']),r['coordinate_sha256'])
    checks['gap_and_broader_retention']={'status':'verified_on_fixed_reference_populations',
        'selected_updates':{'2D':100,'3D':10},'fresh_query_replication_passes':summary['replication_passes'],
        'fresh_means':summary['means'],'provider_dense_tight_superiority_resolved':False,
        'provider_fitting_membership':'unknown','full125M_retrieval_measured':False,
        'all4_native_affine_control_screens_pass':all(review['all4_control_screens_reconstructed'].values())}
    query=np.load(fresh/'query_store_rows.u32.npy');assert len(query)==5000 and query.min()>=260000
    for p in get(fresh/'data-preparation.json')['exclusion_paths']:assert not np.intersect1d(query,np.load(p,mmap_mode='r')).size
    assert not np.intersect1d(query,np.load(C/'density-2m-v1/reference_store_rows.u32.npy')).size
    for p in [ROOT/'qualified-selection/complete.json',fresh/'summary.json',C/'dose-extension-400k-v1/summary.json']:
        d=get(p);assert not d.get('final_test_queries_used',False)
    qualified=read(ROOT/'qualified-selection/complete.json');assert qualified['evaluation_pool_overlap_families']==0
    checks['reserved_final_queries']={'status':'verified_for_inspected_fit_and_evaluation_roles',
        'reserved_store_rows':[255000,260000],'old_dev_store_rows':[250000,255000],
        'fresh_queries_disjoint_from_all_stored_training_and_research_roles':True,
        'qualified_pool_evaluation_vector_family_overlap':0,'final_test_queries_used':False,
        'scope':'Row identities, source-bound preparation and audited score paths; this is not an operating-system file-access trace.'}
    watches=[]
    for p in sorted((ROOT/'resource-watches').glob('*.json')):
        d=get(p);assert d['status']=='closed' and d['peak_device_bytes']<=30000000000 and d['free_disk_bytes']>=150*2**30
        watches.append(d)
    own=get(L/'coordination/gpu-openalex.json');assert own['current']==[] and own['pending']==[]
    free=shutil.disk_usage(C).free;assert free>=150*2**30
    checks['resources']={'status':'verified_from_recorded_guards_and_current_state','closed_GPU_watch_records':len(watches),
        'highest_recorded_device_bytes':max(r['peak_device_bytes'] for r in watches),
        'lowest_recorded_watch_free_bytes':min(r['free_disk_bytes'] for r in watches),'current_free_bytes':free,
        'GPU_claim_released':True,'scope':'OpenAlex task watchdogs include earlier preparation; two-second samples do not prove continuous GPU utilization.'}
    for p in [C/'campaign-cost-summary-v2.json',C/'production-handoff-v2.json',C/'campaign-overview-review-v1.json']:
        get(p)
    cost=read(C/'campaign-cost-summary-v2.json')
    for p,h in cost['sources_sha256'].items():hashed(Path(p),h)
    assert cost['selected_dose_estimate_limits']['not_a_complete_project_delivery_ETA'] and not cost['full125M_projected']
    checks['results_costs_and_handoff']={'status':'verified','cost_report':str(C/'campaign-cost-summary-v2.json'),
        'current_handoff':str(C/'production-handoff-v2.json'),'measured_times_and_extrapolations_separated':True,
        'overlapping_elapsed_times_not_added_as_campaign_wall_time':True}
    library=L/'research';index=(library/'README.md').read_text();notes=list((library/'markdowns').glob('*.md'))
    relevant=['0033-openTSNE.md','0209-tsne-to-umap-contrastive.md']+[p.name for p in notes if 272<=int(p.name[:4])<=282]
    for n in relevant:
        p=library/'markdowns'/n;assert p.exists() and n in index;getsha=sha(p);sources[str(p)]=getsha
    checks['literature_library']={'status':'verified','library_notes':len(notes),'relevant_notes_present_and_indexed':sorted(relevant),
        'completed_local_results_recorded_in':['0033-openTSNE.md','0209-tsne-to-umap-contrastive.md']}
    monitors=live_workers()
    if final:assert not monitors,monitors
    checks['full_24h_window_and_shutdown']={'status':'verified' if final else 'pending_deadline',
        'start_utc':contract['start_utc'],'deadline_utc':contract['deadline_utc'],
        'live_campaign_python_processes':monitors,'current_utc':datetime.now(timezone.utc).isoformat()}
    out=C/('campaign-completion-audit-v1.json' if final else 'campaign-preclose-audit-v1.json')
    assert not out.exists()
    result={'status':'passed_complete_campaign_scope' if final else 'substantive_evidence_verified_pending_deadline',
        'utc':datetime.now(timezone.utc).isoformat(),'requirements':checks,'evidence_sha256':sources,
        'objective_complete':final,'actual1M_updates_claimed':False,'full125M_maps_claimed':False,
        'seconds':time.monotonic()-started,'source_sha256':sha(Path(__file__)),'final_test_queries_used':False}
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'path':str(out),'status':result['status'],'evidence_files':len(sources),
        'live_monitors':monitors,'seconds':result['seconds']}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--final',action='store_true');run(p.parse_args().final)
