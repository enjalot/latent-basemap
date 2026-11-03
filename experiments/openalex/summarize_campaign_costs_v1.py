"""Save measured costs and explicitly conditional scale estimates after late jobs exit."""
from datetime import datetime,timezone
import hashlib,json,shutil,subprocess
from pathlib import Path
import numpy as np

C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
OUT=C/'campaign-cost-summary-v1.json'
def read(p):return json.loads(p.read_text())
def sha(p):
    with Path(p).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def run():
    assert not OUT.exists();sources={};costs=[]
    def get(name):
        path=C/name;data=read(path);sources[str(path)]=sha(path);return data
    for name,label in [('support4m-refinement-v2','4M refinement, placement and evaluation'),
                       ('nce-kernel-noise-training-v1','Eight NCE fits with concurrent evaluation'),
                       ('identity-depth-training-v2','Four deeper fits with concurrent evaluation'),
                       ('nce-weight-continuation-v1','Four continued NCE fits with concurrent evaluation'),
                       ('window-refinement-v1','256 local-window fits, placement and evaluation'),
                       ('support4m-affinity-v1','4M affinity construction and monitoring')]:
        record=get(name+'/terminal.json');assert record['status']=='complete'
        costs.append({'study':name,'scope':label,'seconds':record['seconds'],
                      'receipt':str(C/name/'terminal.json')})
    partial=get('affine-partial-tsne-v1/production-terminal.json');assert partial['status']=='complete'
    assert partial['all_started_workers_reaped'] and all(v['returncode']==0 for v in partial['workers'])
    costs.append({'study':'affine-partial-tsne-v1','scope':'Four fixed-anchor placement endpoints and evaluation',
                  'seconds':partial['seconds'],'receipt':str(C/'affine-partial-tsne-v1/production-terminal.json')})
    qual=get('affine-partial-tsne-v1/qualification-terminal.json');assert qual['status']=='complete'
    costs.append({'study':'affine-partial-tsne-v1 qualification','scope':'Numerical, frame, resume and actual-input timing gates',
                  'seconds':qual['seconds'],'receipt':str(C/'affine-partial-tsne-v1/qualification-terminal.json')})
    for phase,label in [('qualification','Full-input continuation restoration and timing'),
                        ('production','Four placement continuation endpoints and evaluation')]:
        name=f'partial-dose-extension-v1/{phase}-terminal.json';record=get(name)
        assert record['status']=='complete' and record['all_started_workers_reaped']
        costs.append({'study':'partial-dose-extension-v1 '+phase,'scope':label,
            'seconds':record['seconds'],'receipt':str(C/name)})
    for phase,label in [('qualification','New2D full-input restart; identical3D restart proof reused'),
                        ('production','Two fixed midpoint placements and evaluation')]:
        name=f'partial-midpoint-v1/{phase}-terminal.json';record=get(name)
        assert record['status']=='complete' and record['all_started_workers_reaped']
        costs.append({'study':'partial-midpoint-v1 '+phase,'scope':label,
            'seconds':record['seconds'],'receipt':str(C/name)})
    throughput_terminal=get('placement-throughput-v1/terminal.json')
    throughput=get('placement-throughput-v1/summary.json')
    throughput_review=get('placement-throughput-v1/post-completion-review-v1.json')
    assert throughput_terminal['status']==throughput['status']=='complete'
    assert throughput_review['status']=='passed' and throughput_review['all_processes_actually_exited']
    assert throughput_review['summary_sha256']==sha(C/'placement-throughput-v1/summary.json')
    costs.append({'study':'placement-throughput-v1',
        'scope':'Four fresh processes, thread counts4/8/8/4, five discarded updates per dimension',
        'seconds':throughput_terminal['seconds'],'receipt':str(C/'placement-throughput-v1/terminal.json')})
    neural=get('nce-kernel-noise-training-v1/fit-complete.json')
    assert neural['status']=='complete' and neural['GPU_utilization_not_measured_by_stage_time']
    continued=get('nce-weight-continuation-v1/fit-complete.json')
    assert continued['status']=='complete' and continued['GPU_utilization_not_measured_by_stage_time']
    continuation_qualification=get('nce-weight-continuation-v1/qualification/terminal.json')
    assert continuation_qualification['status']=='complete'
    costs.append({'study':'nce-weight-continuation-v1 qualification',
        'scope':'Full-state and full-input restart, paired draws and four measured CUDA timings',
        'seconds':continuation_qualification['seconds'],
        'receipt':str(C/'nce-weight-continuation-v1/qualification/terminal.json')})
    dose=get('dose-extension-400k-v1/post400-review-v1.json')
    measured=np.asarray(dose['measured_last100K_fit_seconds_2D_3D'])
    np.testing.assert_allclose(6*measured.sum(),dose['400K_to1M_both_fit_forecast_seconds'],atol=1e-10,rtol=0)
    fit=get('affine-partial-tsne-v1/fit-complete.json');assert fit['status']=='complete'
    n=2005000;target=125130657
    selected_review=get('partial-midpoint-v1/post-completion-review-v1.json')
    assert selected_review['status']=='passed'
    assert selected_review['summary_sha256']==sha(C/'partial-midpoint-v1/summary.json')
    selected=selected_review['selected_exploratory_development_maps']
    selected_costs={}
    for threads in ['4','8']:
        components=[]
        for d in ['2','3']:
            steps=int(selected[d]['key'].split('-i')[1])
            timing=throughput['dimensions'][d]
            five=np.array(timing['five_update_seconds_by_thread_count'][threads])
            assert five.shape==(2,)
            rate=float(np.median(five))/5
            assert rate==timing['median_seconds_per_update'][threads]
            seconds=rate*steps*target/n
            components.append({'dimension':int(d),'selected_cumulative_updates':steps,
                'selected_coordinate_sha256':selected[d]['coordinate_sha256'],
                'measured_five_update_seconds':five.tolist(),
                'median_seconds_per_update_at2005000rows':rate,
                'linear_optimization_only_seconds_at125130657rows':seconds,
                'range_using_two_observed_rates_seconds':(five/5*steps*target/n).tolist()})
        selected_costs[threads]={'CPU_threads':int(threads),'dimensions':components,
            'both_dimensions_serial_optimization_only_seconds':sum(v['linear_optimization_only_seconds_at125130657rows'] for v in components),
            'full125M_or_complete_selected_dose_at_this_thread_count_measured':False,
            'deployment_setting_automatically_changed':False}
    extrapolated=[]
    for d in [2,3]:
        row=fit['dimensions'][str(d)];assert row['status']=='complete' and row['updates']==50
        extrapolated.append({'dimension':d,'measured_rows':n,'completed_updates':50,
            'measured_seconds_including_setup_checkpoint_exports_and_hashes':row['seconds'],
            'target_rows':target,'ratio':target/n,'linear_same_batch_same_host_seconds':row['seconds']*target/n,
            'full_corpus_run_measured':False,
            'assumptions':['Same four-thread implementation and approximately same host contention.',
                'Independent placement in batches of about2M against the same fixed4M training anchors.',
                'The measured setup, checkpoint, export and hashing overheads are scaled with each batch.',
                'No speedup from parallel workers is assumed.'],
            'excluded':['Downloading125M source embeddings or metadata','Source-neighbor lookup',
                        'Title packaging and map serving','Final validation','Any new training or graph construction']})
    actual=int(subprocess.check_output(['du','-s','-B1',str(C)],text=True).split()[0])
    apparent=int(subprocess.check_output(['du','--apparent-size','-s','-B1',str(C)],text=True).split()[0])
    value={'utc':datetime.now(timezone.utc).isoformat(),'status':'measured_costs_with_labeled_extrapolations',
        'study_elapsed':costs,'elapsed_costs_not_additive':'Studies overlap and cover different preparation/evaluation stages; do not sum them as campaign wall time.',
        'NCE_GPU_stage':{'seconds':neural['GPU_stage_seconds'],'observed_whole_device_peak_bytes':neural['observed_whole_device_peak_bytes'],
            'scope':'Includes projection and CPU serialization; not a GPU-utilization measurement.'},
        'continuation_GPU_stage':{'seconds':continued['GPU_stage_seconds'],
            'observed_whole_device_peak_bytes':continued['observed_whole_device_peak_bytes'],
            'scope':'Includes projection and CPU serialization; not a GPU-utilization measurement.'},
        'unchanged_400K_to1M':{'both_dimensions_measured_last100K_seconds':measured.tolist(),
            'raw_fit_extrapolation_seconds':dose['400K_to1M_both_fit_forecast_seconds'],
            'forecast_with20percent_plus600seconds':dose['forecast_with20percent_and600seconds'],
            'admitted':False,'quality_forecast':False,'decision_reason':dose['reason']},
        'fixed_anchor_placement125M_extrapolation':extrapolated,
        'extrapolation_scope':'The50-update timings describe the original full placement experiment, not necessarily the final selected dose. No full125M run is measured.',
        'selected_dose_optimization_only125M_extrapolation':selected_costs,
        'selected_dose_estimate_limits':{
            'measured':'Two five-update timings per thread count on2,005,000 rows, from2D100/3D10. Includes final objective evaluation per five-update chunk.',
            'assumptions':['Approximately linear row scaling with batches around2M and fixed4M anchor layouts.',
                'Observed local per-step costs represent all earlier selected-dose steps; position-dependent costs and future host contention may differ.',
                'Dimensions run serially at the stated thread count; no additional parallel-worker speedup assumed.'],
            'excluded':['Embedding downloads and streaming I/O','Source-neighbor index construction and lookup',
                'Native neural inference and affine initialization','Fixed-reference setup and state I/O',
                'Coordinate export, title packaging, validation and map serving'],
            'eight_thread_numerics':'Five additional updates reproduced the saved four-thread results; this does not establish every earlier step of a full eight-thread recipe.',
            'unresolved_production_case':'Validation placement rows are disjoint from the4M anchors. Full-corpus anchor-member treatment still needs explicit qualification.',
            'not_a_complete_project_delivery_ETA':True},
        'storage_snapshot':{'campaign_root_physical_allocated_bytes':actual,'campaign_root_apparent_bytes':apparent,
            'filesystem_free_bytes':shutil.disk_usage(C).free,'free_disk_floor_bytes':150*2**30,
            'scope':'Campaign artifacts and its runtime environment only; source dataset and earlier studies reside outside this root.',
            'retained_snapshots_and_failed_attempts_preserved':True},
        'sources_sha256':sources,'script_sha256':sha(Path(__file__)),
        'full125M_projected':False,'final_test_queries_used':False}
    with OUT.open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n')
    print(json.dumps({'output':str(OUT),'sha256':sha(OUT),'studies':len(costs)}))

if __name__=='__main__':run()
