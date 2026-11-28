"""Pin the selected research recipe and identify remaining full-corpus qualification."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,shutil
R=Path(__file__).parent
ROOT=Path('/data/openalex-denseon/20261012T073823Z')
C=ROOT/'research/fidelity-20261017'
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run():
    out=C/'production-handoff-v1.json';assert not out.exists()
    comparison=read(R/'comparison.json');selected=read(C/'partial-midpoint-v1/post-completion-review-v1.json')['selected_exploratory_development_maps']
    provenance={};models={}
    for d in ['2','3']:
        path=C/f'dose/constant-{d}d/u0300000/model.pt'
        models[d]={'path':str(path),'sha256':sha(path),'training_rows':2000000,'accepted_updates':300000}
        assert sha(Path(selected[d]['coordinates']))==selected[d]['coordinate_sha256']
    source_plan=read(C/'fresh-query-replication-v4/contract.json')
    for p,h in source_plan['input_sha256'].items():
        if any(x in p for x in ['support4m-projection-v1','support4m-refinement-v2/fits','support4m-graph-v1/graph/anchor-vectors','qualified-selection','projection-cohort']):provenance[p]=h
    for folder in ['affine-partial-tsne-code-v1','affine-bounded-code-v1','affine-bounded-3d200-code-v1','affine-totalcap-3d200-code-v1','fresh-query-replication-code-v4']:
        p=C/folder/'manifest.json';provenance[str(p)]=sha(p)
    for filename in ['complete.json','contract.json','independent-copy-audit.json']:
        p=ROOT/'projection-cohort'/filename;provenance[str(p)]=sha(p)
    rows=125130657;free=shutil.disk_usage(C).free
    recipe={'native_heads':models,'fixed_anchor_rows':4000000,
        'fixed_anchor_refinement_normal_updates':{'2D':50,'3D':200},
        'source_metric':'Original FP16 embeddings normalized in FP32; do not round source-search vectors back to FP16.',
        'native_query_inference':'Normalize in FP32, round through FP16, promote to FP32; full FP32 weights, GPU inference, TF32 disabled,16384-row batches. Exact original reference replay qualified.',
        'source_neighbors':{'anchors':4000000,'stored_neighbors':30,'candidate_neighbors':128,
            'index':'cuVS CAGRA','metric':'sqeuclidean on normalized vectors; FP32 cosine reranking',
            'build':{'intermediate_graph_degree':128,'graph_degree':64,'build_algo':'nn_descent','nn_descent_niter':20},
            'search':{'itopk_size':256,'search_width':4,'max_queries':128},
            'interpreter':'/data/latent-basemap/cuml-env/bin/python','temporary_offline_index':True,
            'public_search_service_not_required_for_projection_neighbors':True},
        'affine_start':{'neighbors':30,'softmax_temperature':.05,'ridge':.1,
            'linear_displacement_limit':'2 local displacement standard deviations','native_relative_total_movement_cap':5},
        'conditional_placement':{'updates':{'2D':100,'3D':10},'learning_rate':.1,'momentum':.8,
            'exaggeration':1,'dof':1,'max_grad_norm':.25,'max_step_norm':None,'chunk_updates':5,
            'negative_gradient':{'2D':'FFT','3D':'Barnes-Hut theta0.5'},'CPU_threads_qualified_complete_recipe':4,
            'query_query_forces':False,'anchor_updates':False,
            'export':'Invert the exact fixed frame, cast toFP32, enforce native-relative movement cap5.'}}
    value={'status':'research_recipe_pinned_full_corpus_execution_not_yet_qualified',
        'utc':datetime.now(timezone.utc).isoformat(),'dataset':comparison['dataset'],
        'projection_population':{'rows':rows,'definition':'Pinned in_search_index=true deduplicated publication membership.',
            'map_row_order':'Ascending original source row from projection-cohort/source_rows.u32.npy; map rows and source rows differ.',
            'training_eligible_not_known_retracted_rows':125060161,
            'known_retracted_searchable_rows':70496,'retraction_handling':'Retain projection membership and flags; exclude known retractions from training/evaluation; preserve unknown status.'},
        'selected_development_maps':selected,'recipe':recipe,'input_provenance_sha256':provenance,
        'evaluation':{'reference_populations':[250000,2000000],'source_neighbors':15,
            'original_map_budgets':[15,250,2000],'dense_map_budgets':[15,250,2000,16000],
            'selected_on_reused_development_queries':True,'reserved_final5000_queries_sealed':True,
            'fresh5000_replication':str(C/'fresh-query-replication-v4'),
            'fresh_replication_status_at_handoff':'running_not_yet_a_quality_result',
            'provider':'Only supplied2D coordinates; fitting membership unknown. External descriptive comparison.'},
        'deployment_gates':[
            'Review fixed fresh-query replication without tuning on its results; keep reserved final5K sealed until a separate release decision.',
            'Qualify all-row treatment for papers that belong to the4M fixed anchor set; current queried validation rows are disjoint from those anchors.',
            'Qualify bounded streaming, resumable batches, canonical map-row joins and exact saved-state restoration for the full125M population.',
            'If using8CPU threads, qualify the complete100/10-step recipe; existing evidence covers five extra steps only.',
            'Benchmark source acquisition, NN lookup, affine initialization, frame setup and exports before giving a complete wall-clock delivery ETA.',
            'Build the shared dataset package, title pages and map-coordinate lookup adapter; then connect the existing search client to navigation.'
        ],
        'storage':{'free_bytes_at_handoff':free,'minimum_free_bytes':150*2**30,
            'two_selected_FP32_coordinate_arrays_bytes':rows*5*4,
            'all_six_requested_neural_coordinate_arrays_bytes':rows*15*4,
            'full125M_FP16_embedding_matrix_bytes':rows*768*2,
            'bytes_available_above_floor':free-150*2**30,
            'full_embedding_cache_fits_above_floor':rows*768*2<=free-150*2**30,
            'policy':'Stream bounded source batches, apply requested heads/maps once per batch, persist compact coordinates and shared IDs/titles. Preserve existing research artifacts.',
            'titles':'Titles only for previews; no abstract corpus. Existing embeddings already include title and abstract information.',
            'title_size_evidence':'Measured source-wide compressed title column5.03GiB across203.7M rows; actual125M preview-page pack still needs representative-page measurement.',
            'campaign_storage_plan_gib':374.05},
        'runtime_estimate':{'cost_report':str(C/'campaign-cost-summary-v1.json'),
            'four_thread_selected_optimization_only_hours':25381.3919109298/3600,
            'eight_thread_selected_optimization_only_hours':17429.216126630203/3600,
            'complete_delivery_ETA_available':False,
            'source_search_probe':str(C/'fresh-query-replication-v4/neighbors-complete.json'),
            'source_search_probe_scope':'One4M index build,512 calibration queries and5000 fresh source queries. Do not linearly scale whole startup cost as per-query cost.'},
        'search_integration':{'client':'/home/enjalot/code/latent-craft/frontend/src/text/ScienceMadeReadable.ts',
            'documentation':'/home/enjalot/code/latent-craft/docs/openalex-search.md',
            'API':'https://api.sciencemadereadable.com/api/data','abstracts':False,
            'status':'Client and tests exist; dataset-package navigation/lookup adapter pending.',
            'identity_rule':'Resolve returned OpenAlex work IDs through the pinned projection-cohort lookup. Preserve outside-map/newer results as source links.',
            'coordinate_rule':'Provider map=true coordinates are not our trained-map coordinates.',
            'hosted_full_corpus_NN_required':False,
            'service_evidence':'Earlier saved live/API probes in search-probe; confirm current limits during integration.'},
        'final_test_queries_used':False,'full125M_projected':False,'source_sha256':sha(Path(__file__))}
    with out.open('x') as f:json.dump(value,f,indent=2);f.write('\n')
    print(json.dumps({'path':str(out),'sha256':sha(out),'selected_coordinates_GiB':rows*20/2**30,
        'full_embedding_cache_GiB':rows*768*2/2**30,'fits_above_floor':value['storage']['full_embedding_cache_fits_above_floor']}))
if __name__=='__main__':run()
