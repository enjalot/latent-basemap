"""Frozen global pilot evaluation for both useful-detail checkpoints."""
from .common import *
from .jobs import enqueue,spec
import sys
import time
import numpy as np

REG=ROOT/'registrations/p1-evaluation-v1.json'
COHORT=ROOT/'reports/p1-control-cohorts-v1.json'
PROJ=ROOT/'reports/p1-projection-v1.json'
OUT=ROOT/'reports/p1-useful-detail-v1.json'
ARMS=['parent','flat-16384','flat-32768','residual-16384','residual-32768']


def register():
    from . import native_detail
    from experiments.scale_explained_20261026 import map_score,rank_f64
    from experiments.benchmark_20261019 import metrics
    from experiments.openalex_scale48_20261024 import public_source,recall_budget_core
    training=ROOT/'registrations/p1-useful-detail-full-support-v1.json';r=read(training)
    b=read(checked(r['base']));graph=read(Path(b['graph']['directory'])/'graph_receipt.json')
    truth=read(PRIOR/'registrations/support-update-scoring-v1.json')['truth']
    dist=graph['artifacts']['knn_cosine_distances.npy']
    immutable(REG,dict(status='registered',experiment_id='BDS-P1-A-evaluation-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),training=bind(training),source=bind(__file__),
        adapter=bind(native_detail.__file__),rank_adapter=bind(rank_f64.__file__),
        rank_orchestration=bind(map_score.__file__),metric=bind(metrics.__file__),
        source_reader=bind(public_source.__file__),inverse_core=bind(recall_budget_core.__file__),
        truth=truth,roles=bind(ROOT/'reports/data-roles-v1.json'),
        source_knn_radius={k:dist[k] for k in ['path','sha256']},
        arms=ARMS,checkpoints=r['successful_checkpoints'],primary=r['primary'],
        inference='Frozen normalized FP32 source vectors; all arms in fixed8192 padded batches with FP32 arithmetic and noTF32. Five maps share exactly the same query/reference selectors. Reproject the parent through this same path and audit difference from retained coordinates.',
        cohort_policy='Before any candidate scoring, freeze source-density quartiles from allowed training kNN radii; boundary proximity from parent training coordinate octile-grid lines; parent-density quartiles from8192 fit rows queried against the full parent training map. Apply unchanged thresholds to exposed query controls; source/ref population-size difference is explicit.',
        density='Query source k15 cutoff versus map k15 radius Spearman; map radius distribution; exact reference coordinate collisions; fixed parent-derived8x8 grid occupancy. No uniform occupancy objective.',
        movement='Native-frame reference/query p50/p95/p99/max displacement and query top15 turnover relative to same-path parent. Rigid alignment is secondary only if later requested by a registered diagnostic.',
        intervals='10000 paired identity-family draws. Original four B15 contrasts retain98.75% intervals; all six budgets and cohorts have descriptive95% intervals. Fit seed=1.',
        scope='1024 preselected exposed development queries versus1M unchanged heldout references; fitted and internal-validation quality are not assessed by this global screen and must not be inferred from training loss.',
        forecast=dict(projection_gpu_seconds=160,projection_hard_seconds=180,score_cpu_core_hours=.5,
            per_score_hard_seconds=300,cohort_hard_seconds=180,report_hard_seconds=180,
            storage_gib=.15),promotion='not_assessed'))
    common=[__file__,Path(__file__).with_name('common.py')]
    enqueue(spec('p1-control-cohorts-v1',MODULE+'.p1_evaluate',['cohorts'],threads=2,memory=8,
        seconds=180,disk=.01,outputs=[COHORT],card='P1',experiment='BDS-P1-A-evaluation-v1',
        registration=REG,sources=common))
    job=spec('p1-project-v1',MODULE+'.p1_evaluate',['project'],threads=4,memory=24,
        seconds=180,gpu=True,disk=.08,outputs=[PROJ],card='P1',experiment='BDS-P1-A-evaluation-v1',
        registration=REG,sources=common+[native_detail.__file__,public_source.__file__,r['core']['path']])
    job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
    enqueue(job,dependencies=[dict(path=str(COHORT),status='complete')]+[
        dict(path=str(ROOT/'fits'/('p1-'+arm+'-v1')/'fit.json'),status='complete') for arm in ['flat','residual']])
    for arm in ARMS:
        enqueue(spec('p1-score-'+arm+'-v1',MODULE+'.p1_evaluate',['score',arm],threads=2,
            memory=8,seconds=300,disk=.02,outputs=[ROOT/'scores/p1-v1'/arm/'summary.json'],
            card='P1',experiment='BDS-P1-A-evaluation-v1',registration=REG,
            sources=common+[map_score.__file__,rank_f64.__file__,metrics.__file__,public_source.__file__,recall_budget_core.__file__]),
            dependencies=[dict(path=str(PROJ),status='complete')])
    enqueue(spec('p1-report-v1',MODULE+'.p1_evaluate',['report'],threads=2,memory=6,
        seconds=180,disk=.01,outputs=[OUT],card='P1',experiment='BDS-P1-A-evaluation-v1',
        registration=REG,sources=common),dependencies=[
            dict(path=str(ROOT/'scores/p1-v1'/arm/'summary.json'),status='complete') for arm in ARMS])


def panel():
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.benchmark_20261019.truth import array_sha256
    r=read(REG);roles=read(checked(r['roles']));v=read(checked(r['training']));b=read(checked(v['base']))
    selected=np.load(checked(roles['arrays']['dev.parent_positions']))
    qi=np.load(checked(roles['arrays']['dev.stable_ids'])).astype(np.int64)
    ri=np.load(b['roles']['ref_heldout']['ids']).astype(np.int64)
    meta,a=_load_truth_panel(checked(r['truth']).parent)
    chunks=[np.arange(a['offsets'][i],a['offsets'][i+1]) for i in selected]
    ix=np.concatenate(chunks);t={**meta,**a}
    for k in ['ids','weights']:t[k]=a[k][ix]
    t['offsets']=np.r_[0,np.cumsum([len(v) for v in chunks])]
    for k in ['cutoff','eligible_counts']:
        if k in a:t[k]=a[k][selected]
    t['query_ids_sha256']=array_sha256(qi)
    return r,roles,v,b,selected,qi,ri,t


def cohorts():
    from scipy.spatial import cKDTree
    started=time.monotonic();r,roles,v,b,selected,qi,ri,t=panel()
    f=read(checked(v['parent']));coords=f['inference_roles']
    train=np.load(coords['train']['coordinates']['path'],mmap_mode='r')
    queries=np.load(coords['dev_queries']['coordinates']['path'])[selected]
    fit=np.load(checked(roles['arrays']['fit.parent_positions']))
    sample=fit[np.linspace(0,len(fit)-1,8192,dtype=np.int64)]
    bins=[np.quantile(train[fit,axis],np.linspace(0,1,9)) for axis in range(2)]
    def boundary(z):return np.minimum.reduce([np.min(np.abs(z[:,axis,None]-bins[axis][None,1:-1]),axis=1) for axis in range(2)])
    near_threshold=float(np.quantile(boundary(train[sample]),.25))
    tree=cKDTree(train);fit_radius=tree.query(train[sample],k=16,workers=2)[0][:,-1]
    qradius=tree.query(queries,k=15,workers=2)[0][:,-1]
    parent_threshold=np.quantile(fit_radius,[.25,.75])
    sd=np.load(checked(r['source_knn_radius']),mmap_mode='r')
    source_threshold=np.quantile(sd[fit,-1],[.25,.75])
    arrays=dict(source_density=np.digitize(t['cutoff'],source_threshold),
        parent_density=np.digitize(qradius,parent_threshold),
        boundary=(boundary(queries)<=near_threshold).astype(np.int32),
        query_ids=qi,reference_ids=ri,query_parent_positions=selected,
        identity_components=np.load(checked(roles['arrays']['dev.components'])))
    folder=ROOT/'data/p1-cohorts-v1';folder.mkdir(exist_ok=False);saved={}
    for k,a in arrays.items():path=folder/(k+'.npy');np.save(path,a);saved[k]=bind(path)
    immutable(COHORT,dict(status='complete',registration=bind(REG),arrays=saved,
        source_radius_thresholds=source_threshold.tolist(),parent_radius_thresholds=parent_threshold.tolist(),
        boundary_threshold=near_threshold,grid_edges=[v.tolist() for v in bins],
        cohort_counts={k:np.bincount(arrays[k]).tolist() for k in ['source_density','parent_density','boundary']},
        candidate_outcomes_opened=False,source_density_scope='Training ANN k15 on2M controls; query exact k15 on1M references. Thresholds frozen despite population-size difference.',
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def project():
    import torch
    from . import native_detail as nd
    from experiments.openalex_scale48_20261024.public_source import Source
    started=time.monotonic();r,roles,v,b,selected,qi,ri,t=panel();checked(r['adapter'])
    nd.setup(b['umap_vendor_site'])
    parent_state=torch.load(checked(v['model']),map_location='cpu',weights_only=False)['model_state_dict']
    p=read(checked(v['pilot']));bound=p['training_coordinate_calibration']['residual_per_axis_bound']
    fits={arm:read(ROOT/'fits'/('p1-'+arm+'-v1')/'fit.json') for arm in ['flat','residual']}
    assert fits['flat']['rank_order_hashes']==fits['residual']['rank_order_hashes']
    for a,c in zip(fits['flat']['checkpoints'],fits['residual']['checkpoints']):
        assert a['successful_updates']==c['successful_updates'] and a['sampler_state_sha256']==c['sampler_state_sha256']
    models={}
    for arm in ARMS:
        kind='flat' if arm=='parent' else arm.split('-')[0]
        m=nd.model_factory(kind,parent_state,bound)(**v['training']);m._init_model(768)
        if arm!='parent':
            cp=next(a for a in fits[kind]['checkpoints'] if a['successful_updates']==int(arm.split('-')[1]))
            m.model.load_state_dict(torch.load(checked(cp['checkpoint']),map_location='cpu',weights_only=False)['model'])
        models[arm]=m.model.eval();del m
    source=Source('openalex-denseon');np.testing.assert_array_equal(source.arrays('dev_queries')[1][selected],qi)
    np.testing.assert_array_equal(source.arrays('ref_heldout')[1],ri)
    folder=ROOT/'coords/p1-v1';folder.mkdir(parents=True,exist_ok=False);outputs={a:{} for a in ARMS};timing={}
    for role,positions in [('dev_queries',selected),('ref_heldout',np.arange(len(ri)))]:
        maps={a:np.empty((len(positions),2),np.float32) for a in ARMS};ticks={a:0. for a in ARMS}
        for begin in range(0,len(positions),8192):
            x=source.vectors(role,positions[begin:begin+8192],normalize=True)
            for arm,model in models.items():
                tick=time.monotonic();maps[arm][begin:begin+len(x)]=nd.fixed_forward(model,x)
                ticks[arm]+=time.monotonic()-tick
        for arm,a in maps.items():
            path=folder/(arm+'-'+role+'.npy');np.save(path,a);outputs[arm][role]=bind(path)
        timing[role]=ticks
    fixture=source.vectors('dev_queries',selected[:32],normalize=True)
    for arm in ['residual-16384','residual-32768']:
        np.testing.assert_array_equal(nd.fixed_forward(models[arm],fixture,level=0),nd.fixed_forward(models['parent'],fixture))
    for arm,m in models.items():
        z=nd.fixed_forward(m,fixture);np.testing.assert_array_equal(z[[17,0,31]],nd.fixed_forward(m,fixture[[17,0,31]]))
    source.close();f=read(checked(v['parent']));difference={}
    for role in ['dev_queries','ref_heldout']:
        old=np.load(f['inference_roles'][role]['coordinates']['path'],mmap_mode='r')
        if role=='dev_queries':old=old[selected]
        new=np.load(outputs['parent'][role]['path'])
        difference[role]=dict(max_abs=float(np.max(np.abs(new-old))),exact_equal=bool(np.array_equal(new,old)))
    immutable(PROJ,dict(status='complete',registration=bind(REG),cohorts=bind(COHORT),maps=outputs,
        fits={a:bind(ROOT/'fits'/('p1-'+a+'-v1')/'fit.json') for a in fits},
        matched_sampler_states=True,matched_rank_order_hashes=True,exact_overview=True,request_reorder_exact=True,
        parent_reprojection_difference=difference,projection_seconds=timing,
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def score(arm):
    from scipy.stats import spearmanr
    from experiments.scale_explained_20261026 import map_score
    from experiments.benchmark_20261019 import metrics
    from experiments.openalex_scale48_20261024.public_source import Source
    start=time.monotonic();r,roles,v,b,selected,qi,ri,t=panel();p=read(PROJ)
    q=np.load(checked(p['maps'][arm]['dev_queries']));ref=np.load(checked(p['maps'][arm]['ref_heldout']))
    identity=dict(campaign=bind(ROOT/'campaign.json'),arm=arm,projection=bind(PROJ),truth=r['truth'],roles=r['roles'])
    result,witness=map_score.global_score(q,ref,qi,ri,t,identity)
    source=Source('openalex-denseon')
    excess,receipt=metrics._top15_source_excess(source.store,source.arrays('ref_heldout')[0],
        source.vectors('dev_queries',selected),result,t['cutoff'],t['metric']);source.close()
    result['top15_source_distance_excess']=excess
    folder=ROOT/'scores/p1-v1'/arm;saved=map_score.save(folder,result)
    parentq=np.load(p['maps']['parent']['dev_queries']['path']);parentref=np.load(p['maps']['parent']['ref_heldout']['path'])
    movement={role:np.quantile(np.linalg.norm(a-c,axis=1),[.5,.95,.99,1]).tolist()
        for role,a,c in [('queries',q,parentq),('references',ref,parentref)]}
    radius=np.sqrt(result['map_top15_distance_squared'][:,-1]);rho=float(spearmanr(t['cutoff'],radius).statistic)
    cohort=read(COHORT);occupancy=np.histogram2d(ref[:,0],ref[:,1],bins=cohort['grid_edges'])[0]
    immutable(folder/'summary.json',dict(status='complete',identity=identity,registration=bind(REG),
        **saved,score=metrics._summary(result),source_distance_excess=metrics._distance_excess_summary(excess),
        source_read_receipt=receipt,rank_witnesses=witness,movement_quantiles_p50_p95_p99_max=movement,
        density=dict(source_map_k15_radius_spearman=rho if np.isfinite(rho) else None,
            radius_quantiles=np.quantile(radius,[0,.1,.5,.9,1]).tolist(),
            exact_reference_coordinate_collisions=len(ref)-len(np.unique(ref,axis=0)),
            fixed_grid_empty_fraction=float(np.mean(occupancy==0)),fixed_grid_occupancy_cv=float(np.std(occupancy)/max(np.mean(occupancy),1)),
            fixed_grid_outside_rows=int(len(ref)-occupancy.sum())),
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def bootstrap(delta,groups):
    unique,inverse=np.unique(groups,return_inverse=True);sums=np.zeros((len(unique),delta.shape[1]))
    counts=np.bincount(inverse);np.add.at(sums,inverse,delta)
    rng=np.random.default_rng(2026102705);values=[]
    for _ in range(100):
        ix=rng.integers(0,len(unique),(100,len(unique)))
        values.extend(sums[ix].sum(1)/counts[ix].sum(1)[:,None])
    a=np.asarray(values)
    return dict(mean=delta.mean(0).tolist(),ci95=np.quantile(a,[.025,.975],axis=0).tolist(),
        ci98_75=np.quantile(a,[.00625,.99375],axis=0).tolist(),query_rows=len(delta),identity_families=len(unique))


def report():
    started=time.monotonic();r=read(REG);cohort=read(COHORT)
    group=np.load(checked(cohort['arrays']['identity_components']))
    summaries={arm:read(ROOT/'scores/p1-v1'/arm/'summary.json') for arm in ARMS}
    values={arm:np.load(checked(s['arrays']['recall'])) for arm,s in summaries.items()}
    parent_top=np.load(checked(summaries['parent']['arrays']['map_top15_reference_ids']))
    contrasts={};cohorts={}
    for updates in r['checkpoints']:
        for control in ['parent','flat-'+str(updates)]:
            candidate='residual-'+str(updates);key=candidate+' minus '+control
            delta=values[candidate]-values[control];contrasts[key]=bootstrap(delta,group)
            cohorts[key]={}
            for label in ['source_density','parent_density','boundary']:
                labels=np.load(checked(cohort['arrays'][label]));cohorts[key][label]={}
                for level in np.unique(labels):
                    mask=labels==level
                    cohorts[key][label][str(level)]=bootstrap(delta[mask],group[mask]) if mask.sum()>=30 else dict(rows=int(mask.sum()),status='too_small_for_interval')
    turnover={}
    for arm,s in summaries.items():
        top=np.load(checked(s['arrays']['map_top15_reference_ids']))
        changed=np.array([1-len(set(a)&set(b))/15 for a,b in zip(top,parent_top)])
        turnover[arm]=dict(mean=float(changed.mean()),quantiles=np.quantile(changed,[.5,.95,.99]).tolist())
    utility={k:('useful_margin_supported' if v['ci98_75'][0][0]>.005 else
        'useful_margin_excluded_in_this_screen' if v['ci98_75'][1][0]<.005 else 'unresolved') for k,v in contrasts.items()}
    immutable(OUT,dict(status='complete',experiment_id='BDS-P1-A-full-support-v1',registration=bind(REG),
        arms={a:dict(report=bind(ROOT/'scores/p1-v1'/a/'summary.json'),means=s['means'],
            zero_fraction=s['zero_fraction'],inverse=s['inverse_summary'],density=s['density'],
            movement=s['movement_quantiles_p50_p95_p99_max']) for a,s in summaries.items()},
        contrasts=contrasts,cohort_contrasts=cohorts,top15_turnover=turnover,
        decisions=dict(validity='Exact overview, matched pair-sampler states, checkpoint horizons and rank orders; scalar rank witnesses retained.',
            mechanism='Bounded residual versus matched flat continuation; no claim of sharing across learned scales.',
            utility=utility,promotion='not_assessed'),
        limitations=['One fit seed and fixed exposed1024-query roster.','Different capacity and trainable-parameter cost are part of the recorded architecture intervention.',
            'Fitted/internal-validation retrieval not measured here.','Native frame motion and tails may disagree with mean recovery.'],
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
