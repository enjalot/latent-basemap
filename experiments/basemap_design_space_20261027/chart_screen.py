"""P4 independent hard/soft/shared-expert screen at common global eligibility."""
from .common import *
from .jobs import enqueue,spec
import sys
import time
import numpy as np

REG=ROOT/'registrations/chart-screen-v1.json'
OUT=ROOT/'reports/chart-screen-v1.json'
ARMS=['one','width','hard','soft','agreement']


def register():
    from . import chart_models,native_detail,p1_evaluate
    qualification=ROOT/'reports/chart-qualification-v2.json';q=read(qualification);assert q['status']=='passed'
    qr=read(checked(q['registration']));v=read(checked(qr['parent_contract']))
    forecasts={a:q['conservative_soft8192_forecast_seconds']*q['small_fixture_seconds'][a]/q['small_fixture_seconds']['soft']+60 for a in ARMS}
    assert max(forecasts.values())<1050
    kwargs=dict(v['training']);kwargs.update(total_steps_estimate=8192,n_epochs=5)
    immutable(REG,dict(status='registered',experiment_id='BDS-P4-chart-screen-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),portfolio=bind(ROOT/'registrations/portfolio-v1.json'),
        source=bind(__file__),models=bind(chart_models.__file__),adapter=bind(native_detail.__file__),
        qualification=bind(qualification),preparation=q['preparation'],parent_contract=qr['parent_contract'],
        evaluation_control=bind(ROOT/'reports/p1-projection-v1.json'),evaluation_contract=bind(p1_evaluate.REG),
        evaluation_source=bind(p1_evaluate.__file__),core=v['core'],training=kwargs,
        arms=ARMS,seed=2026102742,successful_checkpoints=[4096,8192],positive_pairs_per_update=1638,
        question='At fixed graph, pair draws and global eligibility, do local experts or soft overlap change the joint detail/seam/movement/cost profile?',
        intervention=qr['architecture'],controls=qr['controls'],loss_extension=qr['loss_extension'],
        primary=dict(contrasts=['soft minus hard at8192','agreement minus soft at8192'],
            B15_useful_margin=.005,uncertainty='10000 paired identity-family bootstrap draws;97.5% pointwise intervals for two primary contrasts. Six-budget95% intervals descriptive.',
            seam='Expert disagreement on fixed source-router boundary queries, gap below training25th percentile;10% relative decrease is a mechanism finding only if source recovery is separately acceptable.'),
        secondary='Both checkpoints, one/width capacity controls, all6 budgets, zero/inverse tails, source excess, density/collisions, native-frame movement and top15 turnover. All reference IDs remain eligible; no candidate filtering.',
        exposure='Same1024 already-exposed OpenAlex queries and heldout1M as P1; training support excludes whole internal-validation families. No claim on fitted or internal-validation quality from this panel.',
        forecast_seconds=forecasts,hard_per_arm_seconds=1050,
        fit_projection_policy='Each GPU arm writes both checkpoint projections before release. Independent CPU scoring can run while the next arm trains.',
        stopping='One common8192 horizon with4096 prefix; no outcome-driven changes. Failed qualification or resource stop is unresolved, not family rejection.',
        promotion='not_assessed'))
    sources=[__file__,chart_models.__file__,native_detail.__file__,p1_evaluate.__file__,Path(__file__).with_name('common.py'),v['core']['path']]
    for arm in ARMS:
        fit=ROOT/'fits'/('p4-'+arm+'-v1')/'fit.json'
        job=spec('p4-fit-'+arm+'-v1',MODULE+'.chart_screen',['fit',arm],threads=4,memory=24,
            seconds=1050,gpu=True,disk=1.2,fit=True,outputs=[fit],card='P4',experiment='BDS-P4-chart-screen-v1',registration=REG,sources=sources)
        job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
        enqueue(job)
        score_path=ROOT/'scores/p4-v1'/arm/'summary.json'
        enqueue(spec('p4-score-'+arm+'-v1',MODULE+'.chart_screen',['score',arm],threads=2,memory=8,
            seconds=300,disk=.03,outputs=[score_path],card='P4',experiment='BDS-P4-chart-screen-v1',
            registration=REG,sources=sources),dependencies=[dict(path=str(fit),status='complete')])
    enqueue(spec('p4-report-v1',MODULE+'.chart_screen',['report'],threads=2,memory=6,
        seconds=300,disk=.01,outputs=[OUT],card='P4',experiment='BDS-P4-chart-screen-v1',
        registration=REG,sources=sources),dependencies=[dict(path=str(ROOT/'scores/p4-v1'/arm/'summary.json'),status='complete') for arm in ARMS])


def fit(arm):
    import torch
    from . import chart_models as cm,native_detail as nd,p1_evaluate
    from experiments.openalex_scale48_20261024.public_source import Source
    from experiments.scale_explained_20261026.dose_fit import model_state_sha
    start=time.monotonic();r=read(REG)
    for key in ['source','models','adapter','core','qualification']:checked(r[key])
    v=read(checked(r['parent_contract']));b=read(checked(v['base']));p=read(checked(v['pilot']));g=read(checked(v['graph']));pr=read(checked(r['preparation']))
    with np.load(checked(pr['charts'])) as a:prototypes=a['prototypes'];temp=float(a['temperature'])
    nd.setup(b['umap_vendor_site'])
    torch.manual_seed(r['seed']);torch.cuda.manual_seed_all(r['seed'])
    parent=torch.load(checked(v['model']),map_location='cpu',weights_only=False)['model_state_dict']
    m=cm.factory(arm,parent,p['training_coordinate_calibration']['residual_per_axis_bound'],prototypes,temp)(**r['training'])
    hook=nd.SuccessfulCheckpoints(m,r['successful_checkpoints']);m._checkpoint_step_targets=hook
    features=nd.SelectedNormalized(b['inputs']['train_vectors'],np.load(checked(g['parent_positions'])))
    folder=ROOT/'fits'/('p4-'+arm+'-v1');folder.mkdir(exist_ok=False)
    tick=time.monotonic();m.fit(features,precomputed_edges_path=str(checked(g['edges'])),random_state=r['seed'],
        verbose=False,checkpoint_dir=str(folder/'checkpoints'))
    torch.cuda.synchronize();fit_seconds=time.monotonic()-tick
    assert m._train_stats['positive_lr_optimizer_steps']==8192
    assert m._train_stats['nonfinite_loss_skips']==m._train_stats['nonfinite_gradient_skips']==m._train_stats['amp_overflow_skips']==0
    assert model_state_sha(m.model.overview)==read(checked(v['parent']))['trained_state_sha256']
    _,roles,_,_,selection,qi,ri,_=p1_evaluate.panel();control=read(checked(r['evaluation_control']))
    source=Source('openalex-denseon');maps={};samplers={};disagreement={};projection_seconds={}
    for updates in r['successful_checkpoints']:
        checkpoint=folder/'checkpoints'/f'ckpt-step{updates}.pt';ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
        samplers[str(updates)]=hashlib.sha256(ck['loader_gen'].numpy().tobytes()).hexdigest()
        m.model.load_state_dict(ck['model']);m.model.eval();maps[str(updates)]={};tick=time.monotonic()
        for role,positions in [('dev_queries',selection),('ref_heldout',np.arange(len(ri)))]:
            output=np.empty((len(positions),2),np.float32)
            for begin in range(0,len(positions),8192):
                x=source.vectors(role,positions[begin:begin+8192],normalize=True)
                output[begin:begin+len(x)]=nd.fixed_forward(m.model,x)
            path=folder/(str(updates)+'-'+role+'.npy');np.save(path,output);maps[str(updates)][role]=bind(path)
        projection_seconds[str(updates)]=time.monotonic()-tick
        x=source.vectors('dev_queries',selection,normalize=True)
        np.testing.assert_array_equal(nd.fixed_forward(m.model,x,level=0),np.load(control['maps']['parent']['dev_queries']['path']))
        with torch.inference_mode():
            tx=torch.from_numpy(x).cuda();idx,w=m.model.routing(tx)
            gap=(tx@m.model.prototypes.T).gather(1,idx);gap=gap[:,0]-gap[:,1]
            if m.model.head_count==16:
                h=m.model.encoder(tx);z=torch.tanh(torch.einsum('nkdh,nh->nkd',m.model.head_weight[idx],h)+m.model.head_bias[idx])
                d=torch.linalg.norm(z[:,0]-z[:,1],dim=1).cpu().numpy()
            else:d=np.zeros(len(x))
            raw=np.column_stack((gap.cpu().numpy(),w[:,0].cpu().numpy(),d))
        path=folder/(str(updates)+'-overlap.npy');np.save(path,raw);disagreement[str(updates)]=bind(path)
    source.close()
    immutable(folder/'fit.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),arm=arm,
        maps=maps,sampler_hashes=samplers,rank_order_hashes=m.rank_refresh_identity,stats=m._train_stats,
        overlap_arrays=disagreement,trainable_parameters=sum(v.numel() for v in m.model.parameters() if v.requires_grad),
        checkpoints=[bind(folder/'checkpoints'/f'ckpt-step{u}.pt') for u in r['successful_checkpoints']],
        exact_overview=True,fit_seconds=fit_seconds,projection_seconds=projection_seconds,
        mean_training_overlap_penalty=float(m.overlap_penalty_sum.cpu())/max(m.overlap_batches,1),
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def score(arm):
    from scipy.stats import spearmanr
    from . import p1_evaluate
    from experiments.scale_explained_20261026 import map_score
    from experiments.benchmark_20261019 import metrics
    from experiments.openalex_scale48_20261024.public_source import Source
    start=time.monotonic();r=read(REG);fp=ROOT/'fits'/('p4-'+arm+'-v1')/'fit.json';f=read(fp)
    _,_,_,_,selection,qi,ri,t=p1_evaluate.panel();control=read(checked(r['evaluation_control']))
    pr=read(checked(r['preparation']));threshold=pr['gap_quantiles'][2]
    parentref=np.load(control['maps']['parent']['ref_heldout']['path']);parentq=np.load(control['maps']['parent']['dev_queries']['path'])
    source=Source('openalex-denseon');panels={};folder=ROOT/'scores/p4-v1'/arm
    for updates in r['successful_checkpoints']:
        maps=f['maps'][str(updates)];q=np.load(checked(maps['dev_queries']));refs=np.load(checked(maps['ref_heldout']))
        result,witness=map_score.global_score(q,refs,qi,ri,t,dict(fit=bind(fp),checkpoint=updates,global_eligibility=True))
        excess,receipt=metrics._top15_source_excess(source.store,source.arrays('ref_heldout')[0],
            source.vectors('dev_queries',selection),result,t['cutoff'],t['metric'])
        result['top15_source_distance_excess']=excess;saved=map_score.save(folder/str(updates),result)
        overlap=np.load(checked(f['overlap_arrays'][str(updates)]));boundary=overlap[:,0]<=threshold
        rho=float(spearmanr(t['cutoff'],np.sqrt(result['map_top15_distance_squared'][:,-1])).statistic)
        panels[str(updates)]=dict(**saved,source_excess=metrics._distance_excess_summary(excess),source_read_receipt=receipt,
            witnesses=witness,density=dict(source_map_k15_radius_spearman=rho,exact_reference_collisions=len(refs)-len(np.unique(refs,axis=0))),
            movement={key:np.quantile(np.linalg.norm(a-b,axis=1),[.5,.95,.99,1]).tolist()
                for key,a,b in [('queries',q,parentq),('references',refs,parentref)]},
            overlap=dict(boundary_count=int(boundary.sum()),boundary_mean_disagreement=float(overlap[boundary,2].mean()),
                interior_mean_disagreement=float(overlap[~boundary,2].mean()),all_mean_disagreement=float(overlap[:,2].mean())),
            boundary_means=result['recall'][boundary].mean(0).tolist(),interior_means=result['recall'][~boundary].mean(0).tolist())
    source.close();immutable(folder/'summary.json',dict(status='complete',arm=arm,registration=bind(REG),fit=bind(fp),
        panels=panels,elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def report():
    from .p1_evaluate import bootstrap,COHORT
    r=read(REG);values={a:read(ROOT/'scores/p4-v1'/a/'summary.json') for a in ARMS}
    fits={a:read(checked(v['fit'])) for a,v in values.items()};reference=fits['one']
    assert all(v['sampler_hashes']==reference['sampler_hashes'] and v['rank_order_hashes']==reference['rank_order_hashes'] for v in fits.values())
    groups=np.load(read(COHORT)['arrays']['identity_components']['path']);contrasts={}
    for u in r['successful_checkpoints']:
        scores={a:np.load(checked(v['panels'][str(u)]['arrays']['recall'])) for a,v in values.items()}
        for a,b in [('width','one'),('hard','width'),('soft','hard'),('agreement','soft')]:
            record=bootstrap(scores[a]-scores[b],groups)
            # The shared helper also retains a stricter98.75% interval. Compute
            # registered97.5% from the same deterministic family resamples.
            delta=scores[a]-scores[b];unique,inv=np.unique(groups,return_inverse=True)
            sums=np.zeros((len(unique),6));np.add.at(sums,inv,delta);counts=np.bincount(inv)
            rng=np.random.default_rng(2026102705);draw=[]
            for _ in range(100):
                ix=rng.integers(0,len(unique),(100,len(unique)));draw.extend(sums[ix].sum(1)/counts[ix].sum(1)[:,None])
            record['ci97_5']=np.quantile(draw,[.0125,.9875],axis=0).tolist()
            contrasts[f'{a} minus {b} at{u}']=record
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),
        scores={a:bind(ROOT/'scores/p4-v1'/a/'summary.json') for a in ARMS},
        profiles={a:v['panels'] for a,v in values.items()},contrasts=contrasts,
        parameters={a:f['trainable_parameters'] for a,f in fits.items()},
        decisions=dict(validity='Common support/pair events; matching sampler and frozen-parent rank hashes; exact overview; global eligibility.',
            mechanism='Hard routing, soft blending and explicit shared-ID agreement separated from near-exact capacity control.',
            utility='Initial exposed1024-query screen; full profile and boundary/interior summaries retained.',promotion='not_assessed'),
        completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
