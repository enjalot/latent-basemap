"""P4 training-only chart construction and qualified native-core extension."""
from .common import *
from .jobs import enqueue,spec
import sys
import time
import numpy as np

REG=ROOT/'registrations/chart-screen-qualification-v1.json'
PREP=ROOT/'reports/chart-preparation-v1.json'
OUT=ROOT/'reports/chart-qualification-v1.json'


def register():
    from . import chart_models,native_detail
    original=ROOT/'registrations/p1-useful-detail-full-support-v1.json'
    r=read(original)
    immutable(REG,dict(status='registered',experiment_id='BDS-P4-chart-qualification-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),portfolio=bind(ROOT/'registrations/portfolio-v1.json'),
        source=bind(__file__),models=bind(chart_models.__file__),native_adapter=bind(native_detail.__file__),
        parent_contract=bind(original),core=r['core'],substrate=r['pilot'],graph=r['graph'],
        question='Can source-fixed hard/soft experts be compared at common eligibility, work and nearly equal parameter counts, and are overlap boundaries substantial?',
        prototypes=dict(count=16,fit_rows='16384 evenly spaced pilot-fit rows',method='MiniBatchKMeans',
            random_state=2026102741,n_init=1,batch_size=2048,max_iter=40,
            postnormalization='unit source rows and unit fitted prototypes',temperature='training median top1/top2 cosine gap divided by log(3), lower bounded1e-4'),
        architecture='Frozen exact overview; one768->512 SiLU shared encoder;16 linear512->2 expert heads with zero initialization and the same training-derived tanh bound. Hard evaluates1 head; soft evaluates2. Both return one point in the parent frame; all references remain eligible.',
        controls='One global512-hidden residual; global532-hidden width control; hard16; soft top2; soft top2 plus.1 normalized shared-ID expert disagreement weighted4*w1*w2. Global width has410174 trainable parameters versus410144 for experts, a recorded30-parameter difference.',
        loss_extension='The original native core is unchanged on disk. A source-hashed AST adapter replaces exactly one loss=umap_loss assignment with an explicit regularizer call. No-penalty arms must be bitwise equal with and without the adapter; correlation_weight remains0.',
        qualification='For each arm: finite16-update fixture, exact frozen overview, zero-init identity, padded request reorder. For soft:16 updates with/without injected hook exactly match weights and sampler RNG. A full-support128-update canary forecasts a separately registered8192 horizon before production admission.',
        stopping='Engineering failure prevents this implementation from execution, not the architecture family. No quality outcome until a distinct fit registration.',
        forecast=dict(cpu_core_hours=1,gpu_stage_hours=.1,preparation_hard_seconds=600,qualification_hard_seconds=300,storage_gib=.9)))
    sources=[__file__,chart_models.__file__,native_detail.__file__,Path(__file__).with_name('common.py')]
    enqueue(spec('chart-preparation-v1',MODULE+'.chart_qualification',['prepare'],threads=4,
        memory=8,seconds=600,disk=.03,outputs=[PREP],card='P4',experiment='BDS-P4-chart-qualification-v1',
        registration=REG,sources=sources))
    job=spec('chart-qualification-v1',MODULE+'.chart_qualification',['qualify'],threads=4,
        memory=24,seconds=300,gpu=True,disk=.9,fit=True,outputs=[OUT],card='P4',
        experiment='BDS-P4-chart-qualification-v1',registration=REG,sources=sources+[r['core']['path']])
    job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
    enqueue(job,dependencies=[dict(path=str(PREP),status='complete')])


def prepare():
    from sklearn.cluster import MiniBatchKMeans
    from threadpoolctl import threadpool_limits
    started=time.monotonic();r=read(REG);checked(r['source']);p=read(checked(r['substrate']))
    x=np.load(checked(p['arrays']['fit.vectors.f32']),mmap_mode='r')
    sample=np.linspace(0,len(x)-1,16384,dtype=np.int64)
    with threadpool_limits(limits=4):
        k=MiniBatchKMeans(n_clusters=16,n_init=1,batch_size=2048,max_iter=40,
            random_state=r['prototypes']['random_state']).fit(x[sample])
        centers=k.cluster_centers_;centers/=np.linalg.norm(centers,axis=1,keepdims=True)
        scores=np.asarray(x[sample])@centers.T;order=np.argsort(-scores,axis=1,kind='stable')[:,:2]
        top=np.take_along_axis(scores,order,axis=1);temp=max(float(np.median(top[:,0]-top[:,1])/np.log(3)),1e-4)
        routes=[];gaps=[];weights=[]
        for begin in range(0,len(x),8192):
            s=np.asarray(x[begin:begin+8192])@centers.T;o=np.argsort(-s,axis=1,kind='stable')[:,:2]
            top=np.take_along_axis(s,o,axis=1);gap=top[:,0]-top[:,1]
            routes.append(o);gaps.append(gap);weights.append(1/(1+np.exp(-gap/temp)))
        routes=np.concatenate(routes);gaps=np.concatenate(gaps);weights=np.concatenate(weights)
        with np.load(checked(p['arrays']['fuzzy_edges'])) as e:
            crossing=routes[e['sources'],0]!=routes[e['targets'],0]
            cross=float(np.mean(crossing));weighted=float(e['weights'][crossing].sum(dtype=np.float64)/e['weights'].sum(dtype=np.float64))
        folder=ROOT/'data/charts-v1';folder.mkdir(exist_ok=False)
        np.savez(folder/'charts.npz',prototypes=centers,temperature=np.asarray(temp),
            pilot_routes=routes,pilot_gaps=gaps,pilot_top1_weights=weights)
        immutable(PREP,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),
            charts=bind(folder/'charts.npz'),temperature=temp,hard_loads=np.bincount(routes[:,0],minlength=16).tolist(),
            top2_loads=np.bincount(routes.ravel(),minlength=16).tolist(),
            gap_quantiles=np.quantile(gaps,[0,.1,.25,.5,.75,.9,1]).tolist(),
            top1_weight_quantiles=np.quantile(weights,[0,.1,.25,.5,.75,.9,1]).tolist(),
            cross_chart_pilot_edge_fraction=cross,cross_chart_pilot_edge_weight_fraction=weighted,
            qualification='Source routing only; geometry, seam quality and learned utility untested.',
            elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def qualify():
    import gc
    import torch
    from . import chart_models as cm,native_detail as nd
    started=time.monotonic();r=read(REG)
    for key in ['source','models','native_adapter','core']:checked(r[key])
    v=read(checked(r['parent_contract']));b=read(checked(v['base']));p=read(checked(v['pilot']));g=read(checked(v['graph']))
    pr=read(PREP)
    with np.load(checked(pr['charts'])) as a:prototypes=a['prototypes'];temp=float(a['temperature'])
    nd.setup(b['umap_vendor_site']);parent_state=torch.load(checked(v['model']),map_location='cpu',weights_only=False)['model_state_dict']
    bound=p['training_coordinate_calibration']['residual_per_axis_bound']
    x=np.load(checked(p['arrays']['fit.vectors.f32']),mmap_mode='r')[:4096]
    edges=ROOT/'fits/p1-qualification-v1/qualification-edges.npz'
    folder=ROOT/'fits/chart-qualification-v1';folder.mkdir(exist_ok=False)
    params=dict(v['training']);params.update(total_steps_estimate=16,n_epochs=5,rankneg_window=1024)
    timings={};counts={};proof=[];previous=None
    for arm,injected in [(a,True) for a in cm.ARMS]+[('soft',False)]:
        torch.manual_seed(2026102742);torch.cuda.manual_seed_all(2026102742)
        m=cm.factory(arm,parent_state,bound,prototypes,temp,injected=injected)(**params)
        m._init_model(768)
        np.testing.assert_array_equal(nd.fixed_forward(m.model,x[:32]),nd.fixed_forward(m.model,x[:32],level=0))
        # fit reinitializes under the same fixed seed; state identity is checked after it.
        torch.manual_seed(2026102742);torch.cuda.manual_seed_all(2026102742)
        hook=nd.SuccessfulCheckpoints(m,[16]);m._checkpoint_step_targets=hook
        tick=time.monotonic();where=folder/(arm+('-injected' if injected else '-original'))
        m.fit(x,precomputed_edges_path=str(edges),random_state=2026102742,verbose=False,checkpoint_dir=str(where))
        torch.cuda.synchronize();elapsed=time.monotonic()-tick
        assert m._train_stats['positive_lr_optimizer_steps']==16 and m._train_stats['nonfinite_loss_skips']==0
        np.testing.assert_array_equal(nd.fixed_forward(m.model,x[:32],level=0),nd.fixed_forward(m.model.overview,x[:32]))
        pred=nd.fixed_forward(m.model,x[:32]);np.testing.assert_array_equal(pred[[17,0,31]],nd.fixed_forward(m.model,x[[17,0,31]]))
        checkpoint=where/'ckpt-step16.pt';ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if arm=='soft':
            current={k:a.cpu().clone() for k,a in m.model.state_dict().items()}
            if injected:previous=(current,ck['loader_gen'])
            else:
                assert all(torch.equal(a,current[k]) for k,a in previous[0].items())
                assert torch.equal(previous[1],ck['loader_gen']);proof.append('No-penalty AST adapter exactly matches unchanged native training weights and sampler RNG.')
        if injected:
            timings[arm]=elapsed;counts[arm]=sum(a.numel() for a in m.model.parameters() if a.requires_grad)
        proof.append(arm+': exact zero initialization, frozen overview, finite16 updates, padded request reorder')
        del m,ck;gc.collect();torch.cuda.empty_cache()
    full=nd.SelectedNormalized(b['inputs']['train_vectors'],np.load(checked(g['parent_positions'])))
    params=dict(v['training']);params.update(total_steps_estimate=8192,n_epochs=5)
    m=cm.factory('soft',parent_state,bound,prototypes,temp)(**params)
    hook=nd.SuccessfulCheckpoints(m,[128],stop_at=128);m._checkpoint_step_targets=hook
    tick=time.monotonic();m.fit(full,precomputed_edges_path=str(checked(g['edges'])),random_state=2026102742,
        verbose=False,checkpoint_dir=str(folder/'full-canary'))
    torch.cuda.synchronize();elapsed=time.monotonic()-tick
    forecast=max(elapsed-float(getattr(m,'_setup_seconds',0)),0)*8192/128*2+120
    immutable(OUT,dict(status='passed',experiment_id=r['experiment_id'],registration=bind(REG),preparation=bind(PREP),
        checks=proof,trainable_parameters=counts,small_fixture_seconds=timings,
        full128_seconds=elapsed,conservative_soft8192_forecast_seconds=forecast,
        overlap_regularizer='Coefficient.1, normalized expert displacement; qualified as explicit objective change only in agreement arm.',
        quality_scored=False,elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
