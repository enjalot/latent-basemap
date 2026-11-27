"""Native16D producer repair: dimension-aware allocation for the same diagnostic."""
from .common import *
from .jobs import spec,enqueue
from . import sources,main_fits,profiles,observed_training,scale_loss_diagnostic,locality_loss
from . import dimension_projections_v2 as projections_v2
import numpy as np
import sys,time
REG=ROOT/'registrations/U3-locality-loss-d16-v2.json'


def register():
    files=[__file__,sources.__file__,main_fits.__file__,profiles.__file__,observed_training.__file__,projections_v2.__file__,scale_loss_diagnostic.__file__,locality_loss.__file__]
    immutable(REG,dict(status='registered',experiment_id='UC-U3-locality-loss-d16-v2',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in files],parent=bind(locality_loss.REG),
        repair='Before either16D diagnostic executed, inspection found the imported2D projection helper allocated2columns. Use the already qualified dimension-aware fixed4096 helper. Same weights, roles, graph targets, scalars, kernel, arithmetic and outputs; no scientific hypothesis or gate changes.',
        roster='The two A4M width1024 native16D fits only. Existing2D diagnostic jobs are unchanged.',forecast=dict(each_seconds=600,threads=2,memory_gib=4,disk_gib=.01)))
    for ds in ['openalex','monet']:
        name=f'{ds}-A4000000-w1024-d16-s42'
        enqueue(spec('19b-locality-loss-'+name,MODULE+'.locality_loss_d16_v2',['run',name],threads=2,memory=4,seconds=600,disk=.01,outputs=[ROOT/'locality-loss'/(name+'.json')],card='U3',experiment='UC-U3-locality-loss-d16-v2',registration=REG,sources=files),
            [dict(path=str(SECONDARY/'fits'/name/'fit.json'),status='complete'),dict(path=str(ROOT/'reports/locality-targets-v1.json'),status='complete'),dict(path=str(ROOT/'scale-diagnostics'/(name+'.json')),status='complete')])


def run(name):
    sys.path.insert(0,'/data/latent-basemap/parametric-umap06-site')
    import torch
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);t=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    fp=SECONDARY/'fits'/name/'fit.json';f=read(fp);ds=name.split('-')[0];n=int(f['actual_n']);source=sources.Source(ds);role=source.role(f'train_A_{n}')
    targetp=ROOT/'reports/locality-targets-v1.json';target=read(targetp)['records'][ds][str(n)];rel=dict(np.load(checked(target['targets'])))
    requested=np.r_[np.arange(256),rel['positive_positions'].ravel(),rel['negative_positions'].ravel()];unique=np.unique(requested);order=np.argsort(role.rows[unique]);x=np.empty((len(unique),768),np.float32)
    for begin in range(0,len(unique),20000):
        where=order[begin:begin+20000];x[where]=role[unique[where]]
    positions=np.searchsorted(unique,requested);anchor=positions[:256];positive=positions[256:256+3840].reshape(256,15);negative=positions[256+3840:].reshape(256,15)
    panels=read(ROOT/'data'/ds/'learning-panels-v2/complete.json')['panels'];fitted=np.load(checked(panels['fitted']['vectors']));panelrel=dict(np.load(checked(panels['fitted']['relations'])));cal=np.load(checked(panels['calibration']['vectors']))
    assert np.array_equal(role.ids[:256],np.load(checked(panels['fitted']['ids']))[:256]);truth=observed_training.load_truth(panels['fitted']['truth_directory'])
    scales=read(ROOT/'scale-diagnostics'/(name+'.json'));scale_by_u={v['successful_updates']:v['fitted_calibration_scale'] for v in scales['curves']};result={}
    with threadpool_limits(limits=2):
        for u in [323102,650874]:
            b=f['inference_models'][str(u)];model=ParametricUMAP.load(str(checked(dict(path=b['path'],sha256=b['sha256']))),device='cpu');model.model.eval()
            aa=projections_v2.forward(model,cal[:32]);bb=projections_v2.forward(model,cal[:32][::-1].copy())[::-1];assert np.array_equal(aa,bb)
            z=projections_v2.forward(model,x).astype(np.float64);pz=projections_v2.forward(model,fitted).astype(np.float64)
            posd=np.sum((z[anchor,None]-z[positive])**2,axis=2);negd=np.sum((z[anchor,None]-z[negative])**2,axis=2)
            coarse=np.sum((pz[panelrel['positive_queries']]-pz[panelrel['positive_positions']])**2,axis=1)
            readouts={}
            for label,scale in [('raw',1.),('calibration_scale',scale_by_u[u])]:
                def positive_loss(d):return -np.log(np.clip(1/(1+float(model.a)*(d*scale**2)**float(model.b)),1e-12,1))
                pl=positive_loss(posd).mean(1);nl=-np.log(np.clip(1-1/(1+float(model.a)*(negd*scale**2)**float(model.b)),1e-12,1)).mean(1)
                pc=np.bincount(panelrel['positive_queries'],weights=positive_loss(coarse)*panelrel['positive_weights'],minlength=256)/15
                readouts[label]=dict(scale=float(scale),mean_graph_positive_loss=float(pl.mean()),mean_full_support_uniform_negative_loss=float(nl.mean()),mean_balanced_graph_uniform_loss=float(((pl+nl)/2).mean()),mean_coarse_panel_positive_loss=float(pc.mean()),
                    graph_minus_coarse_positive_loss_quantiles=np.quantile(pl-pc,[0,.1,.5,.9,1]).tolist())
            original=read(SECONDARY/'fits'/name/'curves'/f'u{u}.json')['panels']['fitted']['mean_positive_error']
            result[str(u)]=dict(model=b,readouts=readouts,original_gpu_coarse_positive_loss=original,cpu_minus_gpu_coarse_positive_loss=readouts['raw']['mean_coarse_panel_positive_loss']-original)
    out=ROOT/'locality-loss';out.mkdir(exist_ok=True)
    immutable(out/(name+'.json'),dict(status='complete',registration=bind(REG),dataset=ds,cell=name,fit=bind(fp),targets=bind(targetp),calibration_scale_diagnostic=bind(ROOT/'scale-diagnostics'/(name+'.json')),
        graph_source15_radius_mean=float(rel['graph_cosine_distances'][:,-1].mean()),coarse_panel_source15_radius_mean=float(truth['cutoff'].mean()),
        mean_paired_source_radius_ratio=float(np.mean(rel['graph_cosine_distances'][:,-1]/np.maximum(truth['cutoff'],1e-30))),checkpoints=result,
        selected_support_vectors=len(unique),source_pca_verified_rows=source.verified_rows,inference_calibration_reverse_parity=True,
        scope='Uniform fitted anchors and selected graph edges versus coarse-panel targets; fixed uniform negatives do not reconstruct the adaptive training event law. No convergence or promotion claim.',elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    source.close()



if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
