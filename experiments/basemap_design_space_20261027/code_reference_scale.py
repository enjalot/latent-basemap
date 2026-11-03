"""Frozen compressed-code frontier on all exposed MONET queries and1M references."""
from .common import *
from .jobs import enqueue,spec
import numpy as np
import sys
import time

REG=ROOT/'registrations/code-reference-scale-v1.json'
OUT=ROOT/'reports/code-reference-scale-v1.json'
FOLDER=ROOT/'projections/code-reference-scale-v1'
ENDPOINTS=['pca16','pca32','pca96','independent96','nested96']
KEYS=['native2']+[e+'-'+p for e in ENDPOINTS for p in ['fp32','int8']]


def register():
    from . import wide_code_rank,code_learning_models,code_learning_screen,scale_models,code_precision
    from experiments.benchmark_20261019 import metrics,truth,density_curve_score_v4
    from experiments.openalex_scale48_20261024 import public_source,recall_budget_core
    audit=ROOT/'reports/followup-audit-precision-v2.json';a=read(audit);assert a['status']=='complete'
    qualification=ROOT/'reports/wide-code-rank-qualification-v1.json';q=read(qualification);assert q['qualification_passed']
    forecast=sum(q['benchmark'][str(w)]['forecast4096_safety2_wall_seconds']*count for w,count in [(16,2),(32,2),(96,6)])
    immutable(REG,dict(status='registered',experiment_id='BDS-P5-reference-scale-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),
        source=bind(__file__),audit=bind(audit),rank_qualification=bind(qualification),ranker=bind(wide_code_rank.__file__),models=bind(code_learning_models.__file__),
        project_core=bind(code_learning_screen.__file__),checkpoint=bind(scale_models.__file__),pca_core=bind(code_precision.__file__),
        metric=bind(metrics.__file__),truth_source=bind(truth.__file__),truth_loader=bind(density_curve_score_v4.__file__),reader=bind(public_source.__file__),inverse=bind(recall_budget_core.__file__),
        question='Do previously frozen compressed retrieval codes retain their precision/quality frontier when the complete1M reference role and4096 exposed queries replace the small conditional panel?',
        data='Exact audited4096 exposed dev queries/1M heldout references, original stored1536D FP16 cosine source truth. Frozen query family IDs and truth-derived density quartiles precede candidate outcomes. No training, new calibration, confirmation or predecessor fresh/reserve access.',
        endpoints=ENDPOINTS,precision='FP32 queries; FP32 or training-calibrated int8 references, decodedFP32 without renormalization. Reuse original PCA means/bases/scales and final learned encoders/scales exactly. No FP16 expansion: it was already descriptive in screening.',
        mechanism='All references eligible; this is exhaustive code retrieval, with native2 only a separately labeled geometry control. No display, ANN, browser latency or new projector claim. Normalize each PCA prefix independently; learned96D encoders remain fixed.',
        primary=dict(precision='Each of five int8-minusFP32 endpoints must retain B15 and B250 within.005 and save at least20% code bytes. Ten tests use99.5% family intervals. Original screen gates unchanged.',alpha=.05/10,allowance=-.005,minimum_byte_saving=.2),
        secondary='Nested minus independent96D at full reference scale: paired99% intervals on six budgets, descriptive relative to original sharing screen. PCA width, learned-versus-PCA and native2 are descriptive95%; no retrospective selection.',
        profile='Six actual budgets, full truth/map ties, coverage, zero and inverse tails, source excess, source-density cohorts, radius agreement and collisions, quantization displacement and top15 turnover. Reference/model/decoder/scales/IDs/index bytes separate. No index is built.',
        numerical='Qualified exhaustive orderedFP64 code ranker with6 complete-reference scalar witnesses per score. Native2 uses same backend. Reuse verified source truth and retain inherited backend/witness receipt. Query/reference physical ordering follows manifest exactly.',
        stopping='One fixed roster, no fit, no calibration or precision sweeps. Resume only verified completed projection/score jobs. A failed allowance does not reject compression or lower widths. Resource-limited results remain unresolved.',
        forecast=dict(synthetic_scoring_safety2_wall_seconds=forecast,pca_projection_cpu_hard_seconds=600,learned_projection_gpu_hard_seconds=600,
            score_cpu_hard_seconds_each=600,score_threads=2,projection_threads=4,report_cpu_hard_seconds=300,
            max_gpu_stage_hours=600/3600,max_cpu_core_hours=(4*1200+2*600*11+2*300)/3600,new_storage_gib=2.2,host_gib_each=8,
            inherited='PCA fits, learned models, native2 map and original source truth are reused without double charging. Their campaign/predecessor receipts remain linked in audit.')))
    sources=[__file__,wide_code_rank.__file__,code_learning_models.__file__,code_learning_screen.__file__,scale_models.__file__,code_precision.__file__,metrics.__file__,truth.__file__,density_curve_score_v4.__file__,public_source.__file__,recall_budget_core.__file__,Path(__file__).with_name('common.py')]
    common=dict(card='P5',experiment='BDS-P5-reference-scale-v1',registration=REG,sources=sources,category='followup')
    for mode,gpu,disk in [('pca',False,.8),('learned',True,1.1)]:
        job=spec('code-reference-project-'+mode+'-v1',MODULE+'.code_reference_scale',['project',mode],threads=4,memory=8,seconds=600,gpu=gpu,disk=disk,
            outputs=[FOLDER/(mode+'.json')],**common)
        if gpu:job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
        enqueue(job)
    for key in KEYS:
        mode='pca' if key.startswith(('pca','native')) else 'learned'
        enqueue(spec('code-reference-score-'+key+'-v1',MODULE+'.code_reference_scale',['score',key],threads=2,memory=8,seconds=600,disk=.025,
            outputs=[ROOT/'scores/code-reference-scale-v1'/key/'summary.json'],**common),dependencies=[dict(path=str(FOLDER/(mode+'.json')),status='complete')])
    enqueue(spec('code-reference-report-v1',MODULE+'.code_reference_scale',['report'],threads=2,memory=6,seconds=300,disk=.02,outputs=[OUT],**common),
        dependencies=[dict(path=str(ROOT/'scores/code-reference-scale-v1'/k/'summary.json'),status='complete') for k in KEYS])


def project(mode):
    from experiments.openalex_scale48_20261024.public_source import Source
    from .code_precision import norm
    from threadpoolctl import threadpool_limits
    started=time.monotonic();r=read(REG);checked(r['source']);a=read(checked(r['audit']));source=Source('monet-dino-full')
    FOLDER.mkdir(parents=True,exist_ok=True);endpoints=ENDPOINTS[:3] if mode=='pca' else ENDPOINTS[3:];models={};scales={};metadata={}
    if mode=='pca':
        p=np.load(checked(a['pca_models']['96']));mean,basis=p['mean'],p['basis']
        for e in endpoints:scales[e]=np.load(checked(a['pca_models'][e[3:]]))['int8_scales']
    else:
        from . import code_learning_models,code_learning_screen,scale_models
        scale_models.setup()
        for e,arm in [('independent96','independent96'),('nested96','nested')]:
            f=read(checked(a['learned_fits'][arm]));m=code_learning_models.CodeModel(arm).cuda();o=code_learning_models.optimizer(m)
            assert scale_models.restore(checked(f['checkpoints']['16384']['model']),m,o)==16384;m.eval();models[e]=m
            p=np.load(checked(f['checkpoints']['16384']['projections']));scales[e]=p['scale96']
            metadata[e]=dict(model=a['learned_fits'][arm],whole_model_parameter_bytes=f['parameters']*4,encoder_parameter_bytes=sum(v.numel()*v.element_size() for v in m.encoder.parameters()),
                decoder_parameter_bytes=sum(v.numel()*v.element_size() for v in m.decoders['96'].parameters()))
    artifacts={e:{} for e in endpoints};clipped={e:0 for e in endpoints};timings={};comparisons={}
    with threadpool_limits(limits=4):
        for role,tag,n in [('dev_queries','query',4096),('ref_heldout','reference',1000000)]:
            maps={}
            for e in endpoints:
                width=int(e[3:]) if e.startswith('pca') else 96
                maps[e]=np.lib.format.open_memmap(FOLDER/(e+'-'+tag+'.npy'),mode='w+',dtype=np.float32,shape=(n,width))
                if tag=='reference':maps[e+'-int8']=np.lib.format.open_memmap(FOLDER/(e+'-int8.npy'),mode='w+',dtype=np.int8,shape=(n,width))
            gather=compute=0.
            for begin in range(0,n,8192):
                tick=time.monotonic();x=source.vectors(role,slice(begin,min(begin+8192,n)),normalize=True);gather+=time.monotonic()-tick;tick=time.monotonic()
                if mode=='pca':raw=(x-mean)@basis;codes={e:norm(raw[:,:int(e[3:])]) for e in endpoints}
                else:codes={e:code_learning_screen.project(m,x)[96] for e,m in models.items()}
                for e,z in codes.items():
                    maps[e][begin:begin+len(z)]=z
                    if tag=='reference':
                        scaled=z/scales[e];clipped[e]+=int(np.count_nonzero(np.abs(scaled)>127));maps[e+'-int8'][begin:begin+len(z)]=np.clip(np.rint(scaled),-127,127).astype(np.int8)
                compute+=time.monotonic()-tick
            for e in endpoints:
                maps[e].flush();artifacts[e][tag]=bind(FOLDER/(e+'-'+tag+'.npy'))
                if tag=='reference':maps[e+'-int8'].flush();artifacts[e]['int8']=bind(FOLDER/(e+'-int8.npy'))
            del maps;timings[tag]=dict(source_gather_seconds=gather,projection_and_codec_seconds=compute)
        oldroles=np.load(ROOT/'targets/code-prefix-precision-v1/roles.npz')
        for e in endpoints:
            p=FOLDER/(e+'-scale.npy');np.save(p,scales[e]);artifacts[e]['scale']=bind(p)
            width=int(e[3:]) if e.startswith('pca') else 96
            if mode=='pca':
                prev=np.load(ROOT/'targets/code-prefix-precision-v1'/(e+'-fp32.npy'));cur=np.load(artifacts[e]['reference']['path'],mmap_mode='r')[oldroles['reference_positions']]
                delta=float(np.max(np.abs(cur-prev)));assert delta<2e-6
                metadata[e]=dict(model=a['pca_models'][str(width)],mean_basis_parameter_bytes=int(mean.nbytes+basis[:,:width].nbytes),decoder_status='No display decoder evaluated')
            else:
                arm='nested' if e=='nested96' else e;f=read(checked(a['learned_fits'][arm]));prev=np.load(checked(f['checkpoints']['16384']['projections']))
                cur=np.load(artifacts[e]['query']['path'])[oldroles['query_positions']];delta=float(np.max(np.abs(cur-prev['code96-query'])));assert delta==0
            comparisons[e]=dict(reused_projection_max_abs_error=delta,reference_clipping_fraction=clipped[e]/(1000000*width))
    source.close();immutable(FOLDER/(mode+'.json'),dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),artifacts=artifacts,
        metadata=metadata,timings=timings,qualification=comparisons,elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def score(key):
    from scipy.stats import spearmanr
    from experiments.openalex_scale48_20261024.public_source import Source
    from experiments.openalex_scale48_20261024 import recall_budget_core
    from experiments.benchmark_20261019 import metrics
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from .wide_code_rank import exact
    from .code_learning_screen import interval
    started=time.monotonic();r=read(REG);checked(r['source']);a=read(checked(r['audit']));roles=np.load(checked(a['roles']))
    qi,ri,groups=[roles[k] for k in ['query_ids','reference_ids','query_components']];meta,arrays=_load_truth_panel(checked(a['truth']).parent);truth={**meta,**arrays}
    if key=='native2':qm=np.load(checked(a['native_coordinates']['dev_queries']));rm=np.load(checked(a['native_coordinates']['ref_heldout']));metadata=dict(code_bytes_per_row=8,reference_payload_bytes=int(rm.nbytes),shared_ids_bytes=int(ri.nbytes),index_bytes=0);motion=None
    else:
        endpoint,precision=key.rsplit('-',1);p=read(FOLDER/('pca.json' if endpoint.startswith('pca') else 'learned.json'));entry=p['artifacts'][endpoint]
        qm=np.load(checked(entry['query']));base=np.load(checked(entry['reference']),mmap_mode='r');encoded=np.load(checked(entry['int8'] if precision=='int8' else entry['reference']),mmap_mode='r')
        scale=np.load(checked(entry['scale']));rm=np.asarray(encoded,np.float32)*(scale if precision=='int8' else 1)
        motion=np.quantile(np.linalg.norm(rm-base,axis=1),[.5,.95,.99,1]).tolist()
        metadata=dict(code_bytes_per_row=int(encoded.dtype.itemsize*rm.shape[1]),reference_payload_bytes=int(encoded.nbytes),scales_bytes=int(scale.nbytes) if precision=='int8' else 0,
            shared_ids_bytes=int(ri.nbytes),index_bytes=0,index_status='No index built; exhaustive evaluation',model=p['metadata'][endpoint])
    ranks=exact(qm,rm,qi,ri,truth);result=metrics.score_exact(qm,rm,qi,ri,truth,rank_result=ranks,scaled_fractions=metrics.SCALED_FRACTIONS)
    order=np.argsort(ri);tp=order[np.searchsorted(ri[order],truth['ids'])];witnesses=np.linspace(0,len(qi)-1,6,dtype=int)
    for row in witnesses:
        d=metrics._map_distance(qm[row],rm);d[ri==qi[row]]=np.inf;lo,hi=truth['offsets'][row:row+2]
        for j,pos in enumerate(tp[lo:hi]):
            assert np.count_nonzero(d<d[pos])==result['rank_strictly_closer'][lo+j] and np.count_nonzero(d==d[pos])==result['rank_tie_count'][lo+j]
        cutoff=np.partition(d,14)[14];keep=np.flatnonzero(d<=cutoff);top=keep[np.lexsort((ri[keep],d[keep]))[:15]];np.testing.assert_array_equal(top,result['map_top15_reference_positions'][row])
    source=Source('monet-dino-full');qraw=source.vectors('dev_queries',normalize=False)
    excess,receipt=metrics._top15_source_excess(source.store,source.arrays('ref_heldout')[0],qraw,result,truth['cutoff'],'cosine');source.close();result['top15_source_distance_excess']=excess
    inv=recall_budget_core.inverse(result);folder=ROOT/'scores/code-reference-scale-v1'/key;folder.mkdir(parents=True,exist_ok=False);path=folder/'arrays.npz'
    np.savez(path,**{k:v for k,v in result.items() if isinstance(v,np.ndarray)},**{'inverse-'+k:v for k,v in inv.items() if isinstance(v,np.ndarray)})
    cohort=np.digitize(truth['cutoff'],np.quantile(truth['cutoff'],[.25,.75]));radii=np.sqrt(result['map_top15_distance_squared'][:,-1]);rho=float(spearmanr(truth['cutoff'],radii).statistic)
    immutable(folder/'summary.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),key=key,arrays=bind(path),means=result['recall'].mean(0).tolist(),
        intervals=interval(result['recall'],groups),zero_fraction=(result['recall']==0).mean(0).tolist(),zero_intervals=interval((result['recall']==0).astype(float),groups),
        inverse=recall_budget_core.describe(inv),coverage_mean=float(result['coverage'].mean()),source_excess=metrics._distance_excess_summary(excess),source_excess_receipt=receipt,
        source_density_cohorts={str(c):interval(result['recall'][cohort==c],groups[cohort==c]) for c in [0,1,2]},
        density=dict(radius_spearman=rho if np.isfinite(rho) else None,radius_quantiles=np.quantile(radii,[0,.1,.5,.9,1]).tolist(),exact_reference_coordinate_collisions=len(rm)-len(np.unique(rm,axis=0))),
        quantization_code_displacement_quantiles=motion,bytes=metadata,scalar_witnesses=witnesses.tolist(),ranking_seconds=ranks['execution_seconds'],
        elapsed_seconds=time.monotonic()-started,completed_utc=now()));print(key,result['recall'].mean(0).tolist(),flush=True)


def report():
    from .code_learning_screen import interval
    r=read(REG);a=read(checked(r['audit']));roles=np.load(checked(a['roles']));groups=roles['query_components'];summaries={k:read(ROOT/'scores/code-reference-scale-v1'/k/'summary.json') for k in KEYS}
    data={k:np.load(checked(v['arrays'])) for k,v in summaries.items()};contrasts={};decisions={};turnover={}
    for e in ENDPOINTS:
        v=interval(data[e+'-int8']['recall']-data[e+'-fp32']['recall'],groups,alpha=r['primary']['alpha']);contrasts[e]=v
        lower=np.asarray(v['adjusted_ci'])[0,:2];upper=np.asarray(v['adjusted_ci'])[1,:2]
        decisions[e]='precision_allowance_passed' if np.all(lower>r['primary']['allowance']) else 'precision_allowance_excluded' if np.any(upper<r['primary']['allowance']) else 'unresolved'
        one=data[e+'-fp32']['map_top15_reference_ids'];two=data[e+'-int8']['map_top15_reference_ids'];turnover[e]=interval(1-np.mean(np.any(one[:,:,None]==two[:,None,:],axis=2),axis=1),groups)
    sharing=interval(data['nested96-fp32']['recall']-data['independent96-fp32']['recall'],groups,alpha=.01)
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),reports={k:bind(ROOT/'scores/code-reference-scale-v1'/k/'summary.json') for k in KEYS},
        primary_precision=contrasts,precision_top15_turnover=turnover,secondary_sharing=sharing,
        decisions=dict(validity='Frozen source/role/model/calibration identities; qualified ranks and full-reference witnesses; complete eligibility.',mechanism='Reference population and reference precision changed separately; unchanged encoders.',utility=decisions,promotion='not_assessed'),
        limitations=['Existing exposed4096 queries and one model seed; no independent confirmation.','Exhaustive evaluation cost is not ANN or serving latency.','Retrieval codes are not display coordinates.'],completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
