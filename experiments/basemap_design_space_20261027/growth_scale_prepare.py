"""Qualify family-separated large-support growth before admitting its fits."""
from .common import *
from .jobs import enqueue,spec
import numpy as np
import sys
import time

REG=ROOT/'registrations/growth-scale-preparation-v1.json'
PREP=ROOT/'reports/growth-scale-preparation-v1.json'
PROJECT=ROOT/'reports/growth-scale-parent-projection-v1.json'
TRUTH=ROOT/'reports/growth-scale-truth-v1.json'
QUAL=ROOT/'reports/growth-scale-qualification-v1.json'
FOLDER=ROOT/'data/growth-scale-v1'
HORIZON=262144


def register():
    from . import native_detail,growth_scale_model,scale_models
    from experiments.openalex_scale48_20261024 import public_source
    from experiments.benchmark_20261019 import truth,truth_gpu
    audit=ROOT/'reports/followup-audit-growth-v2.json';a=read(audit);assert a['status']=='complete'
    ir=read(checked(a['registration']));b=read(checked(ir['new_spec']));graph=Path(b['graph']['directory'])/'graph_receipt.json';g=read(graph)
    immutable(REG,dict(status='registered',experiment_id='BDS-P6-scale-preparation-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),
        source=bind(__file__),audit=bind(audit),native=bind(native_detail.__file__),optimizer=bind(growth_scale_model.__file__),setup=bind(scale_models.__file__),
        reader=bind(public_source.__file__),truth_source=bind(truth.__file__),gpu_truth=bind(truth_gpu.__file__),parent_recipe=bind(ROOT/'registrations/p1-useful-detail-full-support-v1.json'),
        graph_receipt=bind(graph),fuzzy_binding=bind(Path(b['edges_receipt_path']).with_name('fuzzy_binding.json')),
        hypothesis='The hard-anchor movement/fidelity frontier may survive an inherited trained2M map and almost2M genuinely new-family arrivals; neural frozen insertion tests whether the small-study gain depended on weak IDW insertion.',
        family_policy='Keep all old2M rows. Exclude exactly58 newly listed members of old identity families from this simulated new-family experiment, before values/outcomes. Eligible full support3999942, new1999942. No excluded row is a query, reference, negative or positive endpoint. Existing graph is induced on eligible rows; no new relationships. Do not call this exactly4M or cut families to hit a target count.',
        old_baseline='Original frozen2M neural model and exact saved old coordinates. Project arrivals with the same fixed8192 paddedFP32 unit-source path. Force old coordinates to inherited saved bytes. Verify projected old controls and retain any harmless batch-rounding difference. No new fitting for frozen baseline.',
        auxiliary_insertion='One static source-IDW old-neighbor weighted coordinate control, using original4M fuzzy edges after exclusions; no-old-neighbor fallback is frozen neural insertion. Main fits all start from neural insertion, not IDW.',
        roles='512 old and512 new training-only query identities frozen in the audit, excluding split families. All3999942 rows are fitted references, with self excluded. Query-family uncertainty; original source truth. This coordinate-only mechanism comparison supplies no unseen projector or full4096-development claim. Development/heldout roles remain excluded from updates. No confirmation.',
        targets='Original source graph weights define positive pair sampling.512 weighted edges plus512 uniform nonself negatives per update, seed2026102794. Full graph events with cross-boundary edges retained in all arms. Two-hop affected mask and fixed4096 evenly spaced old anchors;128 draws per update seed2026102795.',
        proposed_fit='Global, hard-old and soft-affected coordinate updates, Adam lr.02,no weight decay,cosine262144 horizon; checkpoints65536,131072,262144. Roughly67 pair events per reference, matching the small study density rather than its raw update count. Soft anchorMSE/nativeR95² coefficient1; hard exactoldimmobility. No sparse work-saving claim.',
        qualification='256 synthetic-draw updates at full coordinate cardinality per arm; exact16 versus8+numeric checkpoint+8 restart; hard/soft fixed-coordinate checks. Runtime extrapolated to262144 with2× headroom before final fit admission. No quality gate before final registration.',
        truth='Existing benchmark CUDAFP32 GEMM, TF32 disabled, query_batch32/reference_chunk262144, streaming originalFP16 rows decodedFP32; full cutoff ties,4 full-reference independent CUDA scalar witnesses and CPU64 diagnostics. No retained gather reconstruction.',
        forecast=dict(prep_cpu_wall_seconds=1200,prep_threads=4,projection_gpu_hard_seconds=600,truth_gpu_hard_seconds=1200,qualification_gpu_hard_seconds=300,
            gpu_threads=4,host_gib=12,new_storage_gib=1.4,max_gpu_stage_hours=2100/3600,max_cpu_core_hours=4*3300/3600),
        stopping='Preparation and qualification only. No larger fit before a separate registration with measured forecast and fixed gates. No family-transfer/promotion claim from training-coordinate outcomes.'))
    sources=[__file__,native_detail.__file__,growth_scale_model.__file__,scale_models.__file__,public_source.__file__,truth.__file__,truth_gpu.__file__,Path(__file__).with_name('common.py')]
    common=dict(card='P6',experiment='BDS-P6-scale-preparation-v1',registration=REG,sources=sources,category='followup')
    enqueue(spec('growth-scale-prepare-v1',MODULE+'.growth_scale_prepare',['prepare'],threads=4,memory=12,seconds=1200,disk=1.0,outputs=[PREP],**common))
    for mode,seconds,memory,output,disk in [('project',600,10,PROJECT,.08),('truth',1200,12,TRUTH,.02),('qualify',300,10,QUAL,.3)]:
        dep=PROJECT if mode=='qualify' else PREP
        job=spec('growth-scale-'+mode+'-v1',MODULE+'.growth_scale_prepare',[mode],threads=4,memory=memory,seconds=seconds,gpu=True,disk=disk,outputs=[output],**common)
        job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'};enqueue(job,dependencies=[dict(path=str(dep),status='complete')])


def prepare():
    started=time.monotonic();r=read(REG);checked(r['source']);a=read(checked(r['audit']));auditreg=read(checked(a['registration']));b=read(checked(auditreg['new_spec']))
    from experiments.openalex_scale48_20261024.public_source import Source
    source=Source('openalex-denseon');rows,ids=source.arrays('train_4m')[:2];g=read(checked(r['graph_receipt']));fuzzy=read(checked(r['fuzzy_binding']))
    for identity in [g['role_identity'],fuzzy['role_identity']]:
        assert sha(identity['ordered_ids_path'])==identity['ordered_ids_sha256'] and sha(identity['store_rows_path'])==identity['store_rows_sha256']
        np.testing.assert_array_equal(ids,np.load(identity['ordered_ids_path']));np.testing.assert_array_equal(rows,np.load(identity['store_rows_path']))
    removed=np.load(checked(a['arrays']['split_new_positions']));keep=np.ones(len(ids),bool);keep[removed]=False;positions=np.flatnonzero(keep);inverse=np.full(len(ids),-1,np.int32);inverse[positions]=np.arange(len(positions),dtype=np.int32)
    old=inverse[np.load(checked(a['arrays']['old_positions']))];assert (old>=0).all();oldmask=np.zeros(len(positions),bool);oldmask[old]=True
    labels=np.load(checked(a['arrays']['components']))[positions];assert not np.intersect1d(labels[oldmask],labels[~oldmask]).size
    qp=inverse[np.r_[np.load(checked(a['arrays']['audit_old'])),np.load(checked(a['arrays']['audit_new']))]];assert (qp>=0).all()
    initial=np.empty((len(positions),2),np.float32);initial[:]=np.nan;oldcoords=np.load(checked(a['old_parent_coordinates']));initial[old]=oldcoords
    center=np.median(oldcoords,axis=0);radius=float(np.quantile(np.linalg.norm(oldcoords-center,axis=1),.95));anchors=old[np.linspace(0,len(old)-1,4096,dtype=np.int64)]
    with np.load(checked(a['full_edges'])) as e:s=e['sources'];t=e['targets'];w=e['weights']
    valid=keep[s]&keep[t];weights=w.astype(np.float64);weights[~valid]=0;cdf=np.cumsum(weights);cdf/=cdf[-1]
    oldfull=np.zeros(len(ids),bool);oldfull[np.load(checked(a['arrays']['old_positions']))]=True
    cross=valid&(~oldfull[s])&oldfull[t];mass=np.bincount(inverse[s[cross]],weights=w[cross],minlength=len(positions))
    interpolation=np.zeros_like(initial,dtype=np.float64)
    for axis in range(2):interpolation[:,axis]=np.bincount(inverse[s[cross]],weights=w[cross]*initial[inverse[t[cross]],axis],minlength=len(positions))
    has=mass>0;interpolation[has]/=mass[has,None];interpolation[old]=oldcoords
    affected=np.zeros(len(ids),bool);affected[positions[~oldmask]]=True
    for _ in range(2):affected[t[valid&affected[s]]]=True
    degree=np.bincount(inverse[s[valid]],minlength=len(positions));olddegree=np.bincount(inverse[s[valid&oldfull[s]&oldfull[t]]],minlength=len(positions))
    FOLDER.mkdir(parents=True,exist_ok=False);artifacts={}
    values=dict(positions=positions,source_rows=rows[positions],ids=ids[positions].astype(np.int64),components=labels,old=old,oldmask=oldmask,query_positions=qp,
        anchors=anchors,affected=affected[positions],inverse_full=inverse,edge_cdf=cdf,insertion_mass=mass,idw_partial=interpolation.astype(np.float32),degree=degree,old_induced_degree=olddegree)
    for name,value in values.items():p=FOLDER/(name+'.npy');np.save(p,value);artifacts[name]=bind(p)
    qraw=source.vectors('train_4m',positions[qp],normalize=False);source.close();p=FOLDER/'query_raw.npy';np.save(p,qraw);artifacts['query_raw']=bind(p)
    immutable(PREP,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),artifacts=artifacts,rows=len(positions),old_rows=len(old),new_rows=int((~oldmask).sum()),
        excluded_split_family_arrivals=removed.tolist(),retained_edge_count=int(valid.sum()),removed_edge_count=int((~valid).sum()),new_fallback_rows=int(np.sum((~oldmask)&(~has))),
        affected_old_rows=int(np.sum(affected[positions]&oldmask)),old_map_center=center.tolist(),old_map_p95_radius=radius,all_external_roles_excluded=True,
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def project():
    import torch
    from . import native_detail as nd
    from experiments.openalex_scale48_20261024.public_source import Source
    started=time.monotonic();r=read(REG);checked(r['source']);a=read(checked(r['audit']));v=read(checked(r['parent_recipe']));base=read(checked(v['base']))
    nd.setup(base['umap_vendor_site']);state=torch.load(checked(a['old_parent_model']),map_location='cpu',weights_only=False)['model_state_dict']
    model=nd.model_factory('flat',state,1.)(**v['training']);model._init_model(768)
    p=read(PREP);old=np.load(checked(p['artifacts']['old']));positions=np.load(checked(p['artifacts']['positions']));source=Source('openalex-denseon')
    path=FOLDER/'frozen-neural.npy';coords=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(positions),2))
    for begin in range(0,len(coords),8192):coords[begin:begin+8192]=nd.fixed_forward(model.model,source.vectors('train_4m',positions[begin:begin+8192],normalize=True))
    inherited=np.load(checked(a['old_parent_coordinates']));delta=np.abs(coords[old]-inherited);error=float(delta.max());assert error<1e-4
    coords[old]=inherited;coords.flush();np.testing.assert_array_equal(coords[old],inherited)
    idw=np.load(checked(p['artifacts']['idw_partial']));mass=np.load(checked(p['artifacts']['insertion_mass']));oldmask=np.load(checked(p['artifacts']['oldmask']));fallback=(~oldmask)&(mass==0);idw[fallback]=coords[fallback]
    ip=FOLDER/'frozen-idw.npy';np.save(ip,idw);source.close()
    immutable(PROJECT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),preparation=bind(PREP),neural=bind(path),idw=bind(ip),old_parent_projection_max_abs_error=error,
        inherited_old_bytes_preserved_exactly=True,elapsed_seconds=time.monotonic()-started,completed_utc=now()))


class RawView:
    def __init__(self,source,positions):self.source=source;self.positions=positions;self.shape=(len(positions),768);self.ndim=2;self.dtype=np.dtype('float32')
    def __len__(self):return len(self.positions)
    def __getitem__(self,key):return self.source.vectors('train_4m',self.positions[key],normalize=False)


def truth():
    from .scale_models import setup
    from experiments.openalex_scale48_20261024.public_source import Source
    from experiments.benchmark_20261019.truth_gpu import build_truth_gpu
    from experiments.benchmark_20261019.truth import save_truth
    started=time.monotonic();r=read(REG);checked(r['source']);setup();p=read(PREP);source=Source('openalex-denseon')
    positions=np.load(checked(p['artifacts']['positions']));ids=np.load(checked(p['artifacts']['ids']));qp=np.load(checked(p['artifacts']['query_positions']));q=np.load(checked(p['artifacts']['query_raw']))
    value=build_truth_gpu(q,RawView(source,positions),ids[qp],ids,'cosine',query_batch=32,reference_chunk_rows=262144,max_resident_reference_bytes=0,global_audit_query_count=4)
    source.close();save_truth(value,FOLDER/'truth');immutable(TRUTH,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),preparation=bind(PREP),truth=bind(FOLDER/'truth/truth.json'),
        cuda_receipt=value['cuda_receipt'],elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def qualify():
    import torch
    from .scale_models import setup
    from .growth_scale_model import step
    started=time.monotonic();r=read(REG);checked(r['source']);setup();p=read(PREP);projection=read(PROJECT);origin=torch.from_numpy(np.load(checked(projection['neural']))).cuda()
    rng=np.random.default_rng(2026102793);pairs=rng.integers(len(origin),size=(256,1024,2),dtype=np.int32);same=pairs[:,:,0]==pairs[:,:,1];pairs[:,:,1][same]=(pairs[:,:,1][same]+1)%len(origin)
    anchors=np.load(checked(p['artifacts']['anchors']));data=dict(pairs=torch.from_numpy(pairs).cuda(),anchor_draws=torch.from_numpy(anchors[rng.integers(len(anchors),size=(256,128))].astype(np.int32)).cuda(),
        oldmask=torch.from_numpy(np.load(checked(p['artifacts']['oldmask']))).cuda(),affected=torch.from_numpy(np.load(checked(p['artifacts']['affected']))).cuda())
    radius=p['old_map_p95_radius'];results={}
    for arm in ['global','hard','soft']:
        coords=torch.nn.Parameter(origin.clone());opt=torch.optim.Adam([coords],lr=.02,foreach=False);checkpoint=FOLDER/(arm+'-restart.pt')
        for i in range(16):
            step(coords,opt,data,i,arm,origin,radius,HORIZON)
            if i==7:torch.save(dict(coordinates=coords.detach(),optimizer=opt.state_dict(),next_step=8),checkpoint)
        other=torch.nn.Parameter(origin.clone());otheropt=torch.optim.Adam([other],lr=.02,foreach=False);state=torch.load(checkpoint,map_location='cuda',weights_only=False)
        other.data.copy_(state['coordinates']);otheropt.load_state_dict(state['optimizer'])
        for i in range(8,16):step(other,otheropt,data,i,arm,origin,radius,HORIZON)
        assert torch.equal(coords,other)
        for key,value in opt.state[coords].items():
            if torch.is_tensor(value):assert torch.equal(value,otheropt.state[other][key])
        del other,otheropt,state;torch.cuda.synchronize();tick=time.monotonic()
        for i in range(16,256):step(coords,opt,data,i,arm,origin,radius,HORIZON)
        torch.cuda.synchronize();elapsed=time.monotonic()-tick
        fixed=data['oldmask'] if arm=='hard' else ~data['affected'] if arm=='soft' else None
        if fixed is not None:assert torch.equal(coords[fixed],origin[fixed])
        results[arm]=dict(exact_numeric_restart=True,measured_updates=240,wall_seconds=elapsed,forecast262144_seconds=elapsed/240*HORIZON,safety2_forecast_seconds=elapsed/240*HORIZON*2)
        print(arm,results[arm],flush=True);del coords,opt
    immutable(QUAL,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),preparation=bind(PREP),qualification_passed=True,arms=results,
        quality_outcomes_obtained=False,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]]()
