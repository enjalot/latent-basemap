"""Public-role audit and small shared source cache; no quality-based selection."""
from .common import *
from .jobs import spec,enqueue
import sys,time
import numpy as np
DATASETS=['openalex-denseon','jina-fineweb-en','monet-dino-full']
REG=ROOT/'registrations/shared-substrate-v1.json'

def register():
    from experiments.openalex_scale48_20261024 import public_source
    matrix=read(SCALE48/'reports/benchmark-matrix-initial-v1.json')['conditions'];contracts={}
    for ds in DATASETS:
        v=next(v for v in matrix if v['dataset']==ds);p=Path(v['baseline2m_spec']['path'])
        if ds=='openalex-denseon':p=RANK/'specs/oa-2000000-N2-common-v3.json'
        s=read(p);f=Path(s['output_dir'])/'fit_receipt.json'
        contracts[ds]=dict(spec=bind(p),fit=bind(f),manifest=bind(s['role_manifest_path']))
    immutable(REG,dict(status='registered',experiment_id='BDS-R2-shared-substrate-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),reader=bind(public_source.__file__),datasets=contracts,
        roles='Fixed seed2026102791.65536 training rows from existing2M support;1024 unique dev identity components;65536 references sampled without replacement from1M heldout. Native parent uses full2M. Training and dev/ref are inherited identity-closed roles; verify selected key disjointness. Shared cache retains exact originalFP16 entries, decoded and normalizedFP32 at use. No validation selected from training and no confirmation.',
        outcomes='Source cache, identities and inherited native projection only. This registers no fitted numerical hypothesis; teacher/propagation/growth/serving each require separate contracts before their outcomes.',
        forecast=dict(cpu_wall_each=1200,cpu_threads=4,projection_gpu_wall_each=300,host_gib=18,total_gpu_h=.25,total_cpu_h=5,new_disk_gib=1.6),
        stopping='Identity, cache parity or native reload/inference discrepancy stops dependent experiments; never silently substitute a model or role. Full source stores and protected outcomes are not copied.'))
    sources=[__file__,public_source.__file__,Path(__file__).with_name('common.py')]
    for ds in DATASETS:
        out=ROOT/'data'/ds/'audit.json';proj=out.with_name('native.json')
        enqueue(spec('00-audit-'+ds,MODULE+'.substrate',['audit',ds],threads=4,memory=18,seconds=1200,disk=.6,outputs=[out],card='shared',experiment='BDS-R2-shared-substrate-v1',registration=REG,sources=sources))
        job=spec('01-native-'+ds,MODULE+'.substrate',['project',ds],threads=4,memory=12,seconds=300,disk=.01,gpu=True,outputs=[proj],card='shared',experiment='BDS-R2-shared-substrate-v1',registration=REG,sources=sources+[REPO/'basemap/pumap/parametric_umap/core.py',REPO/'basemap/pumap/parametric_umap/models/mlp.py'])
        job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
        enqueue(job,[dict(path=str(out),status='complete')])

def audit(ds):
    from experiments.openalex_scale48_20261024.public_source import Source
    started=time.monotonic();r=read(REG);v=r['datasets'][ds];checked(r['source']);s=Source(ds)
    spec0=read(checked(v['spec']));fit=read(checked(v['fit']));assert fit['status']=='complete'
    folder=ROOT/'data'/ds;folder.mkdir(exist_ok=True)
    model=dict(path=fit['model_path'],sha256=fit['model_sha256']);checked(model)
    m=s.manifest;cp=Path(s.path).parent/m['role_identity_component_arrays']['dev_queries'];assert sha(cp)==m['role_identity_component_sha256']['dev_queries']
    qgroups=np.load(cp);rng=np.random.default_rng(2026102791)
    _,qrep=np.unique(qgroups,return_index=True);qp=np.sort(rng.choice(qrep,1024,replace=False))
    choices={'train_2m':np.sort(rng.choice(len(s.arrays('train_2m')[0]),65536,replace=False)),
             'dev_queries':qp,'ref_heldout':np.sort(rng.choice(len(s.arrays('ref_heldout')[0]),65536,replace=False))}
    result={};key_checks=[]
    family=m['identity_audit']['family_ids'];family=[family] if isinstance(family,str) else list(family.values())
    keys=family+[m['identity_audit']['exact_vector_digests']]
    for path in keys:
        if isinstance(path,dict):path=path['path']
        k=np.load(path,mmap_mode='r');parts={role:np.asarray(k[s.arrays(role)[0][pos]]) for role,pos in choices.items()}
        for a,b in [('train_2m','dev_queries'),('train_2m','ref_heldout'),('dev_queries','ref_heldout')]:
            common=np.intersect1d(parts[a],parts[b]);zero=np.zeros(1,dtype=k.dtype)[0];nonempty=common[common!=zero]
            assert len(nonempty)==0,(ds,path,a,b,len(nonempty))
        key_checks.append(dict(path=str(path),selected_roles_disjoint=True))
    for role,pos in choices.items():
        rows,ids,rp,ip=s.arrays(role);raw=np.empty((len(pos),s.store.shape[1]),np.float16)
        for begin in range(0,len(pos),8192):
            x=s.vectors(role,pos[begin:begin+8192]);assert np.isfinite(x).all();raw[begin:begin+len(x)]=x
            np.testing.assert_array_equal(raw[begin:begin+len(x)].astype(np.float32),x)
        path=folder/(role+'-raw.npy');np.save(path,raw)
        rp0=folder/(role+'-roles.npz');np.savez(rp0,positions=pos,source_rows=rows[pos],ids=ids[pos],components=qgroups[pos] if role=='dev_queries' else ids[pos])
        result[role]=dict(raw=bind(path),roles=bind(rp0),rows=len(pos),input_dim=raw.shape[1],source_role_rows=bind(rp),source_role_ids=bind(ip))
    native={}
    for role in ['train','dev_queries','ref_heldout']:
        b=fit['inference_roles'][role]['coordinates'];native[role]=dict(path=b['path'],sha256=b['sha256']);checked(native[role])
    g=Path(spec0['edges_receipt_path']);gr=read(g)
    parentgraph=read(spec0.get('gather_receipt_path',spec0.get('upstream_artifacts',{}).get('gather_receipt',{}).get('path',spec0.get('gather_receipt_path','')))) if False else None
    immutable(folder/'audit.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),dataset=ds,artifacts=result,parent_model=model,parent_spec=v['spec'],parent_fit=v['fit'],native_coordinates=native,manifest=v['manifest'],source_fingerprint=s.binding,identity_checks=key_checks,query_components=bind(cp),full_edges_receipt=bind(g),full_edges={k:gr['edges'][k] for k in ['path','sha256']},outcome_access='No quality outcomes; exposed dev vectors/identities only. No fresh/test/sealed reserve.',elapsed_seconds=time.monotonic()-started,completed_utc=now()))
    s.close()

def setup():
    import torch
    from basemap.run_controller import require_active_lease
    require_active_lease();torch.set_num_threads(4);torch.manual_seed(2026102792)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.85)

def normalized(raw):
    x=np.asarray(raw,np.float32);return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-20)

def parent_model(a):
    import torch
    s=read(checked(a['parent_spec']));sys.path.insert(0,s['umap_vendor_site'])
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    p=ParametricUMAP.load(checked(a['parent_model']),device='cuda');p.model.eval().requires_grad_(False)
    return p

def project(ds):
    import torch
    from experiments.basemap_design_space_20261027.native_detail import fixed_forward
    started=time.monotonic();setup();folder=ROOT/'data'/ds;a=read(folder/'audit.json');p=parent_model(a);maps={};parity={}
    for role,entry in a['artifacts'].items():
        x=normalized(np.load(checked(entry['raw'])));z=fixed_forward(p.model,x);path=folder/(role+'-native.npy');np.save(path,z);maps[role]=bind(path)
        pos=np.load(checked(entry['roles']))['positions'];old=np.load(checked(a['native_coordinates']['train' if role=='train_2m' else role]),mmap_mode='r')[pos]
        error=float(np.max(np.abs(z-old)));assert error<2e-4,(ds,role,error);parity[role]=error
    immutable(folder/'native.json',dict(status='complete',experiment_id='BDS-R2-shared-substrate-v1',registration=bind(REG),audit=bind(folder/'audit.json'),maps=maps,inference_max_abs_error_to_inherited=parity,a=float(p.a),b=float(p.b),elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
