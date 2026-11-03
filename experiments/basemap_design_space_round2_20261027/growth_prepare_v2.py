"""True old-only parent and family-closed new arrivals from existing4M graphs."""
from .common import *
from .jobs import spec,enqueue
from .substrate import DATASETS,setup,parent_model
import numpy as np
import sys,time
REG=ROOT/'registrations/growth-preparation-v2.json'

def register():
    from experiments.benchmark_20261019 import audit_roles,truth_gpu
    graphs={}
    for ds in DATASETS:
        p=RANK/'correction/oa-4000000-fuzzy-v1/fuzzy_receipt.json' if ds=='openalex-denseon' else SCALE48/'benchmarks'/ds/'4m/fuzzy/fuzzy_receipt.json'
        graphs[ds]=bind(p)
    immutable(REG,dict(status='registered',experiment_id='BDS-R2-growth-preparation-v2',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),identity=bind(audit_roles.__file__),truth=bind(truth_gpu.__file__),graphs=graphs,
      hypothesis='Hard anchoring with small family-closed arrivals may preserve old coordinates and reduce actual optimizer work; random versus coherent arrival batches expose age/structure effects and broad-tail tradeoffs.',
      data='Retain all2M old training rows and their exact historical native2 coordinates. Choose65,536 new identity components from existing4M-minus2M, removing complete old-family overlap using full-source family/exact-vector closure. One representative per arriving family, fixed RNG2026102797. No old-only claim for a model trained on new rows. Parent is exactly the old2M model.',
      reuse='OpenAlex full-source closure reused from phase1 audited4M labels. FineWeb/MONET closure computed over complete existing source key universe; no embeddings/new data collection. Existing4M weighted fuzzy graph induced onto old2M plus selected arrivals; keep only incident-to-new edges, as old-old terms have zero gradient under hard anchoring. Report isolates and omitted old-old constants.',
      arrival_rule='Register before outcomes: simultaneous all65,536 arrivals; four random family batches; four coherent batches sorted by frozen old-parent x-coordinate of arrival. Same total81,920 updates: four16,384 blocks plus common16,384 final all-arrival block. Older arriving rows remain trainable; original2M always fixed. Arrival batch/order and age profiles are descriptive mechanisms, not seed replication.',
      evaluation='Freeze512 unique old-family representatives and1024 new-family representatives before update outcomes. Complete2,065,536-reference source truth, self exclusion, all original source cutoff ties; original dev/heldout roles excluded from fitting. These are fitted-map quality panels, not heldout pointwise generalization. Report old/new separately and by arrival batch, density, degree/isolation, all six budgets/zero tails/movement/cost.',
      forecast=dict(cpu_wall_each=3600,threads=4,host_gib=28,gpu_projection_truth_seconds_each=1200,gpu_host_gib=28,new_disk_gib=1.2),stopping='Identity/order mismatch stops dependent growth work. No retired full gather restoration. Qualification and actual active-versus-dense optimizer parity required before fits.'))
    for ds in DATASETS:
        out=ROOT/'data'/ds/'growth-audit.json';common=dict(card='P6',experiment='BDS-R2-growth-preparation-v2',registration=REG,sources=[__file__,audit_roles.__file__,truth_gpu.__file__,Path(__file__).with_name('common.py'),Path(__file__).with_name('substrate.py')])
        enqueue(spec('11-growth-audit-'+ds,MODULE+'.growth_prepare',['audit',ds],threads=4,memory=28,seconds=3600,disk=.35,outputs=[out],**common),[dict(path=str(ROOT/'data'/ds/'audit.json'),status='complete')])
        job=spec('12-growth-project-'+ds,MODULE+'.growth_prepare',['project',ds],threads=4,memory=28,seconds=1200,disk=.04,gpu=True,outputs=[ROOT/'data'/ds/'growth.json'],**common);job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'};enqueue(job,[dict(path=str(out),status='complete')])

def audit(ds):
    from experiments.openalex_scale48_20261024.public_source import Source
    from experiments.benchmark_20261019 import audit_roles
    started=time.monotonic();folder=ROOT/'data'/ds;a=read(folder/'audit.json');source=Source(ds);old,oi,orp,oip=source.arrays('train_2m');full,fi,frp,fip=source.arrays('train_4m');order=np.argsort(full);where=order[np.searchsorted(full[order],old)];assert np.array_equal(full[where],old)
    m=source.manifest;identity=m['identity_audit'];family=identity['family_ids'];paths=[family] if isinstance(family,str) else list(family.values());paths+=[identity['exact_vector_digests']];paths=[p['path'] if isinstance(p,dict) else p for p in paths]
    if ds=='openalex-denseon':
        inherited=read(PHASE1/'reports/followup-audit-growth-v2.json');components=np.load(checked(inherited['arrays']['components']));assert len(components)==len(full);closure=dict(inherited=bind(PHASE1/'reports/followup-audit-growth-v2.json'),scope='full original24M source closure, retained4M labels')
    else:
        edges=[audit_roles.key_edges(np.load(p,mmap_mode='r')) for p in paths];labels,iterations=audit_roles.component_labels(source.store.shape[0],edges);del edges;components=labels[full];oldgroups=labels[old]
        protected={}
        for role in ['dev_queries','ref_heldout']:
            protected[role]=int(np.intersect1d(components,labels[source.arrays(role)[0]]).size);assert protected[role]==0
        closure=dict(full_source_rows=source.store.shape[0],iterations=iterations,key_paths=paths,protected_overlap=protected);del labels
    oldgroups=components[where];oldmask=np.zeros(len(full),bool);oldmask[where]=True;newpos=np.flatnonzero(~oldmask);shared=np.intersect1d(oldgroups,components[newpos]);allowed=newpos[~np.isin(components[newpos],shared)];_,ix=np.unique(components[allowed],return_index=True);eligible=allowed[ix];rng=np.random.default_rng(2026102797);newpos=np.sort(rng.choice(eligible,65536,replace=False));refpos=np.r_[where,newpos];assert len(np.unique(components[newpos]))==65536;assert not np.intersect1d(oldgroups,components[newpos]).size
    _,oldrep=np.unique(oldgroups,return_index=True);oq=np.sort(rng.choice(oldrep,512,replace=False));nq=np.sort(rng.choice(65536,1024,replace=False));qpos=np.r_[oq,len(old)+nq];roles=folder/'growth-roles.npz';np.savez(roles,full_reference_positions=refpos,full_new_positions=newpos,old_source_rows=old,new_source_rows=full[newpos],reference_ids=fi[refpos],query_positions=qpos,query_ids=fi[refpos[qpos]],query_components=components[refpos[qpos]],reference_components=components[refpos],old_query_positions=oq,new_query_positions=nq)
    graph=read(checked(read(REG)['graphs'][ds]));assert graph['rows']==len(full);ident=graph['role_identity'];assert ident['ordered_ids_sha256']==sha(fip) and ident['store_rows_sha256']==sha(frp)
    e=np.load(checked({k:graph['edges'][k] for k in ['path','sha256']}));mapping=np.full(len(full),-1,np.int32);mapping[refpos]=np.arange(len(refpos),dtype=np.int32);parts=[]
    for start in range(0,len(e['weights']),2000000):
        left=mapping[e['sources'][start:start+2000000]];right=mapping[e['targets'][start:start+2000000]];keep=(left>=0)&(right>=0)&((left>=len(old))|(right>=len(old)));parts.append((left[keep],right[keep],e['weights'][start:start+2000000][keep]))
    ep=folder/'growth-edges.npz';left=np.concatenate([p[0] for p in parts]);right=np.concatenate([p[1] for p in parts]);weights=np.concatenate([p[2] for p in parts]);np.savez(ep,sources=left,targets=right,weights=weights);degree=np.bincount(np.r_[left[left>=len(old)]-len(old),right[right>=len(old)]-len(old)],minlength=65536);del parts,e
    raw=np.empty((65536,source.store.shape[1]),np.float16)
    for start in range(0,65536,8192):raw[start:start+8192]=source.vectors('train_4m',newpos[start:start+8192])
    rp=folder/'growth-new-raw.npy';np.save(rp,raw);np.save(folder/'growth-new-degree.npy',degree);source.close()
    immutable(folder/'growth-audit.json',dict(status='complete',experiment_id='BDS-R2-growth-preparation-v2',registration=bind(REG),roles=bind(roles),edges=bind(ep),new_raw=bind(rp),new_degree=bind(folder/'growth-new-degree.npy'),old_native=a['native_coordinates']['train'],closure=closure,excluded_split_families=len(shared),old_rows=len(old),new_rows=65536,incident_edges=len(weights),new_isolates=int((degree==0).sum()),elapsed_seconds=time.monotonic()-started,completed_utc=now()))

class Reference:
    def __init__(self,source,positions):self.source=source;self.positions=positions;self.ndim=2;self.shape=(len(positions),source.store.shape[1]);self.dtype=np.dtype('float32')
    def __len__(self):return len(self.positions)
    def __getitem__(self,key):return self.source.vectors('train_4m',self.positions[key])

def project(ds):
    from experiments.openalex_scale48_20261024.public_source import Source
    from experiments.basemap_design_space_20261027.native_detail import fixed_forward
    from experiments.benchmark_20261019.truth_gpu import build_truth_gpu
    from .substrate import normalized
    started=time.monotonic();setup();folder=ROOT/'data'/ds;a=read(folder/'audit.json');g=read(folder/'growth-audit.json');roles=np.load(checked(g['roles']));source=Source(ds);model=parent_model(a);new=fixed_forward(model.model,normalized(np.load(checked(g['new_raw']))));path=folder/'growth-new-native.npy';np.save(path,new)
    old=np.load(checked(g['old_native']),mmap_mode='r');oldids=roles['reference_ids'][:len(old)];rng=np.random.default_rng(2026102797);random=rng.permutation(65536);coherent=np.lexsort((roles['reference_ids'][len(old):],new[:,0]));ap=folder/'growth-arrivals.npz';np.savez(ap,random_order=random,coherent_order=coherent)
    query=source.vectors('train_4m',roles['full_reference_positions'][roles['query_positions']]);view=Reference(source,roles['full_reference_positions']);t=build_truth_gpu(query,view,roles['query_ids'],roles['reference_ids'],'cosine',query_batch=128,reference_chunk_rows=131072,max_resident_reference_bytes=2*GIB,global_audit_query_count=4)
    tp=folder/'growth-truth.npz';np.savez(tp,**{k:v for k,v in t.items() if isinstance(v,np.ndarray)});meta={k:v for k,v in t.items() if not isinstance(v,np.ndarray)}
    source.close();immutable(folder/'growth.json',dict(status='complete',experiment_id='BDS-R2-growth-preparation-v2',registration=bind(REG),audit=bind(folder/'growth-audit.json'),new_native=bind(path),arrival_orders=bind(ap),truth=bind(tp),truth_metadata=meta,old_coordinates_bitwise_reused=True,elapsed_seconds=time.monotonic()-started,completed_utc=now()))

def register():
    from experiments.benchmark_20261019 import audit_roles
    prior=ROOT/'registrations/growth-preparation-v1.json';v=read(prior);v.update(experiment_id='BDS-R2-growth-preparation-v2',created_utc=now(),source=bind(__file__),supersedes=bind(prior),repair='OpenAlex metadata-only path correction to completed phase1 followup-audit-growth-v2; v1 never existed. Original failure retained and charged. No changes to identities, selection, graphs, native model, hypotheses, gates or existing FineWeb/MONET preparation.')
    v['inherited_openalex_closure']=bind(PHASE1/'reports/followup-audit-growth-v2.json');immutable(REG,v)
    ds='openalex-denseon';enqueue(spec('11-growth-audit-recovery-openalex-v2',MODULE+'.growth_prepare_v2',['audit',ds],threads=4,memory=28,seconds=3600,disk=.35,outputs=[ROOT/'data'/ds/'growth-audit.json'],card='P6',experiment='BDS-R2-growth-preparation-v2',registration=REG,sources=[__file__,audit_roles.__file__,Path(__file__).with_name('common.py'),Path(__file__).with_name('substrate.py')]),[dict(path=str(ROOT/'data'/ds/'audit.json'),status='complete')])

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
