"""H46: separate source-distance precision from finite-anchor root jumps."""
from .common import *
from . import chart_boundary_paths as paths
from experiments.universality_capacity_20261028 import sources
import numpy as np
import sys
import time

REG=ROOT/'registrations/hierarchy-root-cutoff-diagnostic-v1.json'
QUAL=ROOT/'reports/hierarchy-root-cutoff-diagnostic-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-root-cutoff-diagnostic-enrollment-v1.json'
EXPERIMENT='UC-B2-H46-root-cutoff-diagnostic-v1'


def directory(ds): return ROOT/'hierarchy'/ds/'root-cutoff-diagnostic-v1'


def registry():
    r=read(REG)
    for binding in r['sources']: checked(binding)
    return r


class Exact64:
    """Per-query fixed-order float64 cosine reductions, stable ID tie order."""
    def __init__(self,x,ids):
        self.x=np.asarray(x,np.float64);self.ids=np.asarray(ids,np.int64)
        self.norm=np.sqrt(np.einsum('ij,ij->i',self.x,self.x,optimize=False))
        assert (self.norm>0).all() and len(np.unique(self.ids))==len(self.ids)
    def query(self,q,k=16):
        rows=[];distances=[]
        for v in np.asarray(q,np.float64):
            qnorm=np.sqrt(np.einsum('i,i->',v,v,optimize=False));assert qnorm>0
            dot=np.einsum('ij,j->i',self.x,v,optimize=False)
            d=np.maximum(1-np.clip(dot/(self.norm*qnorm),-1,1),0)
            order=np.lexsort((self.ids,d))[:k]
            rows.append(order);distances.append(d[order])
        return np.asarray(rows,np.int64),np.asarray(distances,np.float64)


def interpolate(layout,nn,dd,taper=False):
    dd=np.asarray(dd[:,:15],np.float64);nn=np.asarray(nn[:,:15],np.int64)
    width=np.maximum(dd[:,-1]-dd[:,0],1e-6)
    weight=np.exp(-(dd-dd[:,:1])/width[:,None])
    fallback=np.zeros(len(dd),bool)
    if taper:
        weight=np.maximum(weight-weight[:,-1:],0)
        fallback=weight.sum(1)<=1e-15
        weight[fallback]=1
    weight/=weight.sum(1,keepdims=True)
    z=np.einsum('ij,ijk->ik',weight,np.asarray(layout,np.float64)[nn],optimize=False).astype(np.float32)
    return z,weight,fallback


def qualify():
    registry();rng=np.random.default_rng(301046);fixtures=[]
    for kind in ('random','duplicates','all_tied'):
        x=rng.normal(size=(257,19)).astype(np.float32);ids=rng.permutation(np.arange(len(x),dtype=np.int64)*17+9)
        if kind=='duplicates':x[:32]=x[0]
        if kind=='all_tied':x[:]=x[0]
        q=x[:17].copy();index=Exact64(x,ids);nn,dd=index.query(q)
        for i,v in enumerate(q.astype(np.float64)):
            norm=np.linalg.norm(x.astype(np.float64),axis=1)*np.linalg.norm(v)
            d=np.maximum(1-np.clip(np.sum(x.astype(np.float64)*v,axis=1)/norm,-1,1),0)
            assert np.allclose(dd[i],d[nn[i]],rtol=0,atol=2e-15)
            if kind=='random':assert np.array_equal(nn[i],np.lexsort((ids,d))[:16])
        if kind=='all_tied':assert np.array_equal(ids[nn],np.tile(np.sort(ids)[:16],(len(q),1)))
        reverse=index.query(q[::-1]);assert np.array_equal(reverse[0][::-1],nn) and np.array_equal(reverse[1][::-1],dd)
        singleton=index.query(q[:1]);assert np.array_equal(singleton[0],nn[:1]) and np.array_equal(singleton[1],dd[:1])
        perm=rng.permutation(len(x));other=Exact64(x[perm],ids[perm]).query(q)
        assert np.array_equal(ids[perm[other[0]]],ids[nn]) and np.array_equal(other[1],dd)
        fixtures.append(dict(kind=kind,reverse_singleton_reference_permutation_exact=True,independent_distance_agreement_2e15=True))
    # At a cutoff exchange, fourteen coordinates stay fixed and the 15th changes.
    layout=np.zeros((16,2));layout[14]=[2,0];layout[15]=[-2,0]
    nn=np.array([list(range(15)),list(range(14))+[15]])
    dd=np.tile(np.r_[np.linspace(.1,.8,14),1.],(2,1))
    old,ow,_=interpolate(layout,nn,dd);new,nw,fallback=interpolate(layout,nn,dd,True)
    assert np.array_equal(old,paths.parent.geometry.interpolation(layout,nn,dd))
    assert np.linalg.norm(old[0]-old[1])>0 and np.array_equal(new[0],new[1])
    assert (ow[:,-1]>0).all() and (nw[:,-1]==0).all() and not fallback.any()
    _,_,fallback=interpolate(layout,nn,np.zeros((2,15)),True);assert fallback.all()
    immutable(QUAL,dict(status='passed',registration=bind(REG),fixtures=fixtures,original_interpolation_exact=True,
        nonzero_cutoff_weight_exchange_jump=True,taper_cutoff_weight_and_exchange_jump_zero=True,all_equal_distance_fallback_explicit=True,
        scope='Numerical/analytical fixtures only, not new semantic data or scientific replication.',completed_utc=now()))


def run(ds):
    start=time.monotonic();r=registry();assert read(QUAL)['status']=='passed'
    out=directory(ds);out.mkdir(parents=True,exist_ok=True);inp=r['inputs'][ds]
    old=read(checked(inp['old_paths']));a=np.load(checked(old['arrays']));prep=read(checked(old['prepare']));ep=np.load(checked(prep['arrays']))
    pre=read(checked(inp['support_prepare']));state=np.load(checked(pre['state']));fine=np.load(checked(inp['fine_state']))
    source=sources.Source(ds);assert source.source_bindings==pre['source_bindings'] and bind(source.role_path)==inp['source_roles']
    support=source.role('train_A_1000000',paths.parent.ROOT_SUPPORT);x=support.materialize()
    assert not np.isin(np.r_[ep['left_ids'],ep['right_ids']],support.ids).any()
    layout=state['root_training'][:paths.parent.ROOT_SUPPORT];index=Exact64(x,support.ids)
    def evaluate(v):
        nn,dd=index.query(v);z,w,_=interpolate(layout,nn,dd);zt,wt,fallback=interpolate(layout,nn,dd,True)
        head=paths.parent.spatial.route(z,fine,6)-64;th=paths.parent.spatial.route(zt,fine,6)-64
        return dict(root=z,taper_root=zt,heads=head,taper_heads=th,neighbors=nn,distances=dd,weights=w,taper_weights=wt,taper_fallback=fallback)
    def route(v):return evaluate(v)['heads']
    all_endpoints=np.concatenate([ep['left'],ep['right']]);end=evaluate(all_endpoints);n=len(ep['left'])
    eligible=(end['heads'][:n]==ep['left_leaf'])&(end['heads'][n:]==ep['left_leaf']+1)
    mapping=np.flatnonzero(eligible)
    records,snaps,grid_t,grid_leaf=paths.bracket_paths(ep['left'][mapping],ep['right'][mapping],ep['left_leaf'][mapping],route) if len(mapping) else ([],[],np.linspace(0,1,33),np.empty((0,33),np.int64))
    for rec in records:rec['path']=int(mapping[rec['path']])
    for snap in snaps:snap['path']=int(mapping[snap['path']])
    for i in np.flatnonzero(~eligible):records.append(dict(path=int(i),status='unresolved_endpoint_route',reason='Float64 root routing changes an original endpoint owner; no replacement',left_leaf=int(ep['left_leaf'][i])))
    records.sort(key=lambda v:v['path'])
    def describe(snap,result,v,previous=None):
        nn=result['neighbors'];z=result['root'];zt=result['taper_root']
        row=dict(**snap,input_distance=float(np.linalg.norm(v[1].astype(np.float64)-v[0])),
            original_kernel_root_gap=float(np.linalg.norm(z[1].astype(np.float64)-z[0])),
            tapered_kernel_root_gap=float(np.linalg.norm(zt[1].astype(np.float64)-zt[0])),
            original_heads=result['heads'].tolist(),taper_heads=result['taper_heads'].tolist(),
            neighbor15_overlap=int(len(np.intersect1d(nn[0,:15],nn[1,:15]))),
            neighbor14_overlap=int(len(np.intersect1d(nn[0,:14],nn[1,:14]))),
            cutoff_weights=result['weights'][:,-1].tolist(),cutoff_distance_margins=(result['distances'][:,15]-result['distances'][:,14]).tolist(),
            taper_fallback=result['taper_fallback'].tolist())
        if previous is not None:
            row.update(fp32_root_gap=float(np.linalg.norm(previous['root'][1].astype(np.float64)-previous['root'][0])),
                fp32_neighbor15_overlap=int(len(np.intersect1d(*previous['root_neighbors']))),
                precision_same_heads=np.array_equal(result['heads'],previous['heads']),
                precision_neighbor_overlap=[int(len(np.intersect1d(nn[j,:15],previous['root_neighbors'][j]))) for j in range(2)])
        return row
    trace=[];vectors=[];payloads=[]
    for snap in snaps:
        i=snap['path'];v=paths.interpolate(ep['left'][i],ep['right'][i],np.array([snap['lo'],snap['hi']]))
        result=evaluate(v);assert np.array_equal(result['heads'],[ep['left_leaf'][i],ep['left_leaf'][i]+1])
        trace.append(describe(snap,result,v));vectors.append(v);payloads.append(result)
    old_final=[];old_vectors=[];old_payload=[]
    for rec in old['paths']:
        if rec['status'] not in ('bounded_complete','precision_stop'):continue
        candidates=[(i,s) for i,s in enumerate(old['snapshots']) if s['path']==rec['path']];i,snap=candidates[-1]
        v=a['vectors'][i];result=evaluate(v)
        previous={k:a[k][i] for k in ('root','root_neighbors','heads')}
        old_final.append(describe(snap,result,v,previous));old_vectors.append(v);old_payload.append(result)
    payload=dict(endpoint_heads=end['heads'],endpoint_taper_heads=end['taper_heads'],endpoint_roots=end['root'],endpoint_taper_roots=end['taper_root'],
        grid_t=grid_t,grid_leaf=grid_leaf,grid_original_paths=mapping,training_root_rms=np.sqrt(np.square(layout.astype(np.float64)-layout.mean(0)).sum(1).mean()))
    for prefix,vs,ps in [('fp64',vectors,payloads),('old_bracket',old_vectors,old_payload)]:
        if ps:
            payload[prefix+'_vectors']=np.stack(vs)
            payload.update({prefix+'_'+k:np.stack([v[k] for v in ps]) for k in ps[0]})
    path=out/'diagnostic.npz';np.savez_compressed(path,**payload)
    immutable(out/'diagnostic.json',dict(status='complete',scientific_status='complete',registration=bind(REG),dataset=ds,
        arrays=bind(path),paths=records,snapshots=trace,old_fp32_brackets=old_final,eligible_endpoint_pairs=int(eligible.sum()),selected_endpoint_pairs=n,
        source_support_sha256=paths.parent.atlas.sha_bytes(x),support_ids_sha256=paths.parent.atlas.sha_bytes(support.ids),source_pca_verified_rows=source.verified_rows,
        validity='Same original H44 endpoint roster; fixed-order float64 source reductions and stable IDs, same15 neighbors and original interpolation formula. Changed endpoint routes are unresolved. Old FP32 outcomes remain untouched.',
        mechanism='At fixed float64 neighbors/distances, subtracting the cutoff weight isolates its nonzero contribution. Taper is evaluated on the original-kernel brackets, not tuned or evaluated as a replacement map.',
        limits='Finite synthetic paths, arithmetic threshold changes and source-neighbor switches are distinct. No learned-head refit, full-map coordinate migration, quality, density, cost-of-serving or promotion claim.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()


def analyze(ds):
    registry();out=directory(ds);v=read(out/'diagnostic.json');done=[]
    for rec in v['paths']:
        subset=[s for s in v['snapshots'] if s['path']==rec['path']]
        if subset and rec['status'] in ('bounded_complete','precision_stop'):done.append(subset[-1])
    old=v['old_fp32_brackets'];levels=[0,.1,.5,.9,1]
    def summary(rows):
        result=dict(rows=len(rows))
        if rows:
            for key in ('input_distance','original_kernel_root_gap','tapered_kernel_root_gap'):
                result[key+'_quantiles']=np.quantile([x[key] for x in rows],levels).tolist()
            result.update(neighbor15_switches=sum(x['neighbor15_overlap']<15 for x in rows),
                same_first14_neighbors=sum(x['neighbor14_overlap']==14 for x in rows),
                any_taper_fallback=sum(any(x['taper_fallback']) for x in rows),
                original_kernel_crosses_siblings=sum(x['original_heads'][1]==x['original_heads'][0]+1 for x in rows),
                taper_changes_either_owner=sum(x['original_heads']!=x['taper_heads'] for x in rows))
        return result
    immutable(out/'analysis.json',dict(status='complete',scientific_status='complete',registration=bind(REG),dataset=ds,
        diagnostic=bind(out/'diagnostic.json'),quantile_levels=levels,fp64_paths=summary(done),old_fp32_brackets=summary(old),
        old_brackets_keep_both_fp32_heads=sum(x['precision_same_heads'] for x in old),
        selected_endpoint_pairs=v['selected_endpoint_pairs'],eligible_endpoint_pairs=v['eligible_endpoint_pairs'],
        interpretation='Original FP32 brackets and new FP64 brackets answer different threshold questions. A moved threshold is not proof that precision removes seams. Within a fixed bracket, kernel ablation holds neighbors and distances constant.',
        uncertainty='Complete descriptive finite path records, not IID inference, natural arrival frequency or mathematical continuity proof.',promotion='Not assessed',completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
