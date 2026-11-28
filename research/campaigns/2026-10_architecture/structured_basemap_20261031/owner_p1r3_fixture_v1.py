"""Small arithmetic/event fixtures; failures are implementation bugs, not research outcomes."""
from pathlib import Path
import copy,sys,time,traceback
from .durable_common import checked,read,write


def run(spec,out,np,torch):
    from . import p1r3_components_v1 as c,p1r3_events_v1 as e,p1r3_probes_v1 as p
    from .owner_m1_events_v1 import alias_table
    science=read(checked(spec['scientific']));graph=read(checked(spec['graph_result']))['result'];arrays={k:np.load(checked(v),mmap_mode='r',allow_pickle=False) for k,v in graph['arrays'].items()};edges={k:np.load(checked(v),mmap_mode='r',allow_pickle=False) for k,v in graph['graph_arrays'].items()};families=np.load(checked(graph['roles']['families']));key=e.stage_key(science['source']['roles']['sha256'],'warm');args=[edges['left'],edges['right'],arrays['positive_ordinals'],arrays['alias_threshold'],arrays['alias_target'],arrays['stable_id_order'],families,arrays['exclusion_offsets'],arrays['exclusion_targets'],*key];s=time.monotonic();first=e.code_pack(0,*args);compile_seconds=time.monotonic()-s;s=time.monotonic();repeat=e.code_pack(0,*args);same=all(np.array_equal(a,b) for a,b in zip(first,repeat));repeat_seconds=time.monotonic()-s
    if not same:raise AssertionError('Counter pack is not exactly repeatable')
    a,b,neg,ordinal,attempts,fallback=first
    if not np.array_equal(a,edges['left'][ordinal]) or not np.array_equal(b,edges['right'][ordinal]):raise AssertionError('Original edge identities differ')
    for i in range(1024):
        for candidate in neg[i]:
            if candidate>=0 and e.forbidden(a[i],candidate,families,arrays['exclusion_offsets'],arrays['exclusion_targets']):raise AssertionError('Forbidden negative')
    empty=e.legal_negative(0,0,0,0,np.array([0],np.int64),np.array([7],np.int64),np.array([0,0],np.int64),np.array([],np.uint32),*key)
    if empty[0]!=-1 or not empty[2] or empty[1]!=64:raise AssertionError('Empty complement fallback changed')
    for v in (*arrays.values(),*edges.values()):v._mmap.close()
    rng=np.random.default_rng(7);t=torch.from_numpy(rng.normal(size=(64,64)).astype(np.float32));root=torch.from_numpy(rng.normal(size=(64,3)).astype(np.float32));enc=c.Encoder();router=c.Router();head=c.Hadd();counts=[sum(v.numel() for v in m.parameters()) for m in (enc,router,head)]
    if counts!=[12448,495,96992]:raise AssertionError(('Parameter count',counts))
    with torch.no_grad():router.weight[:,0]=1;router.bias.copy_(torch.linspace(-.1,.1,15));head.U.copy_(torch.from_numpy(rng.normal(scale=.01,size=tuple(head.U.shape)).astype(np.float32)))
    z=enc(t);leaf,prefix,logits=router(z);path,_=router.hard(z)
    if not torch.allclose(leaf.sum(1),torch.ones(64),atol=1e-6,rtol=0):raise AssertionError('Soft leaves do not partition')
    raw=head(t,root,path,canonical=True);compiled=head(t,root,path,canonical=True,compiled=True);delta=float((raw-compiled).abs().max());tol=1e-5*max(1,float(raw.abs().max()))
    if delta>tol:raise AssertionError(('Compiled raw difference',delta,tol))
    before=copy.deepcopy(router.state_dict());router.project()
    with torch.no_grad():router.weight.fill_(4.)
    router.project();maxnorm=float(torch.linalg.vector_norm(router.weight.double(),dim=1).max())
    # Verify segmented alias reconstruction and the directed/node incidence map.
    paths=np.array([[1,3,7,15],[1,3,7,15],[2,5,11,23],[2,5,11,23]],np.int64);left=np.array([0,0,0,1,2,3]);right=np.array([1,1,2,0,3,2]);weights=np.array([.2,.4,.8,.5,.3,.7],np.float32);offset,index,mass=e.node_edge_index(paths,left,right,np.arange(6,dtype=np.uint32),weights);threshold,alias=e.segmented_alias(offset,index,weights,mass)
    for depth in range(4):
        for row in range(4):
            lo,hi=offset[depth,row:row+2];n=hi-lo
            if n:
                prob=threshold[lo:hi]/n;prob+=np.bincount(alias[lo:hi]-lo,weights=(1-threshold[lo:hi])/n,minlength=n)
                if not np.allclose(prob,weights[index[lo:hi]].astype(np.float64)/mass[depth,row],rtol=1e-12,atol=1e-15):raise AssertionError('Node alias law differs')
    cycle=e.IncidenceCycle(np.array([1,2,3],np.int32),np.array([5,8,1],np.int64),science['source']['roles']['sha256']);saved=cycle.state();one=cycle.take(8);cycle.restore(saved);two=cycle.take(8)
    if not all(np.array_equal(x,y) for x,y in zip(one,two)):raise AssertionError('Incidence cycle replay mismatch')
    return dict(complete=True,event_pack_exact_repeat=True,all16384_negatives_eligible=True,empty_complement_preserved=True,model_parameter_counts=counts,compiled_coordinate_difference=delta,compiled_tolerance=tol,projected_max_norm=maxnorm,segmented_alias_exact_law=True,incidence_cycle_exact_replay=True,compile_seconds=compile_seconds,repeat_event_seconds=repeat_seconds,scope='Engineering fixtures only; synthetic arrays are test inputs, not new research data. No familyload/quality/scientificgate evaluated.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=run(spec,out,np,torch);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
