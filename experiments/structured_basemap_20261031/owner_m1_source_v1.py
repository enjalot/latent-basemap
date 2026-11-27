"""Fresh M1 source/initializer preparation reusing exact original graph assets."""
from pathlib import Path
import hashlib
import sys
import time
import traceback
from .durable_common import bind,checked,read,write


def prepare(spec,out,np,torch):
    from .owner_r4_assets_v1 import save_array
    from .owner_m1_events_v1 import alias_table,stage_key,global_pack,pack_digest
    from .architecture_truth_v1 import ordered_distances
    from . import m1_components_v1 as components
    from .p4_training_v5 import atomic_torch_save
    science=read(checked(spec['scientific']));inherited=read(checked(spec['original_source']))['result']
    if inherited['source_identity']!=science['source']['identity']:raise ValueError('Original M1 source contract differs from reused producer')
    if inherited['canonical_input']['canonical_bytes_sha256']!=science['source']['canonical_training_bytes_sha256']:raise ValueError('Canonical training bytes changed')
    def array(b,mmap=None):return np.load(checked(b),allow_pickle=False,mmap_mode=mmap)
    ids=array(inherited['roles']['ids']);families=array(inherited['roles']['families'])
    original_ids=array(science['roles']['training']['definition']['record']['ids'])
    if not np.array_equal(ids,original_ids):raise ValueError('Original training order changed')
    graph={k:array(b) for k,b in inherited['graph_arrays'].items()}
    if len(graph['weight'])!=science['source']['original_graph']['n_edges']:raise ValueError('Original directed edge count changed')
    threshold,alias,counts,audit=alias_table(graph['weight'])
    arrays=dict(threshold=save_array(out/'retained/alias-threshold.npy',threshold),
        alias=save_array(out/'retained/alias-target.npy',alias),acceptance_counts=save_array(out/'retained/alias-acceptance53.npy',counts))
    role_sha=science['source']['identity']['roles']['sha256'];key=stage_key(role_sha,'global');packs={}
    for update in (0,1):
        left,right,edges,attempts=global_pack(update,graph['left'],graph['right'],threshold,alias,*key)
        folder=out/'retained'/f'event{update}';folder.mkdir(exist_ok=True)
        packs[str(update)]=dict(arrays={k:save_array(folder/(k+'.npy'),v) for k,v in [('left',left),('right',right),('edges',edges)]},
            digest=pack_digest(update,left,right,ids,key),integer_attempts=attempts)
    orders={};prefix=b'M1-curved-atlas-screen-v2/preparation\0'+bytes.fromhex(role_sha)
    for namespace in ('calibration-rows','alignment-rows'):
        base=prefix+namespace.encode()+b'\0'
        keys=np.fromiter((hashlib.sha256(base+int(i).to_bytes(8,'little')).digest() for i in ids),dtype='S32',count=len(ids))
        # V32 preserves all32 digest bytes including trailing NUL; no text trimming.
        order=np.lexsort((ids,keys.view('V32'))).astype(np.int64)
        orders[namespace]=save_array(out/'retained'/(namespace+'-positions.npy'),order[:32768] if namespace=='calibration-rows' else order)
    panel=array(orders['calibration-rows']);canonical=array(inherited['canonical_input'],'r');values=np.asarray(canonical[panel]);nearest=np.full(len(panel),np.inf);chosen=[];selection=[]
    for step in range(16):
        if step==0:index=0
        else:
            maximum=nearest.max();ties=np.flatnonzero(nearest==maximum);index=int(ties[np.argmin(ids[panel[ties]])])
        chosen.append(index);distance=ordered_distances(values[index:index+1],values)[0]
        nearest=np.minimum(nearest,distance);nearest[chosen]=-np.inf
        selection.append(dict(step=step,training_position=int(panel[index]),stable_id=int(ids[panel[index]]),maximum_remaining_distance=float(nearest.max())))
    prototype_positions=panel[np.asarray(chosen)];prototypes=dict(positions=save_array(out/'retained/prototype-positions.npy',prototype_positions),
        ids=save_array(out/'retained/prototype-ids.npy',ids[prototype_positions]),source=save_array(out/'retained/prototype-source.npy',np.asarray(canonical[prototype_positions])),selection=selection)
    canonical._mmap.close()
    initial={};models=components.encoder_roster();heads=components.head_roster();tensor_hashes={}
    for name,model in [(m.arm,m) for m in models]+list(heads.items()):
        state=model.state_dict();dest=out/'retained'/f'initial-{name}.pt';atomic_torch_save(dest,dict(model=state,scientific=spec['scientific'],fresh=True))
        initial[name]=bind(dest);tensor_hashes[name]={k:hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for k,v in state.items()}
    for model in models[1:]:
        for name,value in models[0].state_dict().items():
            if name=='raw_scalar':continue
            other=model.state_dict()[name]
            if not torch.equal(value,other) or value.data_ptr()==other.data_ptr():raise ValueError('Fresh equal-shaped M1 tensors must match without shared storage')
    scalar_bytes={m.arm:m.raw_scalar.detach().numpy().tobytes().hex() for m in models}
    if scalar_bytes!={'E32-scale':'1872b1bf','E32-radial':'fcd891bf','E16xH16':'fcd891bf'}:raise ValueError('Registered M1 raw scalar bytes differ')
    return dict(scientific=spec['scientific'],original_source=spec['original_source'],roles=inherited['roles'],canonical_input=inherited['canonical_input'],
        graph_arrays=inherited['graph_arrays'],source_identity=inherited['source_identity'],alias=arrays,alias_audit=audit,
        stage_keys={stage:list(stage_key(role_sha,stage)) for stage in ('global','chart','calibration-pairs','diagnostic-positive-pairs')},
        event_prefixes=packs,preparation_orders=orders,prototypes=prototypes,initializers=initial,initial_tensor_hashes=tensor_hashes,
        scalar_bytes=scalar_bytes,parameters={m.arm:sum(p.numel() for p in m.parameters()) for m in models},
        source_graph_reused_without_filter=True,scope='Training-only preparation and fresh initializers. No candidate outcomes or inherited neural weights. Original graph construction cost inherited from P3; new verification/alias/prototypes/initialization charged to M1.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=prepare(spec,out,np,torch)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
