"""M4 source-only role, directed-graph and overview-tree materialization.

No candidate fit, selector label or development quality is computed. The
induced graph keeps original directed incidences and their original targets.
"""
from pathlib import Path
import gzip
import hashlib
import shutil
import struct
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def fit_tree(values,np):
    nodes={};owners=np.empty(len(values),np.int32);margins=np.full(len(values),np.inf,np.float64)
    def split(rows,path):
        if len(path)==4:
            if len(rows)<2048:raise ValueError('Registered M4 tree leaf below2048')
            owner=int(path,2);owners[rows]=owner;nodes[path]=dict(leaf=True,owner=owner,count=len(rows));return
        current=values[rows].astype(np.float64);qs=np.quantile(current,[.25,.5,.75],axis=0,method='linear');iqr=qs[2]-qs[0];axis=int(np.argmax(iqr))
        if not iqr[axis]>0:raise ValueError('Zero-IQR M4 split')
        cut=float(qs[1,axis]);left=current[:,axis]<=cut
        if left.all() or not left.any():raise ValueError('Empty M4 tree child')
        margins[rows]=np.minimum(margins[rows],np.abs(current[:,axis]-cut)/iqr[axis])
        nodes[path]=dict(leaf=False,axis=axis,threshold=cut,iqr=float(iqr[axis]),count=len(rows),left_count=int(left.sum()))
        split(rows[left],path+'0');split(rows[~left],path+'1')
    split(np.arange(len(values)),'');return dict(schema='m4-iqr-median-ties-left-depth4-v1',nodes=nodes,boundary_threshold=float(np.quantile(margins,.10,method='linear')),boundary_rule='margin<threshold'),owners,margins


def route_tree(tree,values,np):
    owners=np.empty(len(values),np.int32);margins=np.full(len(values),np.inf,np.float64)
    def visit(rows,path):
        if not len(rows):return
        node=tree['nodes'][path]
        if node['leaf']:owners[rows]=node['owner'];return
        x=values[rows,node['axis']].astype(np.float64);margins[rows]=np.minimum(margins[rows],np.abs(x-node['threshold'])/node['iqr'])
        left=x<=node['threshold'];visit(rows[left],path+'0');visit(rows[~left],path+'1')
    visit(np.arange(len(values)),'');return owners,margins


def prepare(spec,out,np):
    from numba import njit
    from .owner_r4_assets_v1 import save_array
    science=read(checked(spec['scientific']));cached=read(checked(science['source_cache']))['result']
    original_roles=read(checked(science['source_identity']['roles']))
    training=cached['roles']['train_A_1000000'];ids=np.load(checked(training['ids']),allow_pickle=False);families=np.load(checked(training['families']),allow_pickle=False)
    _,representatives=np.unique(families,return_index=True);representatives=np.sort(representatives)[:344064]
    if len(representatives)!=344064:raise ValueError('Insufficient registered training families')
    positions=dict(G=representatives[:262144],S=representatives[262144:278528],R_s=representatives[278528:])
    roles={}
    for name,rows in positions.items():
        roles[name]=dict(ids=save_array(out/'retained'/f'{name}-ids.npy',ids[rows]),families=save_array(out/'retained'/f'{name}-families.npy',families[rows]),
            positions=save_array(out/'retained'/f'{name}-positions.npy',rows.astype(np.int64)),canonical_parent=cached['canonical']['train_A_1000000'],parent_role=training['parent'])
    split=sorted(range(len(positions['S'])),key=lambda i:(hashlib.sha256(b'M4-R2-selector-split-v1\0'+struct.pack('<QQ',2026103042,int(families[positions['S'][i]]))).digest(),int(families[positions['S'][i]]),int(ids[positions['S'][i]])))
    roles['S']['fit_positions']=save_array(out/'retained/S-fit-positions.npy',np.sort(np.asarray(split[:12288],np.int64)))
    roles['S']['calibration_positions']=save_array(out/'retained/S-calibration-positions.npy',np.sort(np.asarray(split[12288:],np.int64)))
    components=np.load(checked(science['source_identity']['components']),mmap_mode='r',allow_pickle=False)
    for name,role_name,count in [('query','dev',4096),('reference','reference_clean',262144)]:
        original=original_roles['records'][role_name];ii=np.load(checked(original['ids']),mmap_mode='r',allow_pickle=False)[:count].astype(np.int64)
        rr=np.load(checked(original['selector']),mmap_mode='r',allow_pickle=False)[:count].astype(np.int64);ff=np.asarray(components[rr],np.int64)
        roles[name]=dict(ids=save_array(out/'retained'/f'{name}-ids.npy',ii),families=save_array(out/'retained'/f'{name}-families.npy',ff),source_rows=save_array(out/'retained'/f'{name}-source-rows.npy',rr),parent_role=original)
        if name=='reference':roles[name]['canonical_parent']=cached['canonical']['reference_clean'];roles[name]['prefix_rows']=count
    components._mmap.close()
    sets={k:set(np.load(checked(v['families']),allow_pickle=False).tolist()) for k,v in roles.items()}
    for first in sets:
        for second in sets:
            if first<second and sets[first].intersection(sets[second]):raise ValueError('M4 family roles overlap: '+first+'/'+second)
    if len(sets['query'])!=4096:raise ValueError('Query families not distinct')
    # Extract only the missing dev canonical bytes. No model or outcome access.
    from .sources import Source
    from .p1_pipeline_v1 import clamp_known_import_effects
    source=Source('openalex');guard,_=clamp_known_import_effects()
    try:
        if bind(source.role_path)!=science['source_identity']['roles']:raise ValueError('Canonical source-role producer differs')
        role=source.role('dev',4096);query=np.empty((4096,768),np.float32)
        for start in range(0,4096,1024):query[start:start+1024]=role[start:start+1024]
        expected=np.load(checked(cached['canonical']['dev']),mmap_mode='r',allow_pickle=False)
        if not np.array_equal(query[:len(expected)].view(np.uint32),np.asarray(expected).view(np.uint32)):raise ValueError('Inherited query canonical bytes differ')
        expected._mmap.close();roles['query']['canonical']=save_array(out/'retained/query-canonical.npy',query)
    finally:source.close()
    g=positions['G'];root=np.load(checked(cached['coordinates']['train_A_1000000']['root2']),mmap_mode='r',allow_pickle=False)
    tree,owners,margins=fit_tree(np.asarray(root[g]),np);write(out/'retained/tree.json',tree)
    for name,rows in positions.items():
        v=np.asarray(root[rows]);own,margin=(owners,margins) if name=='G' else route_tree(tree,v,np)
        roles[name]['root2']=save_array(out/'retained'/f'{name}-root2.npy',v)
        roles[name]['owners']=save_array(out/'retained'/f'{name}-owners.npy',own)
        roles[name]['margins']=save_array(out/'retained'/f'{name}-margins.npy',margin)
    root._mmap.close()
    root=np.load(checked(cached['coordinates']['reference_clean']['root2']),mmap_mode='r',allow_pickle=False)
    own,margin=route_tree(tree,root[:262144],np);roles['reference']['root2_parent']=cached['coordinates']['reference_clean']['root2']
    roles['reference']['owners']=save_array(out/'retained/reference-owners.npy',own);roles['reference']['margins']=save_array(out/'retained/reference-margins.npy',margin);root._mmap.close()
    recovered=out/'scratch/original-directed-knn.npy';start=time.monotonic()
    with gzip.open(checked(science['directed_knn_archive']),'rb') as src,recovered.open('xb') as dest:shutil.copyfileobj(src,dest,8*1024**2)
    if bind(recovered)['sha256']!=science['directed_knn_original']['sha256']:raise ValueError('Restored directed-neighbor bytes differ')
    knn=np.load(recovered,mmap_mode='r',allow_pickle=False)
    if knn.shape!=(1000000,15):raise ValueError('Original directed list shape differs')
    graph=read(checked(science['original_graph']));arrays={k:np.load(checked(graph['arrays'][k]),mmap_mode='r',allow_pickle=False) for k in ('offsets','targets','original_weights')}
    lookup=np.full(1000000,-1,np.int32);lookup[g]=np.arange(len(g),dtype=np.int32)
    @njit(cache=False,fastmath=False,parallel=False)
    def induce(g,lookup,knn,offsets,targets,weights,owners):
        ends=np.full((len(g),15),-1,np.int32);value=np.zeros((len(g),15),np.float32);degree=np.zeros(len(g),np.int32);same=np.zeros(len(g),np.int32);missing=[];zero=0
        for i in range(len(g)):
            old=g[i]
            for slot in range(15):
                other=knn[old,slot]
                if other<0 or other>=len(lookup):raise ValueError('Original neighbor index invalid')
                local=lookup[other]
                if local<0 or local==i:continue
                lo=offsets[old];hi=offsets[old+1]
                while lo<hi:
                    mid=(lo+hi)//2
                    if targets[mid]<other:lo=mid+1
                    else:hi=mid
                if lo>=offsets[old+1] or targets[lo]!=other:missing.append((old,other));continue
                weight=weights[lo]
                if weight<=0:zero+=1;continue
                ends[i,slot]=local;value[i,slot]=weight;degree[i]+=1
                if owners[i]==owners[local]:same[i]+=1
        return ends,value,degree,same,missing,zero
    ends,weights,degree,same,missing,zero=induce(g,lookup,knn,arrays['offsets'],arrays['targets'],arrays['original_weights'],owners)
    sparse_zero=[]
    if missing:
        # A directed neighbor may have a numerical-zero fuzzy weight omitted
        # from sparse storage. Authenticate the raw archive, never invent an edge.
        manifest=read(checked(science['source_identity']['edge_manifest']))
        if spec['original_edges']['sha256']!=manifest['graph_sha256']:raise ValueError('Raw fuzzy archive identity differs')
        with np.load(checked(spec['original_edges']),allow_pickle=False) as raw:
            raw_sources=raw['sources'];raw_targets=raw['targets'];raw_weights=raw['weights']
            for old,other in missing:
                found=np.flatnonzero((raw_sources==old)&(raw_targets==other))
                if len(found) and np.any(raw_weights[found]!=0):raise ValueError('Nonzero original incidence lost in filtered CSR')
                sparse_zero.append(dict(source_row=int(old),target_row=int(other),raw_entries=int(len(found)),raw_implicit_or_explicit_zero=True))
        zero+=len(sparse_zero)
    if not np.isfinite(weights).all() or (weights>1).any():raise ValueError('Original fuzzy targets invalid')
    arrays_out={name:save_array(out/'retained'/f'graph-{name}.npy',value) for name,value in [('targets_by_original_slot',ends),('weights_by_original_slot',weights),('degree',degree),('same_owner_degree',same)]}
    for value in arrays.values():value._mmap.close()
    knn._mmap.close()
    graph_summary=dict(directed_edges=int(degree.sum()),same_owner_edges=int(same.sum()),zero_degree_anchors=int((degree==0).sum()),zero_same_owner_anchors=int((same==0).sum()),degree_quantiles=np.quantile(degree,[0,.1,.5,.9,1]).tolist(),same_owner_degree_quantiles=np.quantile(same,[0,.1,.5,.9,1]).tolist(),missing_original_nonzero_incidences=0,sparse_zero_incidences=sparse_zero,zero_original_weights=int(zero),per_owner=[dict(owner=i,rows=int((owners==i).sum()),nonempty_anchors=int(((owners==i)&(same>0)).sum())) for i in range(16)])
    return dict(scientific=spec['scientific'],roles=roles,tree=bind(out/'retained/tree.json'),graph=arrays_out,graph_summary=graph_summary,
        graph_build_seconds=time.monotonic()-start,restored_directed=bind(recovered),all_roles_family_disjoint=True,new_direct_input_union=344064,
        inherited_parent=science['parent'],inherited_graph=science['source_identity']['graph'],
        scope='Source-only materialization, exact induced directed1M-list on G; no M4 fitted quality. Query root projection is still required. No new relations or protected-role access.')


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic()
    from .owner_r4_worker_v2 import environment
    try:
        np,torch,guard=environment(False);result=prepare(spec,out,np)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
