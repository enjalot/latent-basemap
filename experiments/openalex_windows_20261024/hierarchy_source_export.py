"""Export and fully replay independent child tiles for the fixed10M reference set."""
from .common import *
from .scale_place_v2 import context
from .scale_score import placed
from experiments.tile_zoom_round2_20261022.sources import Source
from experiments.benchmark_20261019.truth import array_sha256
import numpy as np
import time


def run():
    start=time.monotonic();rp=ROOT/'registrations/hierarchy-source-export-v1.json';reg=read(rp)
    parent_name,child_name=reg['parent'],reg['child']
    _,pf,parent_fit,pp,parent_geo,_,_,parent_train,_=context(parent_name)
    _,cf,child_fit,cp,child_geo,_,_,child_train,_=context(child_name)
    assert child_fit['dimension']==parent_fit['dimension']==2
    assert cp['parent_partition']==parent_fit['partition']
    owner_train=np.load(cp['owner']['path']);ancestor=np.load(cp['ancestor']['path'])
    coarse=read(child_fit['coarse_parent']['path'])
    owner_binding=coarse['roles']['proj_8m']['owners'];assert bind(owner_binding['path'])==owner_binding
    owner_projection=np.load(owner_binding['path'])
    parent_projection,parent_bindings=placed(parent_name,'micro_source10','proj_8m',8000000)
    child_projection,child_bindings=placed(child_name,'micro_source10','proj_8m',8000000)
    parents=np.concatenate((parent_train,parent_projection));children=np.concatenate((child_train,child_projection))
    assert parents.dtype==children.dtype==np.float64
    owners=np.r_[owner_train,owner_projection];assert len(owners)==10000000
    source=Source('openalex-denseon');ids=[];id_bindings={}
    for role in ['train_2m','proj_8m']:
        _,values,_,path=source.arrays(role);ids.append(np.asarray(values,np.int64));id_bindings[role]=bind(path)
    identities=np.concatenate(ids);source.close()
    sorted_ids=np.sort(identities);assert np.all(np.diff(sorted_ids)>0)
    identity_hash=array_sha256(sorted_ids);del sorted_ids
    score_bindings={}
    for name in [parent_name,child_name]:
        path=ROOT/'scale-scores'/name/'micro_source10/mixed-10000000/summary.json';score=read(path)
        assert score['identity']['reference_ids_set_sha256']==identity_hash
        score_bindings[name]=bind(path)
    # Check every point at both levels, not only sampled tiles.
    for first in range(0,len(owners),32768):
        sl=slice(first,min(first+32768,len(owners)))
        child_route=child_geo.route(children[sl])[0];parent_route=parent_geo.route(parents[sl])[0]
        assert not child_route[:,0].any()and not parent_route[:,0].any()
        np.testing.assert_array_equal(child_route[:,1],owners[sl])
        np.testing.assert_array_equal(parent_route[:,1],ancestor[owners[sl]])
    counts=np.bincount(owners,minlength=len(ancestor));offsets=np.r_[0,np.cumsum(counts)]
    order=np.lexsort((identities,owners))
    lo,hi=np.load(cp['lower']['path']),np.load(cp['upper']['path'])
    plo,phi=np.load(pp['lower']['path']),np.load(pp['upper']['path'])
    assert np.all(lo>=plo[ancestor])and np.all(hi<=phi[ancestor])
    for parent in range(len(plo)):
        child=ancestor==parent
        np.testing.assert_allclose(np.prod(hi[child]-lo[child],axis=1).sum(),np.prod(phi[parent]-plo[parent]),rtol=1e-11,atol=1e-11)
    policy_reg=read(ROOT/'registrations/round38-v1.json')
    policies={}
    for arm,name in policy_reg['names'].items():
        policy_fit_path=ROOT/'fits'/name/'fit.json';policy_fit=read(policy_fit_path)
        policy_partition=read(policy_fit['partition']['path'])
        keep_binding=policy_partition['keep_fine'];assert bind(keep_binding['path'])==keep_binding
        keep=np.load(keep_binding['path']);assert keep.shape==(256,)
        policy_train=np.load(policy_fit['coordinates']['path'],mmap_mode='r')
        policy_projection,policy_bindings=placed(name,'micro_source10','proj_8m',8000000)
        for first in range(0,len(owners),32768):
            stop=min(first+32768,len(owners));sl=slice(first,stop)
            composed=np.where(keep[ancestor[owners[sl]],None],children[sl],parents[sl])
            if stop<=2000000:
                expected=policy_train[sl]
            elif first>=2000000:
                expected=policy_projection[first-2000000:stop-2000000]
            else:
                expected=np.r_[policy_train[first:],policy_projection[:stop-2000000]]
            np.testing.assert_array_equal(composed,expected)
        policies[arm]=dict(fit=bind(policy_fit_path),partition=policy_fit['partition'],
            keep_fine_by_original_parent=keep.tolist(),selected_display_leaves=policy_partition['realized_leaves'],
            replayed_all10000000=True,projection=policy_bindings,reference_loading=policy_fit['reference_loading'],
            instruction='If true, use each child tile and child_xy. If false, gather all child files sharing that ancestor and use parent_xy. Ownership remains inside the same original parent.')
    dtype=np.dtype([('stable_id','<i8'),('parent_xy','<f8',(2,)),('child_xy','<f8',(2,))],align=False)
    assert dtype.itemsize==40
    out=ROOT/'delivery/hierarchy-source10-10m-v1';out.mkdir();tiles=[]
    nodes=cp['geometry']['nodes'];node_for={n['leaf_owner']:i for i,n in enumerate(nodes)if n['leaf_owner']is not None}
    for leaf in range(len(counts)):
        ix=order[offsets[leaf]:offsets[leaf+1]]
        records=np.empty(len(ix),dtype);records['stable_id']=identities[ix];records['parent_xy']=parents[ix];records['child_xy']=children[ix]
        assert np.all(np.diff(records['stable_id'])>0)
        path=out/f'tile-{leaf:04d}.bin';records.tofile(path)
        replay=np.fromfile(path,dtype=dtype)
        assert replay.tobytes()==records.tobytes()
        np.testing.assert_array_equal(replay['stable_id'],identities[ix])
        np.testing.assert_array_equal(replay['parent_xy'].copy().view(np.uint64),parents[ix].view(np.uint64))
        np.testing.assert_array_equal(replay['child_xy'].copy().view(np.uint64),children[ix].view(np.uint64))
        node=node_for[leaf];node_path=[]
        while node>=0:node_path.append(node);node=nodes[node]['parent']
        tiles.append(dict(leaf=leaf,ancestor=int(ancestor[leaf]),node_path=node_path[::-1],rows=len(ix),
            fitted_rows=int((ix<2000000).sum()),unseen_projection_rows=int((ix>=2000000).sum()),
            lower=lo[leaf].tolist(),upper=hi[leaf].tolist(),file=bind(path),bytes=path.stat().st_size))
    assert sum(t['rows']for t in tiles)==10000000
    assert sum(t['fitted_rows']for t in tiles)==2000000
    assert sum(t['unseen_projection_rows']for t in tiles)==8000000
    # Independent tile reads preserve identity and coordinates under changed request order.
    witness=np.unique([0,len(tiles)//2,len(tiles)-1])
    single={int(i):np.fromfile(tiles[i]['file']['path'],dtype=dtype)for i in witness}
    reverse={int(i):np.fromfile(tiles[i]['file']['path'],dtype=dtype)for i in witness[::-1]}
    for leaf in single:assert single[leaf].tobytes()==reverse[leaf].tobytes()
    manifest=dict(status='complete',schema='openalex-fixed-hierarchy-source-tiles-v1',rows=10000000,tiles=tiles,
        record_bytes=40,byte_order='little',fields=[dict(name='stable_id',offset=0,type='int64'),
            dict(name='parent_xy',offset=8,type='float64[2]'),dict(name='child_xy',offset=24,type='float64[2]')],
        identity_space='Canonical OpenAlex dataset stable IDs, as bound by the public role manifest; not implicit row offsets.',
        parent_fit=bind(pf),child_fit=bind(cf),parent_partition=parent_fit['partition'],child_partition=child_fit['partition'],
        source_ids=id_bindings,reference_ids_set_sha256=identity_hash,role_order_before_tiling=['train_2m','proj_8m'],
        parent_projection=parent_bindings,child_projection=child_bindings,projection_child_owners=owner_binding,
        scores=score_bindings,display_policies=policies,source_offsets_preserved_float64=True,exact_binary_roundtrip_all_10000000=True,all_child_and_parent_owners_replayed=True,
        area_partition_replayed=True,independent_tile_read_witnesses=witness.tolist(),
        interpretation='Experimental two-level cached layouts. Parent and child coordinates represent separate zoom levels; every child stays inside its original parent. The10M evaluation panel mixes2M fitted and8M unseen references.',
        protected_roles_opened=False,registration=bind(rp),source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now())
    write(out/'manifest.json',manifest)
    write(ROOT/'reports/hierarchy-source-export-v1.json',dict(status='passed',manifest=bind(out/'manifest.json'),
        rows=10000000,leaves=len(tiles),all_policy_compositions_replayed=True,bytes=sum(t['bytes']for t in tiles),all_points_replayed=True,
        source=bind(Path(__file__)),registration=bind(rp),completed_utc=now()))
    print('TEN MILLION POINT HIERARCHY EXPORTED',len(tiles),time.monotonic()-start,flush=True)


if __name__=='__main__':run()
