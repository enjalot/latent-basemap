"""Compact immutable tile index and lossless face-relative coordinate payloads."""
from .common import *
from .project import coordinates,parent_path
from .score import load_ids
from .geometry import Geometry
from .tiles import grid_from_training
from experiments.benchmark_20261019.truth import array_sha256
import numpy as np
import sys
import time


def run(key):
    start=time.monotonic();fp=ROOT/'fits'/key/'fit_receipt.json';fit=read(fp);binding=fit['binding']
    ds=binding['dataset'];n=binding['train_rows'];d=binding['dimension'];parent=read(parent_path(ds,n,d))
    z=int(next(k for k in fit['inference_roles']['train_2m']['levels'] if k!='0'))
    grid=fit['grid'];tree=read(fit['geometry']['path'])['tree'] if fit.get('geometry') else None;geo=Geometry(grid,z,tree)
    roles=('train_2m','proj_8m') if n==2000000 else ('train_2m','ref_heldout')
    out=ROOT/'tile-exports'/key;assert not out.exists();out.mkdir(parents=True)
    records={};all_ids=[];all_owners=[];all_rows=0
    for role in roles:
        count=fit['inference_roles'][role]['rows'];base=coordinates(parent,role)[:count];value=coordinates(fit,role,z)
        ids=load_ids(ds,role)[:count];all_ids.append(np.asarray(ids));owner,_,_=geo.route(base)
        order=np.lexsort(tuple([ids]+[owner[:,j] for j in range(d,-1,-1)]));sorted_owner=owner[order]
        cuts=np.r_[0,np.flatnonzero(np.any(sorted_owner[1:]!=sorted_owner[:-1],axis=1))+1,count]
        op=out/f'{role}.row-order.u32.npy';np.save(op,order.astype(np.uint32),allow_pickle=False)
        lp=out/f'{role}.face-offset.f32.npy';mp=out/f'{role}.face-mask.u8.npy'
        offsets=np.lib.format.open_memmap(lp,mode='w+',dtype='<f4',shape=(count,d))
        masks=np.lib.format.open_memmap(mp,mode='w+',dtype='u1',shape=(count,))
        for first in range(0,count,262144):
            stop=min(count,first+262144);own=sorted_owner[first:stop];width=grid['root_width']/np.exp2(own[:,0].astype(np.float64))
            lo=np.asarray(grid['origin'])+own[:,1:]*width[:,None];v=np.asarray(value[order[first:stop]],np.float64)
            face=v>=lo+width[:,None]/2;anchor=lo+face*width[:,None];offset=(v-anchor).astype(np.float32)
            np.testing.assert_array_equal(offset.astype(np.float64),v-anchor)
            mask=np.sum(face.astype(np.uint8)*(1<<np.arange(d,dtype=np.uint8)),axis=1,dtype=np.uint8)
            negative_zero=(v==0)&np.signbit(v);mask|=np.sum(negative_zero.astype(np.uint8)*(1<<np.arange(d,2*d,dtype=np.uint8)),axis=1,dtype=np.uint8)
            offsets[first:stop]=offset;masks[first:stop]=mask
        offsets.flush();masks.flush();oo=np.load(lp,mmap_mode='r');mm=np.load(mp,mmap_mode='r');order_disk=np.load(op,mmap_mode='r')
        np.testing.assert_array_equal(order,order_disk)
        assert len(np.unique(order_disk))==count and order_disk.max()<count
        for first in range(0,count,262144):
            stop=min(count,first+262144);own=sorted_owner[first:stop];width=grid['root_width']/np.exp2(own[:,0].astype(np.float64))
            lo=np.asarray(grid['origin'])+own[:,1:]*width[:,None]
            face=(mm[first:stop,None]&(1<<np.arange(d)))!=0
            negative_zero=(mm[first:stop,None]&(1<<np.arange(d,2*d)))!=0
            recovered=(lo+face*width[:,None]+oo[first:stop].astype(np.float64)).astype(np.float32)
            recovered[negative_zero]=np.float32(-0.)
            wanted=np.asarray(value[order_disk[first:stop]])
            np.testing.assert_array_equal(recovered.view(np.uint32),wanted.view(np.uint32))
            route,_,_=geo.route(recovered);np.testing.assert_array_equal(route,own)
        cells=[]
        for first,stop in zip(cuts[:-1],cuts[1:]):
            own=sorted_owner[first];depth=int(own[0]);cell=own[1:];width=grid['root_width']/2**depth
            lo=np.asarray(grid['origin'])+cell*width
            cells.append(dict(level=depth,owner=cell.tolist(),parent=(cell//2).tolist(),parent_level=depth-1,
                start=int(first),stop=int(stop),rows=int(stop-first),lower=lo.tolist(),upper=(lo+width).tolist()))
        # Leaf ancestry follows the immutable overview grid for every record.
        ancestor=owner[:,1:]//(2**(owner[:,0]-3))[:,None]
        from .tiles import numpy_owner
        np.testing.assert_array_equal(ancestor,numpy_owner(base,grid,3))
        records[role]=dict(rows=count,row_order=bind(op),stable_ids_prefix_of=fit['inference_roles'][role]['stable_ids_prefix_of'],
            original_world_coordinates=fit['inference_roles'][role]['levels'][str(z)],local_offsets=bind(lp),face_mask=bind(mp),
            cells=cells,all_row_uint32_bitwise_reconstruction=True,all_row_containment_and_level3_ancestry=True)
        all_rows+=count
    ordered=np.sort(np.concatenate(all_ids).astype(np.int64));assert len(ordered)==all_rows and np.all(np.diff(ordered)>0)
    identity=array_sha256(ordered);mixed=None
    if n==2000000:
        sp=ROOT/'scores'/key/f'z{z}'/'mixed-10000000/summary.json';s=read(sp)
        assert identity==s['identity']['reference_ids_set_sha256'] and all_rows==10000000;mixed=bind(sp)
    write(out/'manifest.json',dict(status='complete',model=key,fit=bind(fp),grid=grid,geometry=fit.get('geometry'),level=z,
        roles=records,total_rows=all_rows,unique_stable_ids=all_rows,stable_ID_set_sha256=identity,mixed_10m_score=mixed,
        coordinates_independent_of_viewport=True,ghost_export_duplicates=0,all_rows_reloaded=True,
        coordinate_contract=dict(row_order='original role row per tile-sorted slot; look up stable ID in bound original role IDs',
            offset_units='world units',mask='low d bits choose upper face; next d bits preserve negative zero',
            reconstruction='FP32(FP64(lower+face*width)+FP64(offset)); apply stored negative-zero bits',
            overview='original frozen parent coordinates; detail leaves partition exactly the same identities'),
        source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Tile export complete',key,all_rows,flush=True)

if __name__=='__main__':run(sys.argv[1])
