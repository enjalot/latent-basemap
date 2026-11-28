"""Stable cell ranges and tile-ordered, unique-ID coordinate exports."""
from __future__ import annotations
import sys
import time
import numpy as np
from .common import *
from .project import coordinates,parent_path,parent_key
from .score import load_ids
from .tiles import grid_from_training,numpy_owner
from experiments.benchmark_20261019.truth import array_sha256

def prepare(dataset,n,dimension=2):
    n,dimension=int(n),int(dimension);start=time.monotonic()
    pp=parent_path(dataset,n,dimension);parent=read(pp);assert parent['status']=='complete'
    out=ROOT/'tiles'/parent_key(dataset,n,dimension);assert not out.exists();out.mkdir(parents=True)
    grid=parent.get('grid') or grid_from_training(coordinates(parent,'train_2m'))
    roles={}
    for role,rec in parent['inference_roles'].items():
        count=rec['rows'];base=coordinates(parent,role);ids=load_ids(dataset,role)[:count]
        assert len(base)==count and len(np.unique(ids))==count
        root=out/role;root.mkdir();levels={};coarse=None
        for level in (2,3):
            owner=numpy_owner(base,grid,level)
            assert owner.min()>np.iinfo(np.int32).min and owner.max()<np.iinfo(np.int32).max
            owner=owner.astype(np.int32)
            if coarse is not None:np.testing.assert_array_equal(np.floor_divide(owner,2),coarse)
            else:coarse=owner
            keys=tuple([np.arange(count,dtype=np.int64)]+[owner[:,j] for j in range(dimension-1,-1,-1)])
            order=np.lexsort(keys).astype(np.int32)
            np.testing.assert_array_equal(np.sort(order),np.arange(count,dtype=np.int32))
            op=root/f'z{level}.owner.i32.npy';ip=root/f'z{level}.row-order.i32.npy';sp=root/f'z{level}.stable-ids.npy'
            np.save(op,owner,allow_pickle=False);np.save(ip,order,allow_pickle=False);np.save(sp,ids[order],allow_pickle=False)
            sorted_owner=owner[order];changes=np.flatnonzero(np.any(sorted_owner[1:]!=sorted_owner[:-1],axis=1))+1
            boundaries=np.r_[0,changes,count];width=grid['root_width']/(2**level);tiles=[]
            for a,b in zip(boundaries[:-1],boundaries[1:]):
                cell=sorted_owner[a];lo=np.asarray(grid['origin'])+cell*width
                tiles.append(dict(owner=cell.tolist(),start=int(a),stop=int(b),rows=int(b-a),
                    lower=lo.tolist(),upper=(lo+width).tolist(),parent=np.floor_divide(cell,2).tolist()))
            levels[str(level)]=dict(owner_array=bind(op),row_order=bind(ip),stable_ids=bind(sp),tiles=tiles,
                exported_id_count=count,unique_exported_ids=count,missing_or_duplicate_ids=0)
        roles[role]=dict(rows=count,original_coordinate=rec['coordinates'],original_ids=rec['stable_ids_prefix_of'],
            ordered_original_ID_prefix_sha256=array_sha256(np.asarray(ids)),levels=levels)
    write(out/'manifest.json',dict(status='complete',schema='immutable-dyadic-tile-manifest-v1',parent=bind(pp),grid=grid,
        roles=roles,ancestry_all_rows_verified=True,precision='integer owners and FP32 world-coordinate exports',
        half_open_faces=True,ghost_export_copies=0,cell_order='lexicographic owner, then original role row',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('tile manifest complete',dataset,n,dimension)

def export(key,dataset):
    start=time.monotonic();fp=ROOT/'fits'/key/'fit_receipt.json';fit=read(fp)
    n,d=fit['binding']['train_rows'],fit['binding']['dimension']
    manifest_path=ROOT/'tiles'/parent_key(dataset,n,d)/'manifest.json';manifest=read(manifest_path)
    assert manifest['status']=='complete'
    out=ROOT/'exports'/key;assert not out.exists();out.mkdir(parents=True)
    records={}
    for role,r in manifest['roles'].items():
        records[role]={}
        for level in (2,3):
            info=r['levels'][str(level)];order=np.load(info['row_order']['path'],mmap_mode='r')
            assert bind(info['row_order']['path'])==info['row_order']
            coord=coordinates(fit,role,0 if 'coordinates' in fit['inference_roles'][role] else level)
            assert len(coord)==r['rows'];p=out/f'{role}.z{level}.cell-ordered.f32.npy'
            output=np.lib.format.open_memmap(p,mode='w+',dtype='<f4',shape=coord.shape)
            owners=np.load(info['owner_array']['path'],mmap_mode='r')
            violations=0
            for start_row in range(0,len(order),262144):
                selected=order[start_row:start_row+262144]
                output[start_row:start_row+len(selected)]=coord[selected]
                got=numpy_owner(output[start_row:start_row+len(selected)],manifest['grid'],level)
                violations+=int(np.any(got!=owners[selected],axis=1).sum())
            output.flush();assert violations==0
            reload=np.load(p,mmap_mode='r');sample=np.linspace(0,len(order)-1,8192,dtype=np.int64)
            np.testing.assert_array_equal(reload[sample],coord[order[sample]])
            records[role][str(level)]=dict(coordinates=bind(p),stable_ids=info['stable_ids'],
                row_count=len(order),ownership_violations=0,export_reload_witness_rows=len(sample))
    write(out/'manifest.json',dict(status='complete',fit=bind(fp),tiles=bind(manifest_path),roles=records,
        one_output_per_ID_per_level=True,zero_ghost_duplicates=True,no_missing_or_duplicate_exported_IDs=True,
        same_tile_row_ranges_for_candidate_control_parent=True,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('tile export complete',key)

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare(*sys.argv[2:])
    elif sys.argv[1]=='export':export(*sys.argv[2:])
    else:raise SystemExit('prepare|export required')
