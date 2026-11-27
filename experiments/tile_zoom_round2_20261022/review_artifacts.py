"""Independent CPU reconstruction of fitted coordinates and exported tile payloads."""
from .common import *
from .project import coordinates,parent_path
from .score import load_ids
from experiments.benchmark_20261019.truth import array_sha256
import numpy as np
import sys


def training(key):
    p=ROOT/'fits'/key/'training.json';t=read(p);assert t['status']=='complete'
    for name in ('coordinates','model','parent','geometry','edges'):assert bind(t[name]['path'])==t[name]
    parent=read(t['parent']['path']);base=coordinates(parent,'train_2m');delta=np.load(t['model']['path'],mmap_mode='r')
    result=np.load(t['coordinates']['path'],mmap_mode='r');g=read(t['geometry']['path']);grid=g['grid'];level=g['level']
    assert base.shape==delta.shape==result.shape==(t['n'],t['dimension'])
    assert t['trainable_parameters']==t['n']*t['dimension']
    assert t['positive_pairs']==t['actual_updates']*1638 and t['negative_pairs']==t['actual_updates']*14746
    split=set((x['level'],*x['cell']) for x in g['tree']['splits']) if g['tree'] else set()
    total=0;max_abs=0.;max_ulps=0.
    for first in range(0,len(base),65536):
        b=np.asarray(base[first:first+65536]);a=np.asarray(delta[first:first+65536]);wanted=np.asarray(result[first:first+65536])
        depths=np.full(len(b),3 if g['tree'] else level,np.int64);cells=np.empty(b.shape,np.int64)
        for z in range(int(depths.min()),7):
            take=np.flatnonzero(depths==z)
            if not len(take):continue
            w=grid['root_width']/2**z;offset=np.asarray(grid['origin'])/w
            c=np.floor(b[take].astype(np.float64)/w).astype(np.int64)-offset.astype(np.int64);cells[take]=c
            if g['tree'] and z<6:
                yes=np.array([(z,*v) in split for v in c]);depths[take[yes]]+=1
        width=grid['root_width']/np.exp2(depths.astype(np.float64));lo=(np.asarray(grid['origin'])+cells*width[:,None]).astype(np.float32)
        hi=(np.asarray(grid['origin'])+(cells+1)*width[:,None]).astype(np.float32);upper=np.nextafter(hi,lo).astype(np.float64)
        bb=b.astype(np.float64);v=np.tanh(a.astype(np.float64));low=lo.astype(np.float64)
        positive=np.where(v<.5,bb+v*(upper-bb),upper+(1-v)*(bb-upper))
        negative=np.where(v>-.5,bb+v*(bb-low),low+(1+v)*(bb-low))
        recovered=np.where(v>=0,positive,negative).astype(np.float32)
        error=np.abs(recovered.astype(np.float64)-wanted.astype(np.float64))
        spacing=np.spacing(np.maximum(np.abs(recovered),np.abs(wanted))).astype(np.float64)
        ulps=error/spacing;assert np.all(ulps<=2)
        assert np.all((wanted>=lo)&(wanted<hi)) and np.isfinite(wanted).all()
        max_abs=max(max_abs,float(error.max()));max_ulps=max(max_ulps,float(ulps.max()));total+=len(b)
    write(p.with_name('training_review.json'),dict(status='passed',training=bind(p),rows=total,
        independent_numpy_fp64_decoder=True,max_coordinate_absolute_difference=max_abs,max_float32_ulp_difference=max_ulps,
        allowed_ulps=2,all_training_owners_checked=True,parameter_and_pair_counts_checked=True,completed_utc=now()))
    print('Training review passed',key,max_ulps,flush=True)


def export(key):
    p=ROOT/'tile-exports'/key/'manifest.json';m=read(p);assert m['status']=='complete';fit=read(m['fit']['path'])
    assert bind(m['fit']['path'])==m['fit'];n=fit['binding']['train_rows'];ds=fit['binding']['dataset'];d=fit['binding']['dimension'];z=m['level']
    parent=read(parent_path(ds,n,d));allids=[];total=0;split=set()
    if m['geometry']:
        assert bind(m['geometry']['path'])==m['geometry'];g=read(m['geometry']['path'])
        if g['tree']:split={(x['level'],*x['cell']) for x in g['tree']['splits']}
    for role,r in m['roles'].items():
        for name in ('row_order','stable_ids_prefix_of','original_world_coordinates','local_offsets','face_mask'):assert bind(r[name]['path'])==r[name]
        order=np.load(r['row_order']['path'],mmap_mode='r');offset=np.load(r['local_offsets']['path'],mmap_mode='r');mask=np.load(r['face_mask']['path'],mmap_mode='r')
        original=coordinates(fit,role,z);base=coordinates(parent,role)[:len(original)];ids=load_ids(ds,role)[:len(original)]
        assert r['rows']==len(order)==len(original)==len(offset)==len(mask)
        np.testing.assert_array_equal(np.sort(np.asarray(order,np.int64)),np.arange(len(order)))
        allids.append(np.asarray(ids)[order]);previous=0
        for cell in r['cells']:
            assert cell['start']==previous and cell['stop']>cell['start'];previous=cell['stop']
            depth=cell['level'];own=np.asarray(cell['owner'],np.int64);lo=np.asarray(cell['lower'],np.float64);hi=np.asarray(cell['upper'],np.float64)
            width=m['grid']['root_width']/2**depth
            np.testing.assert_array_equal(hi-lo,np.full(d,width));np.testing.assert_array_equal(own//2,cell['parent'])
            if split:
                assert (depth,*own) not in split
                for ancestor in range(3,depth):assert (ancestor,*(own//2**(depth-ancestor))) in split
            for first in range(cell['start'],cell['stop'],262144):
                stop=min(cell['stop'],first+262144);rows=order[first:stop];faces=((mask[first:stop,None]>>np.arange(d))&1)
                negative_zero=((mask[first:stop,None]>>np.arange(d,2*d))&1).astype(bool)
                recovered=(lo+faces*width+np.asarray(offset[first:stop],np.float64)).astype(np.float32);recovered[negative_zero]=np.float32(-0.)
                wanted=np.asarray(original[rows]);np.testing.assert_array_equal(recovered.view(np.uint32),wanted.view(np.uint32))
                assert np.all((recovered>=lo)&(recovered<hi)) and np.all((base[rows]>=lo)&(base[rows]<hi))
                total+=len(rows)
        assert previous==len(order)
    sorted_ids=np.sort(np.concatenate(allids).astype(np.int64));assert np.all(np.diff(sorted_ids)>0)
    assert len(sorted_ids)==total==m['total_rows']==m['unique_stable_ids']
    assert array_sha256(sorted_ids)==m['stable_ID_set_sha256']
    write(p.with_name('review.json'),dict(status='passed',manifest=bind(p),all_rows=total,unique_IDs=total,
        independent_per_cell_reload_and_uint32_reconstruction=True,all_original_parent_owner_bounds_checked=True,
        all_hierarchy_ancestry_checked=True,all_source_array_hashes_checked=True,completed_utc=now()))
    print('Export review passed',key,total,flush=True)

if __name__=='__main__':globals()[sys.argv[1]](sys.argv[2])
