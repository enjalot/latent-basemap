"""Lossless tile-local coordinates anchored to the nearest cell face.

A single normalized FP32 value can round to 1 at an upper face. Store a
signed FP32 offset and a bit for the chosen face instead. Dyadic cell bounds
make reconstruction exact for the exported FP32 coordinates; every row is
checked before accepting the artifact.
"""
import sys
import time
import numpy as np
from .common import *
from .tiles import numpy_owner

def run(key):
    start=time.monotonic();ep=ROOT/'exports'/key/'manifest.json';export=read(ep)
    assert export['status']=='complete' and bind(export['tiles']['path'])==export['tiles']
    tiles=read(export['tiles']['path']);grid=tiles['grid'];dimension=grid['dimensions']
    out=ROOT/'local-exports'/key;assert not out.exists();out.mkdir(parents=True)
    records={};rows=0
    for role,levels in export['roles'].items():
        records[role]={}
        for level,rec in levels.items():
            z=int(level);assert bind(rec['coordinates']['path'])==rec['coordinates']
            coords=np.load(rec['coordinates']['path'],mmap_mode='r');count=len(coords)
            tile=tiles['roles'][role]['levels'][level];owners=np.load(tile['owner_array']['path'],mmap_mode='r')
            order=np.load(tile['row_order']['path'],mmap_mode='r');width=grid['root_width']/2**z
            op=out/f'{role}.z{z}.face-offset.f32.npy';mp=out/f'{role}.z{z}.face-mask.u8.npy'
            offsets=np.lib.format.open_memmap(op,mode='w+',dtype='<f4',shape=coords.shape)
            masks=np.lib.format.open_memmap(mp,mode='w+',dtype='u1',shape=(count,))
            for first in range(0,count,262144):
                stop=min(count,first+262144);own=owners[order[first:stop]]
                lo=np.asarray(grid['origin'])+own.astype(np.float64)*width
                value=np.asarray(coords[first:stop],np.float64)
                face=value>=lo+width/2
                anchor=lo+face*width
                offset=(value-anchor).astype(np.float32)
                np.testing.assert_array_equal(offset.astype(np.float64),value-anchor)
                mask=np.sum(face.astype(np.uint8)*(1<<np.arange(dimension,dtype=np.uint8)),axis=1,dtype=np.uint8)
                offsets[first:stop]=offset;masks[first:stop]=mask
                recovered_face=(mask[:,None]&(1<<np.arange(dimension)))!=0
                recovered=(lo+recovered_face*width+offset.astype(np.float64)).astype(np.float32)
                np.testing.assert_array_equal(recovered,coords[first:stop])
                np.testing.assert_array_equal(numpy_owner(recovered,grid,z),own)
            offsets.flush();masks.flush();rows+=count
            # All rows are re-read, not only the in-memory values just written.
            oo=np.load(op,mmap_mode='r');mm=np.load(mp,mmap_mode='r')
            for first in range(0,count,262144):
                stop=min(count,first+262144);lo=np.asarray(grid['origin'])+owners[order[first:stop]].astype(np.float64)*width
                face=(mm[first:stop,None]&(1<<np.arange(dimension)))!=0
                recovered=(lo+face*width+oo[first:stop].astype(np.float64)).astype(np.float32)
                np.testing.assert_array_equal(recovered,coords[first:stop])
            records[role][level]=dict(offsets=bind(op),face_mask=bind(mp),stable_ids=rec['stable_ids'],
                world_coordinates=rec['coordinates'],rows=count,reload_bitwise_roundtrip_rows=count,
                containment_violations=0,viewport_bounds='cell lower and upper from immutable tile manifest; conservative closed bounds',
                parent_child_ID_replacement='unique IDs and owner ancestry proved for every row by bound tile manifest',
                pan_independence='each stable ID reads one stored coordinate; viewport membership cannot change it')
    write(out/'manifest.json',dict(status='complete',schema='lossless-face-anchored-tile-local-v1',export=bind(ep),tiles=export['tiles'],
        grid=grid,roles=records,total_row_levels_checked=rows,
        coordinate_contract=dict(offset_units='world units',face_mask='bit j = 1 means axis j uses upper face, else lower face',
            reconstruct='FP32(FP64(lower + face * cell_width) + FP64(offset))',
            conceptual_normalized_local='face + offset / cell_width, in [0,1); retain face and offset to avoid rounding to 1',
            ghost_copies=0),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('lossless local export complete',key,rows)

if __name__=='__main__':run(*sys.argv[1:])
