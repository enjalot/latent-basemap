"""Exact tile bundle for fitted references and separate independent query layers."""
from .common import *
from .scale_geometry import Rectangles
import numpy as np
import copy
import time


def run():
    start=time.monotonic();rp=ROOT/'registrations/reference-8m-export-v1.json';reg=read(rp)
    for b in [reg['fit']]+list(reg['scores'].values())+list(reg['placements'].values()):assert bind(b['path'])==b
    fit=read(reg['fit']['path']);assert not fit['all_evaluated_queries_fitted'] and not fit['query_interactions']
    p=read(fit['partition']['path']);assert bind(fit['partition']['path'])==fit['partition']
    for b in [fit['coordinates'],p['owner'],p['ids'],p['original_partition']]:assert bind(b['path'])==b
    original=read(p['original_partition']['path']);assert bind(original['ancestor']['path'])==original['ancestor']
    ancestor=np.load(original['ancestor']['path']);assert len(np.unique(ancestor))==256
    n=fit['reference_count'];assert n==8000000;world=np.load(fit['coordinates']['path'],mmap_mode='r');ids=np.load(p['ids']['path']);owner=np.load(p['owner']['path'])
    assert len(world)==n and len(ids)==len(owner)==n+4096
    refids=p['source_roles']['proj_8m']['ids'];assert bind(refids['path'])==refids;np.testing.assert_array_equal(ids[:n],np.load(refids['path']))
    geo=Rectangles(p)
    for first in range(0,n,65536):
        stop=min(first+65536,n);routing,lo,hi=geo.route(world[first:stop]);assert not routing[:,0].any();np.testing.assert_array_equal(routing[:,1],owner[first:stop])
        assert np.isfinite(world[first:stop]).all() and ((world[first:stop]>=lo)&(world[first:stop]<=hi)).all()
    out=ROOT/'delivery/reference-8m-tiles-v1';assert not out.exists();out.mkdir();(out/'tiles').mkdir()
    dtype=np.dtype([('stable_id','<i8'),('xy','<f8',(2,))]);assert dtype.itemsize==24
    order=np.argsort(owner[:n],kind='stable');counts=np.bincount(owner[:n],minlength=p['realized_leaves']);lower=np.load(p['lower']['path']);upper=np.load(p['upper']['path']);tiles=[];cursor=0
    for cell,count in enumerate(counts):
        rows=order[cursor:cursor+count];cursor+=count;records=np.empty(count,dtype=dtype);records['stable_id']=ids[rows];records['xy']=world[rows]
        path=out/'tiles'/f'{cell:04d}.bin';records.tofile(path);replay=np.fromfile(path,dtype=dtype)
        for key in dtype.names:np.testing.assert_array_equal(records[key],replay[key])
        tiles.append(dict(tile=cell,ancestor=int(ancestor[cell]),points=int(count),lower=lower[cell].tolist(),upper=upper[cell].tolist(),file=str(path.relative_to(out)),bytes=path.stat().st_size,sha256=sha(path)))
    assert cursor==n and sum(v['bytes'] for v in tiles)==192000000
    qdtype=np.dtype([('stable_id','<i8'),('tile','<i4'),('reserved','<u4'),('source_xy','<f8',(2,)),('loss_xy','<f8',(2,)),('geometry_xy','<f8',(2,))]);assert qdtype.itemsize==64
    queries=np.zeros(4096,dtype=qdtype);queries['stable_id']=ids[n:];queries['tile']=owner[n:]
    for key,binding in reg['placements'].items():
        receipt=read(binding['path']);assert receipt['fit']==reg['fit'] and receipt['bitwise_independent_requests'];b=receipt['coordinates'];assert bind(b['path'])==b
        value=np.load(b['path']);routing,lo,hi=geo.route(value);assert not routing[:,0].any();np.testing.assert_array_equal(routing[:,1],owner[n:]);queries[key]=value
        assert read(reg['scores'][key]['path'])['identity']['fit']==reg['fit']
    qp=out/'dev_queries.bin';queries.tofile(qp);replay=np.fromfile(qp,dtype=qdtype)
    for key in qdtype.names:np.testing.assert_array_equal(queries[key],replay[key])
    nodes=copy.deepcopy(p['geometry']['nodes'])
    for node in reversed(nodes):node['population']=int(counts[node['leaf_owner']]) if node['leaf_owner'] is not None else sum(nodes[i]['population'] for i in node['children'])
    write(out/'manifest.json',dict(status='complete',schema='openalex-reference-fit-tiles-v1',references=n,queries=4096,tiles=tiles,
        condition='Every reference is fitted; every query is excluded from reference fitting and inserted independently. Exposed development data, not protected-test confirmation.',
        reference_point_record_bytes=24,reference_fields=[dict(name=k,offset=dtype.fields[k][1],dtype=str(dtype.fields[k][0])) for k in dtype.names],
        query_record_bytes=64,query_fields=[dict(name=k,offset=qdtype.fields[k][1],dtype=str(qdtype.fields[k][0])) for k in qdtype.names],
        query_file=dict(file=qp.name,bytes=qp.stat().st_size,sha256=sha(qp)),byte_order='little',total_point_bytes=192000000+qp.stat().st_size,
        geometry=dict(p['geometry'],nodes=nodes),fit=reg['fit'],scores=reg['scores'],placements=reg['placements'],partition=fit['partition'],
        source_reference_ids=refids,all_references_and_queries_preserve_512_owners=True,all_256_ancestors_preserved=True,
        all_exported_coordinates_replayed_bitwise=True,all_ids_replayed=True,no_float32_rounding=True,registration=bind(rp),source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    (out/'README.md').write_text('''# OpenAlex: fitted references and independent queries

The 512 tile files contain eight million fitted reference points. All 4,096
development queries were excluded from affinities, repulsion, centering and
density scaling during the 250-update reference fit. The separate query file
contains three independent insertion views: source offsets, query occupancy,
and the finite geometric search. The last scores 26.445% recall@15.

All views preserve the same original tile and ancestor IDs. The query layer
is exposed development data; it is not a protected-test confirmation.

Reference files use packed little-endian 24-byte records: int64 stable ID at
byte 0 and two float64 coordinates at byte 8. `dev_queries.bin` uses 64-byte
records: int64 ID at 0, int32 tile at 8, reserved uint32 at 12, then source,
loss and geometry float64 coordinate pairs at 16, 32 and 48. Stable IDs should
remain integers, including BigInt in JavaScript. All coordinates preserve
the evaluated FP64 values.

```python
import json
from pathlib import Path
import numpy as np

root = Path(__file__).parent
manifest = json.loads((root / 'manifest.json').read_text())
references = np.fromfile(root / manifest['tiles'][0]['file'],
    dtype=[('stable_id', '<i8'), ('xy', '<f8', (2,))])
queries = np.fromfile(root / manifest['query_file']['file'], dtype=[
    ('stable_id', '<i8'), ('tile', '<i4'), ('reserved', '<u4'),
    ('source_xy', '<f8', (2,)), ('loss_xy', '<f8', (2,)),
    ('geometry_xy', '<f8', (2,)),
])
```

The reference payload is 192 MB; the query layer is 262,144 bytes. The manifest
binds fits, scores, placements and source IDs, and records bounds, populations
and SHA-256 hashes for every file. All fields passed binary round-trip and
ownership checks.
''')
    print('REFERENCE TILES EXPORTED',time.monotonic()-start,flush=True)

if __name__=='__main__':run()
