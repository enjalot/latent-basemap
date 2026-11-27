"""Export three exact coordinate views of the same frozen 8M tile ownership."""
from .common import *
from .scale_geometry import Rectangles
import numpy as np
import copy
import time


def run():
    start = time.monotonic()
    rp = ROOT/'registrations/joint-8m-export-v1.json'
    reg = read(rp)
    for key in ('selected_fit', 'raw_fit', 'selected_score', 'raw_score'):
        assert bind(reg[key]['path']) == reg[key]
    selected, raw = [read(reg[key]['path']) for key in ('selected_fit', 'raw_fit')]
    for score_key,fit_key in [('selected_score','selected_fit'), ('raw_score','raw_fit')]:
        assert read(reg[score_key]['path'])['identity']['fit'] == reg[fit_key]
    assert selected['partition'] == raw['partition']
    assert selected['reference_count'] == raw['reference_count'] == 8000000
    assert selected['all_evaluated_queries_fitted'] and raw['all_evaluated_queries_fitted']
    p = read(selected['partition']['path'])
    assert bind(selected['partition']['path']) == selected['partition']
    original = read(p['original_partition']['path'])
    assert bind(p['original_partition']['path']) == p['original_partition']
    bindings = dict(independent_xy=p['initial'], joint250_xy=raw['coordinates'], selected_xy=selected['coordinates'])
    for binding in list(bindings.values())+[p['owner'], p['ids'], original['ancestor']]:
        assert bind(binding['path']) == binding
    views = {key:np.load(value['path'], mmap_mode='r') for key,value in bindings.items()}
    ids = np.load(p['ids']['path'], mmap_mode='r')
    owner = np.load(p['owner']['path'], mmap_mode='r')
    ancestor = np.load(original['ancestor']['path'])
    assert len(np.unique(ancestor)) == 256
    n = p['reference_count']
    assert p['reference_role'] == 'proj_8m' and len(ids) == n+4096
    assert bind(p['source_roles']['proj_8m']['ids']['path']) == p['source_roles']['proj_8m']['ids']
    reference_ids = np.load(p['source_roles']['proj_8m']['ids']['path'], mmap_mode='r')
    np.testing.assert_array_equal(ids[:n], reference_ids)
    geo = Rectangles(p)
    for first in range(0, n, 65536):
        last = min(first+65536, n)
        for xy in views.values():
            routing, lower, upper = geo.route(xy[first:last])
            assert not routing[:,0].any()
            np.testing.assert_array_equal(routing[:,1], owner[first:last])
            assert np.isfinite(xy[first:last]).all()
            assert ((xy[first:last] >= lower) & (xy[first:last] <= upper)).all()
    dtype = np.dtype([('stable_id','<i8'), ('independent_xy','<f8',(2,)),
        ('joint250_xy','<f8',(2,)), ('selected_xy','<f8',(2,))])
    assert dtype.itemsize == 56
    out = ROOT/'delivery/joint-8m-tiles-v1'
    assert not out.exists()
    out.mkdir();(out/'tiles').mkdir()
    order = np.argsort(owner[:n], kind='stable')
    counts = np.bincount(owner[:n], minlength=p['realized_leaves'])
    lower, upper = np.load(p['lower']['path']), np.load(p['upper']['path'])
    cursor = 0;tiles = []
    for cell,count in enumerate(counts):
        rows = order[cursor:cursor+count];cursor += count
        record = np.empty(count, dtype=dtype)
        record['stable_id'] = ids[rows]
        for key,xy in views.items(): record[key] = xy[rows]
        path = out/'tiles'/f'{cell:04d}.bin'
        record.tofile(path)
        replay = np.fromfile(path, dtype=dtype)
        assert len(replay) == count
        for key in dtype.names: np.testing.assert_array_equal(replay[key], record[key])
        tiles.append(dict(tile=cell, ancestor=int(ancestor[cell]), points=int(count),
            lower=lower[cell].tolist(), upper=upper[cell].tolist(),
            file=str(path.relative_to(out)), bytes=path.stat().st_size, sha256=sha(path)))
    assert cursor == n and sum(v['bytes'] for v in tiles) == 56*n
    nodes = copy.deepcopy(p['geometry']['nodes'])
    for node in reversed(nodes):
        node['population'] = int(counts[node['leaf_owner']]) if node['leaf_owner'] is not None else sum(nodes[i]['population'] for i in node['children'])
    manifest = dict(status='complete', schema='openalex-fixed-tile-coordinate-views-v1',
        references=n, query_rows_exported=0, query_rows_participating_in_joint_fits=4096,
        condition='Joint layouts fit every exported reference and 4096 development queries together. The independent view uses frozen 2M support. These are different evaluation conditions.',
        point_record_bytes=56, byte_order='little', fields=[dict(name=k,offset=dtype.fields[k][1],dtype=str(dtype.fields[k][0])) for k in dtype.names],
        tiles=tiles, geometry=dict(p['geometry'],nodes=nodes),
        coordinate_views=bindings, selected_fit=reg['selected_fit'], raw_fit=reg['raw_fit'],
        selected_score=reg['selected_score'], raw_score=reg['raw_score'],
        partition=selected['partition'], original_partition=p['original_partition'],
        stable_ids=p['ids'], source_reference_ids=p['source_roles']['proj_8m']['ids'],
        all_exported_coordinates_replayed_bitwise=True, all_views_preserve_512_owners=True,
        all_256_ancestors_preserved=True, no_float32_rounding=True,
        total_point_bytes=56*n, source=bind(Path(__file__)), registration=bind(rp),
        elapsed_seconds=time.monotonic()-start, completed_utc=now())
    write(out/'manifest.json', manifest)
    (out/'README.md').write_text(f'''# OpenAlex: 8M points in 512 fixed tiles

This bundle contains the same eight million reference IDs in three coordinate views:

- `independent_xy`: source offsets inserted into the frozen 2M hierarchy.
- `joint250_xy`: the 250-update joint layout.
- `selected_xy`: `{selected['name']}`.

Every point stays in the same tile and original ancestor across all three views.
Each tile can be fetched independently; coordinates can be switched or interpolated
within that rectangle. The manifest includes bounds, ancestor IDs, point counts,
geometry, SHA-256 hashes and links to the fit and score receipts.

The joint fits include all eight million references and 4,096 development queries.
Those query rows are excluded from this export. Joint retrieval scores must be
kept separate from independently inserted-point scores.

Each binary file contains packed little-endian records of 56 bytes: signed int64
stable ID at byte 0, then three pairs of float64 coordinates at bytes 8, 24 and 40.
Float64 preserves the evaluated coordinates. Keep IDs as integers, including
BigInt when reading them in JavaScript.

```python
import json
from pathlib import Path
import numpy as np

root = Path(__file__).parent
manifest = json.loads((root / "manifest.json").read_text())
dtype = np.dtype([
    ("stable_id", "<i8"),
    ("independent_xy", "<f8", (2,)),
    ("joint250_xy", "<f8", (2,)),
    ("selected_xy", "<f8", (2,)),
])
tile = manifest["tiles"][0]
points = np.fromfile(root / tile["file"], dtype=dtype)
```

All exported rows passed containment, owner identity and binary round-trip checks.
The point payload totals 448 MB; tile metadata is additional.
''')
    print('JOINT TILE EXPORT COMPLETE', n, len(tiles), time.monotonic()-start, flush=True)


if __name__ == '__main__':
    run()
