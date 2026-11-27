"""Export already-scored adaptive child maps without changing their coordinates."""
from .common import *
from .scale_geometry import Rectangles
import copy
import numpy as np
import time


def checked(binding):
    assert bind(binding['path']) == binding
    return Path(binding['path'])


def run():
    start = time.monotonic()
    rp = ROOT/'registrations/joint-adaptive-export-v1.json'
    reg = read(rp)
    parent = read(checked(reg['parent_fit']))
    pp = read(checked(parent['partition']))
    parent_owners = np.load(checked(pp['owner']))
    original = read(checked(pp['original_partition']))
    ancestors = np.load(checked(original['ancestor']))
    assert len(ancestors) == 512 and set(ancestors) == set(range(256))
    source_ids = np.load(checked(pp['source_roles']['proj_8m']['ids']))
    parent_geo = Rectangles(pp)
    folder = ROOT/'delivery/joint-8m-adaptive-v1'
    assert not folder.exists()
    folder.mkdir()
    dtype = np.dtype([('stable_id','<i8'),('xy','<f8',(2,))])
    assert dtype.itemsize == 24
    policies = []
    for arm, bindings in reg['policies'].items():
        fit = read(checked(bindings['fit']))
        score = read(checked(bindings['score']))
        assert fit['parent'] == reg['parent_fit'] and score['identity']['fit'] == bindings['fit']
        assert fit['all_evaluated_queries_fitted'] and score['all_evaluated_queries_fitted']
        assert fit['reference_count'] == 8000000 and fit['query_count'] == 4096
        assert fit['original_512_owners_preserved'] and fit['original_256_ancestors_preserved']
        p = read(checked(fit['partition']))
        coords = np.load(checked(fit['coordinates']), mmap_mode='r')
        owner = np.load(checked(p['owner']))
        parents = np.load(checked(p['parent_owner']))
        ids = np.load(checked(p['ids']))
        lower, upper = [np.load(checked(p[key])) for key in ['lower','upper']]
        n = fit['reference_count']
        np.testing.assert_array_equal(ids[:n], source_ids)
        np.testing.assert_array_equal(parents[owner], parent_owners)
        geo = Rectangles(p)
        for first in range(0, len(coords), 65536):
            stop = min(first+65536, len(coords))
            values = coords[first:stop]
            assert np.isfinite(values).all()
            route, lo, hi = geo.route(values)
            oldroute, oldlo, oldhi = parent_geo.route(values)
            assert not route[:,0].any() and not oldroute[:,0].any()
            np.testing.assert_array_equal(route[:,1], owner[first:stop])
            np.testing.assert_array_equal(oldroute[:,1], parent_owners[first:stop])
            assert ((values >= lo) & (values <= hi)).all()
            assert ((values >= oldlo) & (values <= oldhi)).all()
        counts = np.bincount(owner[:n], minlength=p['realized_leaves'])
        assert float(counts[owner[n:]].mean()) == fit['query_loaded_references']['mean']
        nodes = copy.deepcopy(p['geometry']['nodes'])
        for node in reversed(nodes):
            node['population'] = int(counts[node['leaf_owner']]) if node['leaf_owner'] is not None else sum(nodes[i]['population'] for i in node['children'])
        assert nodes[0]['population'] == n
        sub = folder/arm
        sub.mkdir()
        order = np.argsort(owner[:n], kind='stable')
        cursor = 0
        tiles = []
        for leaf, count in enumerate(counts):
            rows = order[cursor:cursor+count]
            cursor += count
            records = np.empty(count, dtype=dtype)
            records['stable_id'] = ids[rows]
            records['xy'] = coords[rows]
            path = sub/f'{leaf:04d}.bin'
            records.tofile(path)
            replay = np.fromfile(path, dtype=dtype)
            for field in dtype.names:
                np.testing.assert_array_equal(replay[field], records[field])
            tiles.append(dict(leaf=leaf,parent512=int(parents[leaf]),ancestor256=int(ancestors[parents[leaf]]),
                points=int(count),lower=lower[leaf].tolist(),upper=upper[leaf].tolist(),
                file=str(path.relative_to(folder)),bytes=path.stat().st_size,sha256=sha(path)))
        assert cursor == n and sum(tile['bytes'] for tile in tiles) == n*24
        policies.append(dict(name=arm,fit=bindings['fit'],score=bindings['score'],partition=fit['partition'],
            leaves=p['realized_leaves'],references=n,tiles=tiles,geometry=dict(p['geometry'],nodes=nodes),
            global_recall=score['global_recall'],query_loaded_references=fit['query_loaded_references'],
            source_loss_budget=fit['global_source_loss_budget'],reference_payload_bytes=n*24,
            parent_leaf_ids=list(map(int,parents)),all_ids_and_coordinate_fields_replayed_bitwise=True,
            all_reference_and_query_original_owners_replayed=True))
    assert [p['leaves'] for p in policies] == [617, 670]
    manifest = dict(status='complete',schema='openalex-joint-adaptive-tiles-v1',policies=policies,
        condition='Joint fitted development maps. All 4096 queries participated in fitting; only the 8M reference rows are exported.',
        parent_fit=reg['parent_fit'],parent_bundle=reg['parent_bundle'],readout=reg['readout'],
        byte_order='little',point_record_bytes=24,fields=[dict(name=k,offset=dtype.fields[k][1],dtype=str(dtype.fields[k][0])) for k in dtype.names],
        total_reference_payload_bytes=384000000,all_original_512_owners_preserved=True,
        all_original_256_ancestors_preserved=True,no_float32_rounding=True,no_new_fit_or_parameter_selection=True,
        source_reference_ids=pp['source_roles']['proj_8m']['ids'],registration=bind(rp),source=bind(Path(__file__)),
        elapsed_seconds=time.monotonic()-start,completed_utc=now())
    write(folder/'manifest.json',manifest)
    (folder/'README.md').write_text(f'''# Adaptive children of the 8M joint map

These are exact exports of the two previously scored source-budget policies.
They divide the primary map's 512 tiles into 617 or 670 leaves. Each leaf
records its original 512-tile parent and 256-tile ancestor. Points can change
coordinates inside their original parent, and cannot leave that parent.

| Policy | Leaves | Mean references loaded per query tile | Recall@15 | Recall@2000 |
|---|---:|---:|---:|---:|
| Primary parent | 512 | 17,523 | 28.794% | 61.834% |
| budget005pp | 617 | 15,735 (10.21% less) | 28.743% | 61.774% |
| budget01pp | 670 | 15,188 (13.33% less) | 28.722% | 61.683% |

The reductions describe reference point payload when loading a query's leaf;
they are not measured viewer latency. Compared with the parent, paired
recall@15 changes are -.050 pp [-.081,-.024] and -.072 pp [-.107,-.042].
Both reference and development-query positions participated in fitting.
Only the eight million reference points are exported. These are exploratory
development results; the policies were not selected on protected test data.

Each policy has its own independently loadable leaf files. Records are
packed little-endian, 24 bytes: stable int64 ID at byte 0 and two float64
coordinates at byte 8. Each policy's payload is 192 MB; both total 384 MB.
Stable IDs must stay integers (BigInt in JavaScript). Leaf identifiers are
policy-specific; use `parent512` and `ancestor256` for cross-policy navigation.

```python
import json
from pathlib import Path
import numpy as np

root = Path(__file__).parent
manifest = json.loads((root / 'manifest.json').read_text())
policy = manifest['policies'][0]
tile = policy['tiles'][0]
points = np.fromfile(root / tile['file'], dtype=[
    ('stable_id', '<i8'), ('xy', '<f8', (2,)),
])
```

The manifest binds scored coordinates, fits, source IDs, geometry and every
binary file. Every exported field was replayed exactly, and all fitted rows
were routed through both the adaptive tree and the original 512-owner tree.

See the [parent bundle](../joint-8m-tiles-v1/README.md),
[paired readout]({ROOT}/reports/round59-source-budget-8m-scale-comparison-v1.json),
[hierarchy figure](../joint-hierarchy-frontier-v1.png), and
[campaign report](../final-report.md).
''')
    print('ADAPTIVE JOINT EXPORT COMPLETE',time.monotonic()-start,flush=True)


if __name__ == '__main__':
    run()
