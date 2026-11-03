"""Joint reference/query source graphs inside previously frozen hierarchy leaves."""
from .common import *
from .prepare import setup
from .scale_place_v2 import context
from .scale_score_gpu import placed
import numpy as np
import time
import sys


def run(panel):
    torch = setup()
    start = time.monotonic()
    rp = ROOT/'registrations/round44-v1.json'
    reg = read(rp)
    assert panel in reg['panels']
    if panel == 'projection-8000000':
        assert read(ROOT/'registrations/round44-large-selection-v1.json')['launch_large']
    role, count = ('ref_heldout', 1000000) if panel == 'heldout-1000000' else ('proj_8m', 8000000)
    name = reg['graphs'][panel]
    manifest, fp, fit, original, geo, parent, base, tc, train_owner = context(reg['teacher'])
    refs, rbindings = placed(reg['teacher'], 'micro_source10', role, count)
    queries, qbindings = placed(reg['teacher'], 'micro_source10', 'dev_queries', 4096)
    initial = np.r_[refs, queries]
    routed = geo.route(initial)[0]
    assert (routed[:, 0] == 0).all()
    for ro, startrow, rows in [(role, 0, count), ('dev_queries', count, 4096)]:
        oldbase = np.load(parent['roles'][ro]['path'], mmap_mode='r')
        np.testing.assert_array_equal(routed[startrow:startrow+rows], geo.route(oldbase)[0])
    owner = routed[:, 1].astype(np.int32)
    counts = np.bincount(owner, minlength=original['realized_leaves'])
    assert counts.min() >= 16
    from experiments.tile_zoom_round2_20261022.sources import Source
    source = Source('openalex-denseon')
    ids = np.r_[source.arrays(role)[1], source.arrays('dev_queries')[1]].astype(np.int64)
    assert len(ids) == count+4096 and len(np.unique(ids)) == len(ids)
    vectors = np.empty((count+4096, 768), np.float32)
    role_bindings = {}
    for ro, startrow, rows in [(role, 0, count), ('dev_queries', count, 4096)]:
        physical, _, rowpath, idpath = source.arrays(ro)
        order = np.argsort(physical, kind='stable')
        for first in range(0, rows, 32768):
            take = order[first:first+32768]
            vectors[startrow+take] = source.vectors(ro, take, normalize=True)
        witness = np.unique([0, rows//2, rows-1])
        np.testing.assert_array_equal(vectors[startrow+witness], source.vectors(ro, witness, normalize=True))
        role_bindings[ro] = dict(rows=bind(rowpath), ids=bind(idpath))
    partition_folder = ROOT/'partitions'/name
    partition_folder.mkdir()
    for filename, value in [('owner.i32.npy', owner), ('initial.f64.npy', initial), ('stable_ids.i64.npy', ids)]:
        np.save(partition_folder/filename, value)
    pf = partition_folder/'partition.json'
    p = dict(status='complete', name=name, dimension=2, method='joint_fixed_hierarchy',
        realized_leaves=len(counts), point_count=count+4096, reference_count=count,
        original_partition=fit['partition'], original_teacher=bind(fp), geometry=original['geometry'],
        lower=original['lower'], upper=original['upper'], owner=bind(partition_folder/'owner.i32.npy'),
        initial=bind(partition_folder/'initial.f64.npy'), ids=bind(partition_folder/'stable_ids.i64.npy'),
        initial_coordinates=[*rbindings, *qbindings], source_roles=role_bindings, source_role_manifest=manifest['role_manifest'],
        panel=panel, reference_role=role, query_role='dev_queries', query_offset=count,
        occupancy_quantiles=np.quantile(counts, [0, .05, .5, .95, 1]).tolist(),
        frozen_owners_replayed_bitwise=True, geometry_unchanged=True,
        mode='Joint transductive reference/query relayout; not unseen insertion', protected_roles_opened=False,
        source=bind(Path(__file__)), registration=bind(rp), completed_utc=now())
    write(pf, p)
    out = ROOT/'data/local-graphs'/name
    out.mkdir(parents=True)
    files, witnesses, tie_rows = [], [], 0
    for cell in range(len(counts)):
        rows = np.flatnonzero(owner == cell)
        rows = rows[np.argsort(ids[rows], kind='stable')]
        local = np.asarray(vectors[rows])
        n, k = len(rows), min(90, len(rows)-1)
        tx = torch.from_numpy(local).cuda()
        indices = np.empty((n, k+1), np.int32)
        distances = np.zeros((n, k+1), np.float32)
        indices[:, 0] = np.arange(n)
        for first in range(0, n, 512):
            last = min(first+512, n)
            with torch.inference_mode():
                sim = tx[first:last]@tx.T
                sim[torch.arange(last-first, device='cuda'), torch.arange(first, last, device='cuda')] = -torch.inf
                nk = min(k+1, n)
                _, ix = sim.topk(nk, dim=1, sorted=False)
                ix = ix.sort(dim=1, stable=True).values
                vals = sim.gather(1, ix)
                order = vals.sort(dim=1, descending=True, stable=True).indices
                ix, vals = ix.gather(1, order), vals.gather(1, order)
                tied = vals[:, k-1] == vals[:, k] if nk > k else torch.zeros(last-first, device='cuda', dtype=torch.bool)
                for r in torch.nonzero(tied).flatten().tolist():
                    full = sim[r].sort(descending=True, stable=True)
                    ix[r], vals[r] = full.indices[:nk], full.values[:nk]
                tie_rows += int(tied.sum())
                indices[first:last, 1:] = ix[:, :k].cpu().numpy()
                distances[first:last, 1:] = np.maximum(0, 1-vals[:, :k].cpu().numpy())
                if first == 0 and cell in (0, len(counts)//2, len(counts)-1):
                    full = sim[0].sort(descending=True, stable=True)
                    np.testing.assert_array_equal(indices[0, 1:], full.indices[:k].cpu())
                    fp64 = local.astype(np.float64)@local[0].astype(np.float64)
                    fp64[0] = -np.inf
                    error = float(np.max(abs(1-fp64[indices[0, 1:]]-distances[0, 1:])))
                    assert error < 2e-6
                    witnesses.append(dict(cell=cell, source_fp64_max_error=error, full_stable_sort_replayed=True))
        assert not (indices[:, 1:] == np.arange(n)[:, None]).any()
        path = out/f'leaf{cell:04d}.npz'
        np.savez(path, rows=rows.astype(np.int32), indices=indices, distances=distances)
        files.append(bind(path))
        del tx
        if cell % 32 == 0:
            print('JOINT SOURCE GRAPH', panel, cell, len(counts), time.monotonic()-start, flush=True)
    source.close()
    write(out/'complete.json', dict(status='complete', partition=bind(pf), files=files, rows=count+4096,
        source_roles=role_bindings, source_role_manifest=manifest['role_manifest'], tie_rows=tie_rows, witnesses=witnesses,
        metric='Exhaustive FP32 normalized cosine within frozen child; TF32 off, stable source-ID ties, selfcolumn0 then90neighbors',
        evaluation_truth_used=False, protected_roles_opened=False, all_points_participate_in_layout=True,
        source=bind(Path(__file__)), registration=bind(rp), elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('JOINT GRAPH COMPLETE', panel, time.monotonic()-start, flush=True)


if __name__ == '__main__':
    run(sys.argv[1])
