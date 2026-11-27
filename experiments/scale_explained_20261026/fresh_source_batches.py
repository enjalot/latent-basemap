"""Development-qualified, fixed per-owner GEMM shapes for fresh source lookup.

The historical graph used each owner's complete development request count as
its GEMM M dimension. Padding to a new universal M changes FP32 reduction on
this GPU. Freeze the historical M per owner, including for single requests.
"""
from .common import *
from .jobs import enqueue, spec
from . import fresh_source_lookup as parent
import ast
import inspect
import numpy as np
import sys
import time

REG = ROOT/'registrations/fresh-source-owner-batches-v1.json'
BATCHES = ROOT/'data/fresh-source-owner-batches-v1/batches.npy'


def reference_lookup(torch, source, query, query_owner, ref_owner, ref_ids,
                     witness_rows=()):
    reg = read(REG)
    batches = np.load(checked(reg['batch_rows']))
    order = np.lexsort((ref_ids, ref_owner))
    starts = np.r_[0, np.cumsum(np.bincount(ref_owner, minlength=len(batches)))]
    result = np.empty((len(query), 15), np.int32)
    similarity = np.empty((len(query), 15), np.float32)
    seen = np.zeros(len(query), bool)
    records = []
    total_ties = 0
    start = time.monotonic()
    for cell in np.unique(query_owner):
        rows = order[starts[cell]:starts[cell+1]]
        queries = np.flatnonzero(query_owner == cell)
        batch = int(batches[cell])
        rv = source.vectors('proj_8m', rows, normalize=True)
        tx = torch.from_numpy(rv).cuda()
        for first in range(0, len(queries), batch):
            qr = queries[first:first+batch]
            pad = np.minimum(np.arange(batch), len(qr)-1)
            q = torch.from_numpy(query[qr[pad]]).cuda()
            with torch.inference_mode():
                scores = q@tx.T
                ix, ties = parent.reference.topk(torch, scores, 15)
                total_ties += ties
                result[qr] = rows[ix[:len(qr)].cpu().numpy()]
                similarity[qr] = scores[:len(qr)].gather(1, ix[:len(qr)]).cpu().numpy()
                for i, row in enumerate(qr):
                    if int(row) in witness_rows:
                        full = scores[i].sort(descending=True, stable=True)
                        np.testing.assert_array_equal(rows[full.indices[:15].cpu().numpy()], result[row])
                        selected = source.vectors('proj_8m', result[row], normalize=True).astype(np.float64)
                        scalar = np.sum(selected*query[row].astype(np.float64)[None, :], axis=1)
                        np.testing.assert_allclose(scalar, similarity[row], rtol=0, atol=2e-6)
                        records.append(dict(row=int(row), owner=int(cell), full_stable_sort=True,
                            FP64_selected_similarity_max_error=float(abs(scalar-similarity[row]).max())))
            seen[qr] = True
    assert seen.all() and (ref_owner[result] == query_owner[:, None]).all()
    torch.cuda.synchronize()
    return result, similarity, dict(seconds=time.monotonic()-start,
        tie_fallback_padded_rows=total_ties, witnesses=records,
        numerical_recovery=bind(REG), fixed_owner_batch_rows=reg['batch_rows'])


def development_requests(torch, source, query, owners, ref_owner, ids, expected):
    # All development requests are reversed, and every historical owner is
    # represented by a single request; include the original failing query3153.
    all_rows = np.arange(len(query)-1, -1, -1)
    ix, sim, _ = reference_lookup(torch, source, query[all_rows], owners[all_rows], ref_owner, ids)
    np.testing.assert_array_equal(ix, expected[all_rows])
    forward, forward_sim, _ = reference_lookup(torch, source, query, owners, ref_owner, ids)
    np.testing.assert_array_equal(forward, expected)
    np.testing.assert_array_equal(sim, forward_sim[all_rows])
    witnesses = np.unique(np.r_[np.unique(owners, return_index=True)[1], 3153])
    for row in witnesses:
        ii, vv, _ = reference_lookup(torch, source, query[row:row+1], owners[row:row+1], ref_owner, ids)
        np.testing.assert_array_equal(ii[0], expected[row])
        np.testing.assert_array_equal(vv[0], forward_sim[row])
    return dict(all4096_forward_and_reversed_indices_bitwise=True,
        all4096_forward_and_reversed_similarities_bitwise=True,
        single_request_rows=witnesses.tolist(), all_single_requests_bitwise=True,
        fresh_vectors_opened_by_this_job=False)


def build():
    original = inspect.getsource(parent.run)
    text = original
    marker = "np.testing.assert_array_equal(actual,old_refs)"
    assert text.count(marker) == 1
    text = text.replace(marker, marker+"\n    independent = _development_requests(torch,source,oldq,old_owner,owner[:n],ids[:n],old_refs)")
    marker = "all4096_training_anchor_rows_bitwise=True,"
    assert text.count(marker) == 1
    text = text.replace(marker, "numerical_recovery=bind(_recovery_reg),independent_development_requests=independent,"+marker)
    marker = "bitwise_single_and_reversed_anchor_requests=True,"
    assert text.count(marker) == 1
    text = text.replace(marker, "numerical_recovery=bind(_recovery_reg),"+marker)
    namespace = dict(parent.__dict__, reference_lookup=reference_lookup,
        _development_requests=development_requests, _recovery_reg=REG)
    exec(compile(ast.parse(text), __file__, 'exec'), namespace)
    return namespace['run'], dict(parent_source=bind(parent.__file__),
        original_function_sha256=hashlib.sha256(original.encode()).hexdigest(),
        adapted_function_sha256=hashlib.sha256(text.encode()).hexdigest(),
        changes='Replace reference_lookup with fixed historical per-owner batch shapes; strengthen development independence replay before this job opens primary vectors; retain original exact assertions, anchor rule, all fresh witnesses and outputs.')


def register():
    old = read(parent.REG)
    p = read(checked(old['reference_partition']))
    n = p['reference_count']
    owner = np.load(checked(p['owner']), mmap_mode='r')
    counts = np.bincount(owner[n:], minlength=p['realized_leaves'])
    assert counts.max() <= 512 and counts.sum() == 4096
    batches = np.maximum(1, counts).astype(np.int32)
    BATCHES.parent.mkdir(parents=True, exist_ok=True)
    assert not BATCHES.exists()
    np.save(BATCHES, batches)
    failed = ROOT/'jobs/fresh-primary-source-inputs-v1/receipt.json'
    assert read(failed)['status'] == 'failed'
    assert not (parent.BASE/'exposure.json').exists()
    _, adaptation = build()
    immutable(REG, dict(status='registered', source=bind(__file__),
        original_registration=bind(parent.REG), original_failure=bind(failed),
        partition=old['reference_partition'], batch_rows=bind(BATCHES),
        development_count_min=int(counts.min()), development_count_max=int(counts.max()),
        previously_unused_owners=np.flatnonzero(counts == 0).tolist(),
        unused_owner_rule='A historical owner with no development requests uses fixed M=1.',
        adaptation=adaptation,
        failure='Original padded512 development replay swapped positions3/4 for query3153;2/61440 indices disagreed. No boundary membership difference was accepted.',
        qualification='All4096 exact saved top15 indices; all4096 forward/reversed indices and similarities; one single request per observed owner plus query3153; all must pass before this job reads primary vectors.',
        exposure='The independent preregistered primary truth producer has opened primary vectors. This recovery uses historical source metadata and development replays only; no primary truth or quality values are read. Reserve remains unopened.',
        registered_utc=now()))
    old_queue = ROOT/'queue/fresh-primary-source-inputs-v1.json'
    if old_queue.exists():
        old_queue.rename(ROOT/'queue-cancelled'/old_queue.name)
    enqueue(spec('fresh-source-owner-batches-v1', MODULE+'.fresh_source_batches', ['run'],
        threads=4, memory=20, seconds=1800, gpu=True, disk=.1,
        outputs=[parent.OUT]), dependencies=[{**bind(REG), 'status':'registered'}])


def run():
    reg = read(REG)
    assert reg['source'] == bind(__file__)
    checked(reg['original_registration'])
    checked(reg['original_failure'])
    routine, adaptation = build()
    assert adaptation == reg['adaptation']
    routine()


if __name__ == '__main__':
    globals()[sys.argv[1]]()
