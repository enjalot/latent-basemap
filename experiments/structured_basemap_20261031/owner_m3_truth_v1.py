"""Complete M3 ordered-FP64 truth, with authenticated exact-prefix reuse."""
from pathlib import Path
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def build(spec, out, np):
    from .owner_r4_truth_v1 import CanonicalRows, bundle
    from .owner_r4_profiles_v1 import unbundle
    from .architecture_truth_v1 import build_truth, complete_truth_identity
    from .architecture_rank_v1 import truth_identity, validate_architecture_truth
    from experiments.benchmark_20261019.truth import array_sha256
    data = read(checked(spec['evaluation_source']))['result']
    qrole, rrole = spec['query_role'], spec['reference_role']
    q, r = data['roles'][qrole], data['roles'][rrole]
    qi = np.load(checked(q['ids']), allow_pickle=False)
    qf = np.load(checked(q['families']), allow_pickle=False)
    ri = np.load(checked(r['ids']), allow_pickle=False)
    rf = np.load(checked(r['families']), allow_pickle=False)
    query = CanonicalRows(q['canonical'])
    reference = CanonicalRows(r['canonical'])
    pieces, bindings, done = [], [], 0
    try:
        if spec.get('reuse_truth'):
            reuse = spec['reuse_truth']
            old_cache = read(checked(reuse['source_cache']))['result']
            if (old_cache['canonical'][rrole] != r['canonical'] or
                    old_cache['roles'][rrole]['ids'] != r['ids'] or
                    old_cache['roles'][rrole]['families'] != r['families']):
                raise ValueError('Reused reference source or population differs')
            old_query = CanonicalRows(old_cache['canonical'][qrole])
            n = reuse['queries']
            try:
                if not np.array_equal(query[np.arange(n)].view(np.uint32),
                        old_query[np.arange(n)].view(np.uint32)):
                    raise ValueError('Reused query canonical bytes differ')
            finally:
                old_query.close()
            result = read(checked(reuse['result']))
            if result['status'] != 'complete' or result['result']['queries'] != n:
                raise ValueError('Reused truth must be a complete exact prefix')
            old = unbundle(result['result']['truth'])
            if (old['metric'] != 'squared_l2_on_guarded_canonical_fp32' or
                    old['complete_truth_identity'] != complete_truth_identity(old) or
                    old['query_ids_sha256'] != array_sha256(qi[:n]) or
                    old['query_families_sha256'] != array_sha256(qf[:n]) or
                    old['reference_ids_ordered_sha256'] != array_sha256(ri) or
                    old['reference_families_sha256'] != array_sha256(rf)):
                raise ValueError('Reused truth arithmetic or role/family identity differs')
            validate_architecture_truth(old, qi[:n], ri, 15)
            pieces.append(old)
            bindings.append(dict(first=0, last=n, truth=result['result']['truth'],
                inherited=reuse, new_distance_work=False))
            done = n
        while done < len(qi):
            last = min(done+256, len(qi))
            values = query[np.arange(done, last)]
            truth = build_truth(values, reference, qi[done:last], ri, qf[done:last], rf,
                provenance=dict(scientific=spec['scientific'], evaluation_source=spec['evaluation_source'],
                    query_role=qrole, reference_role=rrole, query_range=[done, last]),
                query_batch_rows=32, reference_chunk_rows=20000, maximum_tied_entries=32000000)
            p = out/'retained'/f'truth-{done:05d}-{last:05d}.json'
            write(p, bundle(p.with_suffix('.npz'), truth))
            pieces.append(truth)
            bindings.append(dict(first=done, last=last, truth=bind(p), new_distance_work=True))
            done = last
            write(out/'progress.json', dict(completed_queries=done, required_queries=len(qi),
                query_role=qrole, reference_role=rrole, completed_chunks=bindings))
        merged = dict(pieces[0])
        offsets = [0]
        for piece in pieces:
            base = offsets[-1]
            offsets.extend((piece['offsets'][1:]+base).tolist())
        merged['offsets'] = np.asarray(offsets, np.int64)
        for key in ('ids', 'weights', 'eligible_counts', 'cutoff', 'source_distances_squared',
                'strict_source_count', 'boundary_source_count', 'source_top15_mean_squared_distance'):
            merged[key] = np.concatenate([v[key] for v in pieces])
        if len(merged['ids']) > 32000000:
            raise RuntimeError('Complete original truth exceeds retained tie bound; nothing truncated')
        merged.update(query_ids_sha256=array_sha256(qi), query_families_sha256=array_sha256(qf),
            provenance=dict(scientific=spec['scientific'], evaluation_source=spec['evaluation_source'],
                query_role=qrole, reference_role=rrole, exact_chunks=bindings),
            distance_pairs=sum(v['distance_pairs'] for v in pieces),
            timing=dict(elapsed_seconds=sum(v['timing']['elapsed_seconds'] for v in pieces),
                scope='Attributed producer times, including reused truth; not new spending. Use this task receipt for new cost.'),
            scope='current_reference')
        merged['rank_truth_identity'] = truth_identity(merged)
        merged['complete_truth_identity'] = complete_truth_identity(merged)
        validate_architecture_truth(merged, qi, ri, 15)
        p = out/'retained/truth.json'
        write(p, bundle(p.with_suffix('.npz'), merged))
        return dict(dataset=spec['dataset'], query_role=qrole, reference_role=rrole,
            queries=len(qi), references=len(ri), truth=bind(p), chunks=bindings,
            complete_truth_identity=merged['complete_truth_identity'],
            new_queries=sum(v['last']-v['first'] for v in bindings if v['new_distance_work']),
            reuse_scope='Only exact canonical bytes, reference order, query/family identities and ordered-FP64 truth. P3 FP32 cosine truth is incompatible and is not reused.',
            scope='Complete registered source truth; no candidate map quality or protected roles.')
    finally:
        query.close()
        reference.close()


def main(path):
    spec = read(path)
    if isinstance(spec['evaluation_source'], str):
        from .durable_common import ROOT
        receipt = read(ROOT/'owner-execution/jobs'/spec['evaluation_source_task']/'receipt.json')
        if (receipt['status'] != 'complete' or
                receipt['result']['path'] != spec['evaluation_source']):
            raise ValueError('Completed producer receipt does not authenticate the expected source')
        checked(receipt['result'])
        spec['evaluation_source'] = receipt['result']
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    started = time.monotonic()
    try:
        from .owner_p4_worker_v1 import environment
        np, torch, guard = environment(spec)
        result = build(spec, out, np)
        write(out/'result.json', dict(status='complete', result=result,
            elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc),
            traceback=traceback.format_exc(), scientific_rejection=False,
            elapsed_seconds=time.monotonic()-started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
