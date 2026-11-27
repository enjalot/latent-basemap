"""Independent source, old-panel, full-distance and arithmetic checks."""
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha
import audit_comparisons as audit
from audit_monet_followups import distances
from monet_followup_common import data, WINDOWS
from monet_scale_graphs import array_sha
from monet_expanded_global_scores import TRUTH, FEEDBACK, CASES, MODES, points, old_scores

OUT = H/'monet-expanded-global-audit-v1'
STUDY = H/'monet-expanded-global-scores-v1'


def wait(folder):
    while not (folder/'terminal.json').exists(): audit.check(); time.sleep(5)
    return audit.terminal(folder)


def gather(rows):
    result = np.empty((len(rows), 512), np.float32)
    for part, select, offset in [('pool-20m', rows < 19344847, 0), ('pool-complement-88m', rows >= 19344847, 19344847)]:
        mm = np.load(Path('/data2/monet')/part/'clip512.f32.npy', mmap_mode='r')
        result[select] = mm[rows[select]-offset]; del mm
    result /= np.sqrt(np.sum(result*result, axis=1, keepdims=True))
    return result


def source_checks():
    summary = wait(TRUTH)
    assert summary['queries'] == 1024 and summary['reference_rows'] == 101076700 and summary['old_global_queries_replayed_exactly'] == 128
    assert summary['both_source_hash_passes_match_prior_full_scan'] and summary['CPU_witness_complete_truth_IDs_agree'] and summary['exact_normalized_query_vectors_excluded_per_query']
    assert len(summary['CPU_exhaustive_witness_query_indices']) == 16 and summary['CPU_full_reference_max_score_error'] <= 1e-12
    for name, digest in summary['files'].items(): audit.bind(TRUTH/name, digest)
    audit.bind(TRUTH/'query-roles.json', summary['query_roles_sha256'])
    old = H/'monet-global-coverage-v1'; previous = audit.terminal(old)
    assert summary['source_embedding_sha256'] == previous['source_embedding_sha256']
    mask = np.load(old/'eligible-reference.bool.npy'); audit.bind(old/'eligible-reference.bool.npy', summary['eligible_reference_sha256'])
    ids, weights, offsets, boundary, qids, q = [np.load(TRUTH/n) for n in ['truth-indices.u32.npy', 'truth-weights.f64.npy', 'truth-indptr.u32.npy', 'truth-boundary.f64.npy', 'query-fullpos.u32.npy', 'query-vectors.f32.npy']]
    assert len(offsets) == 1025 and len(ids) == len(weights) == offsets[-1] and mask[ids].all() and not mask[qids].any()
    np.testing.assert_array_equal(gather(qids), q)
    unique, inverse = np.unique(ids, return_inverse=True); vectors = gather(unique)
    for i in range(1024):
        audit.check(); lo, hi = offsets[i:i+2]; x = vectors[inverse[lo:hi]]
        assert np.all(ids[lo+1:hi] > ids[lo:hi-1]) and not np.any(np.all(x == q[i], axis=1))
        cosine = np.sum(x.astype(np.float64)*q[i].astype(np.float64), axis=1)
        strict = cosine > boundary[i]+1e-12; band = abs(cosine-boundary[i]) <= 1e-12
        assert np.all(strict | band) and strict.sum() < 15 <= len(x)
        expected = np.where(strict, 1., (15-int(strict.sum()))/int(band.sum()))
        np.testing.assert_array_equal(weights[lo:hi], expected); audit.close(weights[lo:hi].sum(), 15.)
    oldids, oldmass, oldoff, oldqids = [np.load(old/n) for n in ['truth-indices.u32.npy', 'truth-weights.f64.npy', 'truth-indptr.u32.npy', 'query-fullpos.u32.npy']]
    index = {int(qid): i for i, qid in enumerate(qids)}; repeated = 0
    for oi, qid in enumerate(oldqids):
        if int(qid) not in index: continue
        qi = index[int(qid)]; lo, hi = offsets[qi:qi+2]; ol, oh = oldoff[oi:oi+2]
        np.testing.assert_array_equal(ids[lo:hi], oldids[ol:oh]); np.testing.assert_array_equal(weights[lo:hi], oldmass[ol:oh]); repeated += 1
    assert repeated == 128
    return ids, weights, offsets, qids


def run():
    tick = time.monotonic(); intent = read(H/'monet-expanded-global-audit-intent-v1.json'); write(OUT/'contract.json', intent)
    for p, d in intent['input_sha256'].items(): audit.bind(p, d)
    summary = wait(STUDY); truth_ids, truth_mass, offsets, qids = source_checks()
    feedback = wait(H/'monet-feedback-sweeps-audit-v1'); assert feedback['all_gates_reproduced']
    audit.bind(TRUTH/'summary.json', summary['truth_summary_sha256']); audit.bind(H/'monet-feedback-sweeps-audit-v1/summary.json', summary['feedback_audit_sha256'])
    index = {int(q): i for i, q in enumerate(qids)}
    values = {2: {}, 3: {}}; labels = {2: [], 3: []}; distance_count = 0
    source = np.load(H/'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r'); audit.bind(H/'monet-identity-metadata-v1/source.u8.npy')
    names = read(H/'monet-identity-metadata-v1/summary.json')['source_names']
    for d in [2, 3]:
        for w in WINDOWS:
            ctx = data(d, w); folder = STUDY/ctx['key']; receipt = audit.receipt(folder)
            audit.bind(TRUTH/'summary.json', receipt['truth_summary_sha256']); audit.bind(FEEDBACK/ctx['key']/'complete.json', receipt['feedback_receipt_sha256'])
            assert receipt['queries'] == 128 and receipt['old_queries_replayed_per_case_and_mode'] == 16
            rows = np.array([index[int(q)] for q in ctx['qids']]); assert len(np.unique(rows)) == 128
            mappings = {pop: {int(row): i for i, row in enumerate(ref)} for pop, ref in ctx['ids'].items()}
            mapped = {}; coverage = {}
            for pop, lookup in mappings.items():
                mapped[pop] = []; coverage[pop] = []
                for qi in rows:
                    lo, hi = offsets[qi:qi+2]; pairs = [(lookup[int(q)], float(m)) for q, m in zip(truth_ids[lo:hi], truth_mass[lo:hi]) if int(q) in lookup]
                    mapped[pop].append((np.array([x[0] for x in pairs], int), np.array([x[1] for x in pairs])))
                    coverage[pop].append(sum(x[1] for x in pairs)/15)
                audit.close(coverage[pop], np.load(folder/f'{pop}-coverage.f64.npy'))
            del mappings
            oldlocal = set(ctx['local'].tolist()); witness = [i for begin in [0, 64] for i in [x for x in range(begin, begin+64) if x not in oldlocal][:6]]
            assert len(witness) == 12 and not oldlocal.intersection(witness)
            values[d][w] = {mode: {} for mode in MODES}; labels[d].append(source[ctx['qids']])
            for case in CASES:
                pop, free, capped, qfree, qcap = points(ctx, case); record = receipt['measurements'][case]
                assert record['population'] == pop and record['reference_rows'] == len(free)
                for key, a in [('free_reference', free), ('capped_reference', capped), ('free_query', qfree), ('capped_query', qcap)]: assert array_sha(a) == record[key+'_array_sha256']
                for mode, ref, q in [('free', free, qfree), ('bothcap', capped, qcap)]:
                    result = np.load(folder/f'{case}-{mode}-recall.f64.npy'); values[d][w][mode][case] = result
                    assert result.shape == (128, 3) and np.isfinite(result).all()
                    np.testing.assert_array_equal(result[ctx['local']], old_scores(ctx, case, mode))
                    assert np.all(result <= np.asarray(coverage[pop])[:, None]+1e-14)
                    for row in witness: audit.close(distances(ref, q[row], *mapped[pop][row]), result[row]); distance_count += 1
            write(OUT/'progress.json', {'status': 'expanded_global_independent_distances', 'utc': now(), 'region': ctx['key'], 'new_full_distance_witnesses': distance_count})
        labels[d] = np.concatenate(labels[d])
    design = read(H/'monet-expanded-global-prespec-v1.json')['family']['specifications']
    assert len(design) == len(summary['comparisons']) == 24 and summary['family_size'] == 72 and distance_count == 1344
    regional = []; full = []
    for expected, item in zip(design, summary['comparisons']):
        for key, value in expected.items(): assert item[key] == value
        chunks = [sum(c*values[expected['dimension']][w][expected['mode']][case] for case, c in expected['coefficients'].items()) for w in WINDOWS]
        regional.append(np.stack([p.mean(0) for p in chunks])); full.append(np.concatenate(chunks))
    delta = np.concatenate(regional, axis=1); np.testing.assert_array_equal(delta, np.load(STUDY/'regional-differences.f64.npy'))
    draws = np.indices((4, 4, 4, 4)).reshape(4, -1).T; np.testing.assert_array_equal(draws, np.load(STUDY/'bootstrap-draws.u8.npy'))
    bootstrap = np.load(STUDY/'bootstrap-exact-regional.f64.npy')
    for i, take in enumerate(draws): audit.close(sum(delta[k] for k in take)/4, bootstrap[i])
    ci = np.quantile(bootstrap, [.025/72, 1-.025/72], axis=0).T; passing = []
    for i, item in enumerate(summary['comparisons']):
        mean = regional[i].mean(0); interval = ci[i*3:i*3+3]; audit.close(mean, item['difference']); audit.close(interval, item['family95_intervals'])
        lab = labels[item['dimension']]; cohorts = []; keys = []
        for k in np.unique(lab):
            take = lab == k
            if take.sum() < 20: continue
            name = names[int(k)]; keys.append(name); c = item['source_cohorts'][name]; assert c['n'] == int(take.sum())
            m = full[i][take].mean(0); audit.close(m, c['difference']); cohorts.append(m)
        assert set(keys) == set(item['source_cohorts'])
        macro = sum(cohorts)/len(cohorts) if cohorts else None
        if macro is None: assert item['source_macro_difference'] is None
        else: audit.close(macro, item['source_macro_difference'])
        count = int((regional[i][:,0] >= 0).sum()); assert count == item['nonnegative_regions']
        if item['effect'] == 'schedule_by_block_interaction': assert 'diagnostic_screen_passed' not in item
        else:
            gain = mean[0] >= .01 and interval[0,0] > 0; keep = macro is not None and min(mean[1:]) >= -.01 and min(macro) >= -.02 and count >= 3
            assert item['tight_gain_passed'] == bool(gain) and item['retention_passed'] == bool(keep) and item['diagnostic_screen_passed'] == bool(gain and keep)
            if gain and keep: passing.append(design[i])
    for d in [2, 3]:
        for mode in MODES:
            for case in CASES: audit.close(np.concatenate([values[d][w][mode][case] for w in WINDOWS]).mean(0), summary['means'][str(d)][mode][case])
    for p in STUDY.glob('*.npy'): audit.bind(p)
    write(OUT/'bindings.json', audit.BINDINGS)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds_including_queue': time.monotonic()-tick,
          'all1024_source_inclusion_weights_and_query_features_rechecked': True, 'old128_truth_and_all7case2mode_scores_exact': True,
          'source_truth_full_scan_cpu_witnesses_reused': 16, 'new_independent_full_distance_witnesses': distance_count,
          'all72metrics_and256regional_resamples_reproduced': True, 'all_gates_reproduced': True,
          'maximum_metric_arithmetic_difference': audit.MAX_ERROR, 'passed_diagnostic_screens': passing,
          'bound_artifacts': len(audit.BINDINGS), 'bindings_sha256': sha(OUT/'bindings.json'),
          'confirmation_opened': False, 'production_promotion': False,
          'scope': 'Expanded exposed-development global measurement. Previously independently audited geometry is reused and hashed; new ranks checked with independent full-distance witnesses. Upstream exhaustive GPUtruth has16independent CPUfull-reference witnesses, not a third complete CPUscan for all1024queries. Fourfixedregions per dimension.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
