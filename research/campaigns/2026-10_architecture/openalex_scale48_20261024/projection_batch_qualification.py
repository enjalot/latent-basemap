"""Qualify a larger query batch without changing frozen insertion arithmetic."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
import numpy as np
import time
import sys

REG = ROOT/'registrations/public-projection-batch1024-v1.json'
QUAL = ROOT/'reports/public-projection-batch1024-qualification-v1.json'


def stage():
    old = BENCH/'matrix-templates-v9/openalex-denseon-rowwise-v2/2m/U3-d/projection-only-public-v1/receipt.json'
    prior = read(old); assert prior['status'] == 'complete' and prior['projection_only']
    fit = ROOT/'benchmarks/jina-fineweb-en/4m/U2-d/receipt.json'; current = read(fit)
    review = ROOT/'benchmarks/jina-fineweb-en/4m/U2-d/review.json'; assert read(review)['status'] == 'passed'
    inputs = []
    for label, reference, search in [
        ('Fineweb4M2D', current['coordinates']['train'], ROOT/'benchmarks/jina-fineweb-en/4m/source-search/search_receipt.json'),
        ('OpenAlex2M3D', prior['saved_train_coordinates'], Path(prior['projection_roles']['dev_queries']['projection']['search_receipt_path']))]:
        s = read(search); q = s['query_results']['dev_queries']
        assert s['status'] == 'complete' and q['exact_sample_audit']['gate']['passed']
        inputs.append(dict(label=label, reference={k: reference[k] for k in ['path', 'sha256']},
            search=bind(search), nearest={k: q['artifacts']['nearest_indices'][k] for k in ['path', 'sha256']},
            cosine={k: q['artifacts']['cosine_similarities'][k] for k in ['path', 'sha256']}))
    immutable(REG, dict(status='registered', inputs=inputs, old_public_projection=bind(old),
        current_fit=bind(fit), current_review=bind(review), query_rows=4096, epochs=100,
        negative_sample_rates=[5, 60], seed=42, reference_batch=128, candidate_batch=1024,
        requirement='All4096 public query coordinates must match bitwise at both dimensions and both negative rates. Reversed4096-query input and scalar/short-tail requests must replay bitwise. Every original insert call still verifies the full reference digest before and after.',
        reason='A15second,1482-sample current4M insertion profile attributes25.30% of samples to full-reference hashing. Batch1024 amortizes the existing checks and Python epoch dispatch without dropping either check or changing per-query arithmetic.',
        profile=bind(ROOT/'reports/fineweb-umap-projection-profile-20261024T2206Z.txt'),
        numerical_cores={str(p): sha(p) for p in [REPO/'experiments/hierarchy/umap_frozen_transform.py',
            REPO/'experiments/hierarchy/umap_query_parallel.py', REPO/'experiments/benchmark_20261019/run.py']},
        current_running_projection_unchanged=True, source=bind(Path(__file__)), registered_utc=now()))
    identifier = 'public-projection-batch1024-qualification-v1'
    job(identifier, ['/data/latent-basemap/umap06dev-env/bin/python', '-m', MODULE+'.projection_batch_qualification', 'qualify'],
        seconds=600, threads=4, memory=2, disk=.01, outputs=[QUAL], dependencies=[REG], priority=85)
    validate(read(ROOT/'specs'/(identifier+'.job.json')), read(ROOT/'campaign.json'))


def qualify():
    reg = read(REG)
    for path, digest in reg['numerical_cores'].items():
        assert sha(path) == digest
    sys.path.insert(0, str(REPO/'experiments/hierarchy'))
    from umap_frozen_transform import insert, digest
    import numba
    numba.set_num_threads(4)
    records = []
    for item in reg['inputs']:
        for key in ['reference', 'search', 'nearest', 'cosine']:
            assert bind(item[key]['path']) == item[key]
        reference = np.array(np.load(item['reference']['path'], mmap_mode='r'), dtype=np.float32, order='C')
        original = digest(reference)
        nearest = np.load(item['nearest']['path']); cosine = np.load(item['cosine']['path'])
        assert nearest.shape == cosine.shape == (4096, 15)
        def evaluate(positions, batch, rate):
            before = time.monotonic(); pieces = []
            for first in range(0, len(positions), batch):
                take = positions[first:first+batch]
                value, receipt = insert(reference, nearest[take], cosine[take], epochs=100,
                    negative_sample_rate=rate, seed=42, query_parallel=True)
                assert receipt['fixed_reference_unchanged'] and receipt['fixed_reference_sha256'] == original
                pieces.append(value)
            return np.concatenate(pieces), time.monotonic()-before
        # Warm both negative rates before collecting timing comparisons.
        for rate in reg['negative_sample_rates']:
            evaluate(np.arange(8), 8, rate)
            baseline, old_seconds = evaluate(np.arange(4096), 128, rate)
            candidate, new_seconds = evaluate(np.arange(4096), 1024, rate)
            np.testing.assert_array_equal(baseline, candidate)
            reversed_result, _ = evaluate(np.arange(4095, -1, -1), 1024, rate)
            np.testing.assert_array_equal(reversed_result[::-1], candidate)
            short = np.r_[0, np.arange(2001, 2034), 4095]
            short_result, _ = evaluate(short, 17, rate)
            np.testing.assert_array_equal(short_result, candidate[short])
            for position in [0, 2047, 4095]:
                single, _ = evaluate(np.array([position]), 1, rate)
                np.testing.assert_array_equal(single[0], candidate[position])
            assert digest(reference) == original
            records.append(dict(label=item['label'], dimension=reference.shape[1], reference_rows=len(reference),
                queries=4096, negative_sample_rate=rate, full_query_batch_change_bitwise=True,
                reversed_and_single_and_short_tail_requests_bitwise=True, all_reference_hash_checks_retained=True,
                baseline128_seconds=old_seconds, candidate1024_seconds=new_seconds,
                timing_ratio=new_seconds/old_seconds, output_sha256=hashlib.sha256(candidate.tobytes()).hexdigest()))
            print('PROJECTION BATCH QUALIFIED', records[-1], flush=True)
    write(QUAL, dict(status='passed', registration=bind(REG), records=records,
        numerical_cores=reg['numerical_cores'], timing_interpretation='One ordered warm timing pair per condition; concurrent load and cache order remain confounded. The acceptance criterion is exact coordinate replay, not speed.',
        source=bind(Path(__file__)), completed_utc=now()))


if __name__ == '__main__':
    {'stage': stage, 'qualify': qualify}[sys.argv[1]]()
