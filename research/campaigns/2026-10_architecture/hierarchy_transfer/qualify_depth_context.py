"""Pre-admission fixtures and unchanged streaming-kernel provenance."""
from pathlib import Path
import numpy as np
from common import H, read, write, sha, now
from depth_context_math import qualify, secondary_routes, view_scores, scalar_view, columns, bytes_guard, SHUFFLE_SEED
from audit_depth_context import verify_routes


def run():
    out = H/'depth-context-qualification-v1.json'; assert not out.exists()
    release = Path(__file__).parent
    intent = read(H/'depth-context-intent-v1.json'); assert intent['contrasts'] == columns()
    records = []; rng = np.random.default_rng(202610196901)
    votes = rng.integers(0, 4, (1024, 4), dtype=np.int16)
    primary = (4*(np.arange(1024) % 16)+votes.argmax(1)).astype(np.uint8)
    for dimension in [2, 3]:
        target, shuffled = secondary_routes(primary, votes, dimension)
        check = verify_routes(primary, votes, target, shuffled, dimension, SHUFFLE_SEED)
        bad = shuffled.copy(); bad[0] = primary[0]
        try: verify_routes(primary, votes, target, bad, dimension, SHUFFLE_SEED)
        except AssertionError: rejected = True
        else: raise AssertionError('Corrupt destination escaped independent audit')
        records.append(dict(dimension=dimension, eligible=check['eligible_references'], corrupt_destination_rejected=rejected))
    nref, nq = 43, 7
    truth = (np.arange(0, 30*(nq+1), 30, dtype=np.int64), np.tile(np.arange(30, dtype=np.int32), nq), np.full(30*nq, .5))
    competition = []
    for dimension in [2, 3]:
        for tied in [False, True]:
            points = rng.normal(size=(nref, dimension)).astype(np.float32)
            queries = rng.normal(size=(nq, dimension)).astype(np.float32)
            if tied: points[:] = 0; queries[:] = 0
            base, _, _, _ = view_scores(np.arange(20), points[:20], 20, np.arange(nq), queries, truth, nref=nref)
            total, retained, _, _ = view_scores(np.arange(nref), points, 20, np.arange(nq), queries, truth, nref=nref)
            assert np.all(retained <= base+1e-13)
            np.testing.assert_allclose((retained-base)+(total-retained), total-base, rtol=0, atol=1e-15)
            bad = total.copy(); bad[0, 0] += .1
            try: scalar_view(np.arange(nref), points, 20, np.arange(nq), queries, truth, bad, retained)
            except AssertionError: rejected = True
            else: raise AssertionError('Corrupt score escaped independent audit')
            competition.append(dict(dimension=dimension, tied=tied, scalar_cells=nq*4, corrupt_score_rejected=rejected))
    original = H/'code-v129'; kernel_bindings = {}
    for filename in ['depth_wide_place.py', 'projection.py', 'source_search.py', 'score_math.py', 'followup_stats.py', 'inference.py']:
        assert sha(original/filename) == sha(release/filename)
        kernel_bindings[str(original/filename)] = sha(original/filename)
    streaming = H/'depth-wide-stream-qualification-v1.json'
    q = read(streaming); assert q['status'] == 'passed'
    record = dict(status='passed', utc=now(), mathematical_fixtures=qualify(), route_audit_cases=records,
                  independent_route_audit_rows=2048, competition_fixtures=competition,
                  competition_score_cells=sum(r['scalar_cells'] for r in competition),
                  unchanged_kernel_bindings=kernel_bindings, unchanged_streaming_qualification=dict(path=str(streaming), sha256=sha(streaming)),
                  space_admission=bytes_guard(admission=True), intent_sha256=sha(H/'depth-context-intent-v1.json'),
                  release_manifest_sha256=sha(release/'manifest.json'), new_science_results_read=False,
                  scope='Independent route and closed-form score fixtures, intentional corruption rejection, competition monotonicity and additive accounting; production mixed old/new placement canaries remain mandatory for every window.')
    write(out, record); out.chmod(0o444)
    print(dict(status='passed', path=str(out), sha256=sha(out)), flush=True)


if __name__ == '__main__': run()
