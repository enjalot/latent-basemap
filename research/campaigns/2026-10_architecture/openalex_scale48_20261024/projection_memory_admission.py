"""One-time measured hard cap for the active public-only UMAP projection."""
from .common import *
from .memory_phases import qualified_window, memory_limit
from .scheduler import alive
import numpy as np


def run():
    identifier = 'bench4m-jina-fineweb-en-U2-d-projection'
    folder = ROOT/'jobs'/identifier; state = read(folder/'state.json')
    assert state['status'] == 'running' and alive(state['child'])
    assert state['spec']['memory_gib'] == 12 and not state['spec']['gpu'] and not state['spec']['is_fit']
    assert state['spec'] == read(folder/'spec.json')
    assert state['spec_sha256'] == hashlib.sha256(json.dumps(state['spec'], sort_keys=True).encode()).hexdigest()
    assert state['spec']['argv'][1] == str(REPO/'experiments/benchmark_20261019/projection_only.py')
    spec_path = Path(state['spec']['argv'][-1]); spec = read(spec_path)
    assert set(spec['projections']) == {'dev_queries', 'projection', 'ref_heldout'}
    fit = read(spec['fit_receipt_path']); assert fit['status'] == 'complete' and fit['training_size'] == 4000000
    assert Path(spec['output_dir']) == ROOT/'benchmarks/jina-fineweb-en/4m/U2-d/projection'
    marker = Path(spec['output_dir'])/'coords/dev_queries.npy'
    assert marker.exists() and np.load(marker, mmap_mode='r').shape == (4096, 2)
    raw = (folder/'resources.jsonl').read_text()
    lines = raw.splitlines() if raw.endswith('\n') else raw.splitlines()[:-1]
    samples = [json.loads(s) for s in lines]
    window = qualified_window(samples, minimum_elapsed=600, maximum_rss_gib=2)
    assert window is not None
    assert (datetime.now(timezone.utc)-datetime.fromisoformat(window[-1]['utc'])).total_seconds() <= 10
    peak = max(s['rss_bytes'] for s in samples)/1024**3; assert peak < 2
    history = ROOT/'reports/public-projection-memory-history-v1.json'; records = read(history)['records']
    assert len(records) == 11 and max(r['max_rss_gib'] for r in records) < 1
    old = []
    for record in records:
        receipt = read(record['path'])
        assert receipt['status'] == 'complete' and receipt['projection_only']
        assert set(receipt['projection_roles']) <= {'dev_queries', 'projection', 'ref_heldout'}
        old.append(bind(record['path']))
    inputs = []
    for role, rs in spec['projections'].items():
        a = np.load(rs['nearest_indices'], mmap_mode='r'); b = np.load(rs['cosine_similarities'], mmap_mode='r')
        inputs.append(dict(role=role, rows=len(a), neighbors=a.shape[1], nearest_dtype=a.dtype.str,
            cosine_dtype=b.dtype.str, mapped_inputs_gib=(a.nbytes+b.nbytes)/1024**3))
    policy = ROOT/'registrations/public-projection-active-memory-v1.json'
    immutable(policy, dict(status='registered', job=bind(folder/'spec.json'), projection_spec=bind(spec_path),
        original_memory_gib=12, hard_phase_memory_gib=4, current_observed_peak_gib=peak,
        public_completed_history=bind(history), historical_receipts=old, source_arrays=inputs,
        ready_development_coordinate_marker=bind(marker), preceding_resource_window=window,
        allocation_review='Projection-only hashes source inputs as streams, retains small fixed coordinates, and reads already stored source-neighbor arrays. The largest8M pair of neighbor/cosine maps and96MB maximum coordinate output fit within4GiB with compiler/runtime headroom. No input-vector matrix or fitted optimizer is retained.',
        numerical_change=False, current_batch_size_unchanged=True,
        guard='After600seconds,development-coordinate completion and fresh low-RSS window;all observed current samples below2GiB;eleven completed public2M/512k projections below1GiB.',
        limits='Unchanged scheduler hard RSS enforcement,102GiB aggregate and20GiB live floor. A later4GiB breach stops and records the job.',
        numerical_runner=bind(REPO/'experiments/benchmark_20261019/projection_only.py'),
        projection_core=bind(REPO/'experiments/benchmark_20261019/run.py'),
        source=bind(Path(__file__)), registered_utc=now()))
    child = state['child']; path = ROOT/'memory-phases'/(identifier+'.json')
    immutable(path, dict(status='cap_reduced', job_id=identifier, job_spec_sha256=state['spec_sha256'],
        child_pid=child['pid'], child_start_ticks=child['start_ticks'], previous_memory_gib=12, memory_gib=4,
        preceding_resource_window=window, elapsed_at_transition=window[-1]['elapsed_seconds'],
        policy=bind(policy), source=bind(Path(__file__)), transition_utc=now()))
    assert memory_limit(state) == 4
    print('PUBLIC PROJECTION HARD CAP 12->4GiB; observed peak', peak, flush=True)


if __name__ == '__main__':
    run()
