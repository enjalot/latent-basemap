"""One-time measured hard-cap reduction for the running sharded DINO search."""
from .common import *
from .memory_phases import qualified_window, memory_limit
from .scheduler import alive


def run():
    identifier = 'bench4m-monet-dino-full-source-search-sharded-prefetch-v2'
    folder = ROOT/'jobs'/identifier
    state = read(folder/'state.json')
    assert state['status'] == 'running' and alive(state['child'])
    assert state['spec']['memory_gib'] == 36 and state['spec']['gpu'] and not state['spec']['is_fit']
    assert state['spec'] == read(folder/'spec.json')
    assert state['spec_sha256'] == hashlib.sha256(json.dumps(state['spec'], sort_keys=True).encode()).hexdigest()
    assert state['spec']['argv'][2] == MODULE+'.sharded_search_prefetch'
    spec_path = Path(state['spec']['argv'][-1]); spec = read(spec_path)
    assert spec['dataset'] == 'monet-dino-full-rowwise-4m-11dfa12c08-source-search'
    assert spec['roles']['train']['rows'] == 4000000
    assert spec['query_roles'] == ['dev_queries', 'ref_heldout', 'projection']
    assert 'Graph optimized, creating index' in (folder/'stdout.log').read_text()
    raw = (folder/'resources.jsonl').read_text()
    lines = raw.splitlines() if raw.endswith('\n') else raw.splitlines()[:-1]
    samples = [json.loads(line) for line in lines]
    window = qualified_window(samples, minimum_elapsed=600, maximum_rss_gib=8)
    assert window is not None
    assert (datetime.now(timezone.utc)-datetime.fromisoformat(window[-1]['utc'])).total_seconds() <= 10
    peak = max(s['rss_bytes'] for s in samples)/1024**3
    assert peak < 12
    qualification = ROOT/'reports/neural-memory-phases-qualification-v1.json'
    q = read(qualification)
    assert q['status'] == 'passed' and q['core'] == bind(Path(__file__).with_name('memory_phases.py'))
    evidence = ROOT/'reports/dino-search-memory-evidence-v1.json'
    immutable(evidence, dict(status='passed', job_id=identifier, observed_peak_gib=peak,
        observed_samples=len(samples), resource_sample_prefix_sha256=hashlib.sha256(('\n'.join(lines)+'\n').encode()).hexdigest(),
        first_completed_index_build_log=bind(folder/'stdout.log'), preceding_resource_window=window,
        remaining_allocation_review='Second shard repeats the same 2M-by1536 upload, build and search functions with the already allocated output buffers. Exact audit then allocates one 128-by4M FP32 host score matrix (1.90735GiB) at a time after GPU index release. Raw role caches remain bounded at8192 rows each. No whole projected source corpus is retained.',
        limitation='The second shard has not yet completed; the new24GiB cap is still a hard monitored limit. Any breach is retained as a failure, not hidden by a scheduling estimate.',
        core_bindings={x: bind(Path(__file__).with_name(x+'.py')) for x in
            ['sharded_search', 'sharded_search_prefetch', 'source_read_cache', 'scheduler_phase_v3', 'memory_phases']},
        search_spec=bind(spec_path), source=bind(Path(__file__)), completed_utc=now()))
    policy = ROOT/'registrations/dino-search-memory-phase-v1.json'
    immutable(policy, dict(status='registered', job=bind(folder/'spec.json'), evidence=bind(evidence),
        qualification=bind(qualification), previous_memory_gib=36, memory_gib=24,
        unchanged='Numerical runner, arithmetic, two shard sizes, candidate count, exact audits, threads, timeout and GPU cap. Aggregate102GiB and20GiB live floor remain enforced.',
        source=bind(Path(__file__)), registered_utc=now()))
    child = state['child']
    path = ROOT/'memory-phases'/(identifier+'.json')
    immutable(path, dict(status='cap_reduced', job_id=identifier,
        job_spec_sha256=state['spec_sha256'], child_pid=child['pid'], child_start_ticks=child['start_ticks'],
        previous_memory_gib=36, memory_gib=24, elapsed_at_transition=window[-1]['elapsed_seconds'],
        preceding_resource_window=window, policy=bind(policy), evidence=bind(evidence),
        source=bind(Path(__file__)), transition_utc=now(),
        enforcement='One-way PID/start-ticks/spec-bound hard cap through the unchanged scheduler_phase_v3.'))
    assert memory_limit(state) == 24
    print('DINO SOURCE SEARCH HARD CAP 36->24GiB; observed peak', peak, flush=True)


if __name__ == '__main__':
    run()
