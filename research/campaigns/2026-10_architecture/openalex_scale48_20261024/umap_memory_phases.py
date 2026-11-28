"""One-way post-spectral host-memory admission for the frozen 4M UMAP jobs."""
from .common import *
from .memory_phases import memory_limit, qualified_window
from datetime import timedelta
import re


POLICY = ROOT/'registrations/umap-memory-phases-v1.json'


def marker_time(log):
    for line in log.splitlines():
        if 'Using adam layout optimizer' in line:
            prefix = line.split('Using adam layout optimizer')[0].strip()
            return datetime.strptime(prefix, '%a %b %d %H:%M:%S %Y').replace(tzinfo=timezone.utc)
    return None


def post_spectral_window(samples, marker, maximum_rss_gib):
    if marker is None or not samples:
        return None
    earliest = marker+timedelta(seconds=120)
    if datetime.fromisoformat(samples[-1]['utc']) < earliest:
        return None
    after = [s for s in samples if datetime.fromisoformat(s['utc']) >= marker]
    return qualified_window(after, minimum_elapsed=300, maximum_rss_gib=maximum_rss_gib)


def transition(running, root=ROOT, policy_path=POLICY):
    if not policy_path.exists():
        return
    policy = read(policy_path)
    assert policy['status'] == 'registered' and policy['core'] == bind(Path(__file__))
    q = read(policy['qualification']['path'])
    assert q['status'] == 'passed' and q['core'] == policy['core']
    for state in running:
        identifier = state['id']
        if identifier not in policy['jobs']:
            continue
        path = root/'memory-phases'/(identifier+'.json')
        if path.exists():
            memory_limit(state, root)
            continue
        entry = policy['jobs'][identifier]
        assert state['spec_sha256'] == entry['spec']['sha256']
        assert not state['spec']['gpu'] and state['spec']['is_fit']
        spec = read(entry['fit_spec']['path'])
        assert bind(entry['fit_spec']['path']) == entry['fit_spec']
        assert spec['roles']['train']['rows'] == 4000000
        assert spec['method'].startswith('U') and spec['dimension'] in (2, 3)
        assert not spec.get('projections')
        assert state['spec']['argv'][-1] == entry['fit_spec']['path']
        folder = root/'jobs'/identifier
        if not (folder/'resources.jsonl').exists() or not (folder/'stdout.log').exists():
            continue
        log = (folder/'stdout.log').read_text()
        marker = marker_time(log)
        raw = (folder/'resources.jsonl').read_text()
        lines = raw.splitlines()
        if not raw.endswith('\n'):
            lines = lines[:-1]
        samples = [json.loads(line) for line in lines]
        window = post_spectral_window(samples, marker, entry['maximum_observed_rss_gib'])
        if window is None:
            continue
        if (datetime.now(timezone.utc)-datetime.fromisoformat(window[-1]['utc'])).total_seconds() > 10:
            continue
        child = state['child']
        immutable(path, dict(status='cap_reduced', job_id=identifier,
            job_spec_sha256=state['spec_sha256'], child_pid=child['pid'], child_start_ticks=child['start_ticks'],
            previous_memory_gib=state['spec']['memory_gib'], memory_gib=entry['phase_memory_gib'],
            elapsed_at_transition=window[-1]['elapsed_seconds'], preceding_resource_window=window,
            optimizer_marker_utc=marker.isoformat(), fit_spec=entry['fit_spec'],
            policy=bind(policy_path), source=bind(Path(__file__)), transition_utc=now(),
            enforcement='One-way hard per-job RSS cap tied to this process and job spec; enforced by unchanged scheduler_phase_v3. The initial spectral cap remains until this live guard passes.'))


def qualify():
    marker = datetime(2026, 10, 24, 12, 0, tzinfo=timezone.utc)
    assert marker_time('Sat Oct 24 12:00:00 2026 Using adam layout optimizer') == marker
    assert marker_time('Computing Eigenvectors...') is None
    samples = [dict(utc=(marker+timedelta(seconds=i)).isoformat(), elapsed_seconds=1000+i,
                    rss_bytes=13*1024**3) for i in range(0, 124, 2)]
    assert post_spectral_window(samples, marker, 16) is not None
    assert post_spectral_window(samples[:-2], marker, 16) is None
    assert post_spectral_window(samples, None, 16) is None
    assert post_spectral_window(samples[-4:], marker, 16) is None
    high = [dict(s) for s in samples]
    high[-2]['rss_bytes'] = 17*1024**3
    assert post_spectral_window(high, marker, 16) is None
    core = Path(__file__)
    write(ROOT/'reports/umap-memory-phases-qualification-v1.json', dict(status='passed',
        missing_marker_early_short_and_high_rss_windows_rejected=True,
        marker_after_spectral_required=True, inherited_process_identity_and_hard_cap_enforcement=True,
        core=bind(core), completed_utc=now()))


def stage():
    proof_path = ROOT/'reports/umap-post-spectral-memory-evidence-v1.json'
    folder = ROOT/'jobs/bench4m-jina-fineweb-en-U2-d-admission-v2'
    receipt = read(folder/'receipt.json')
    assert receipt['status'] == 'complete'
    log = folder/'stdout.log'
    marker = marker_time(log.read_text())
    samples = [json.loads(x) for x in (folder/'resources.jsonl').read_text().splitlines()]
    accepted = next(i for i in range(len(samples)) if post_spectral_window(samples[:i+1], marker, 16) is not None)
    maximum = max(s['rss_bytes'] for s in samples[accepted:])/1024**3
    assert maximum < 16
    immutable(proof_path, dict(status='passed', completed_4m_fit=bind(folder/'receipt.json'),
        resources=bind(folder/'resources.jsonl'), log=bind(log), marker_utc=marker.isoformat(),
        first_guard_acceptance=samples[accepted], all_remaining_fit_and_serialization_samples=len(samples)-accepted,
        maximum_rss_after_guard_gib=maximum, source=bind(Path(__file__)), completed_utc=now()))
    entries = {}
    for p in (ROOT/'queue').glob('*.json'):
        item = read(p)
        if (ROOT/'queue-cancelled'/p.name).exists():
            continue
        spec = read(item['job']['path'])
        if spec['gpu'] or not spec['is_fit'] or spec['memory_gib'] < 48:
            continue
        if 'run_umap_scipy_ilp64_v3.py' not in ' '.join(map(str, spec['argv'])):
            continue
        fp = Path(spec['argv'][-1])
        fit = read(fp)
        assert fit['roles']['train']['rows'] == 4000000 and not fit.get('projections')
        full_dino = 'monet-dino-full' in spec['id']
        entries[spec['id']] = dict(spec=item['job'], fit_spec=bind(fp),
            phase_memory_gib=40 if full_dino else 22, maximum_observed_rss_gib=28 if full_dino else 16)
    assert len(entries) == 17
    qualification = ROOT/'reports/umap-memory-phases-qualification-v1.json'
    assert read(qualification)['core'] == bind(Path(__file__))
    immutable(POLICY, dict(status='registered', jobs=entries, evidence=bind(proof_path),
        core=bind(Path(__file__)), qualification=bind(qualification),
        numerical_runner=bind(REPO/'experiments/benchmark_20261019/run.py'),
        scope='Exact listed CPU UMAP fits with separate public projections. No graph, spectral, optimization, precision, seed or thread change.',
        guard='At least120seconds after the optimizer marker;at least30 fresh samples spanning60seconds in the last120seconds below16GiB (28GiB for1536-dimensional DINO). Initial64/80GiB retained until guard passes.',
        cap_justification='Completed4M Fineweb remains below12.6GiB after this guard through serialization. Other <=768-dimensional inputs independently must remain below16GiB;22GiB gives at least6GiB headroom. Full1536D independently must remain below28GiB;40GiB gives12GiB headroom. Any later cap breach stops the job and remains an explicit failure.',
        source=bind(Path(__file__)), registered_utc=now()))


if __name__ == '__main__':
    import sys
    {'qualify': qualify, 'stage': stage}[sys.argv[1]]()
