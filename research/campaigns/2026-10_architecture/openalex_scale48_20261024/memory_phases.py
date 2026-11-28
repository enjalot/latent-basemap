"""Audited one-way neural memory-cap transition; numerical runners unchanged."""
from .common import *

POLICY = ROOT/'registrations/neural-memory-phases-v1.json'


def memory_limit(state, root=ROOT):
    """The phase limit is enforced, not merely a smaller scheduling estimate."""
    default = state['spec']['memory_gib']
    path = root/'memory-phases'/(state['id']+'.json')
    if not path.exists():
        return default
    record = read(path)
    child = state.get('child', {})
    assert record['job_spec_sha256'] == state['spec_sha256']
    assert record['child_pid'] == child['pid'] and record['child_start_ticks'] == child['start_ticks']
    assert record['status'] == 'cap_reduced' and 0 < record['memory_gib'] <= default
    return record['memory_gib']


def qualified_window(samples, *, minimum_elapsed=300, maximum_rss_gib=8):
    if not samples or samples[-1]['elapsed_seconds'] < minimum_elapsed:
        return None
    end = samples[-1]['elapsed_seconds']
    window = [s for s in samples if s['elapsed_seconds'] >= end-120]
    if len(window) < 30 or end-window[0]['elapsed_seconds'] < 60:
        return None
    if max(s['rss_bytes'] for s in window) > maximum_rss_gib*1024**3:
        return None
    return [dict(utc=s['utc'], elapsed_seconds=s['elapsed_seconds'], rss_bytes=s['rss_bytes']) for s in window]


def transition(running, root=ROOT, policy_path=POLICY):
    policy = read(policy_path)
    assert policy['status'] == 'registered'
    assert policy['core'] == bind(Path(__file__))
    qualification = read(policy['qualification']['path'])
    assert qualification['status'] == 'passed' and qualification['core'] == policy['core']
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
        assert state['spec']['gpu'] and state['spec']['is_fit']
        folder = root/'jobs'/identifier
        sample_path = folder/'resources.jsonl'
        if not sample_path.exists():
            continue
        # The producer appends complete lines. Ignore a concurrent partial line.
        raw = sample_path.read_text()
        lines = raw.splitlines()
        if not raw.endswith('\n'):
            lines = lines[:-1]
        samples = [json.loads(line) for line in lines]
        window = qualified_window(samples)
        if window is None:
            continue
        if (datetime.now(timezone.utc)-datetime.fromisoformat(window[-1]['utc'])).total_seconds() > 10:
            continue
        with (folder/'stdout.log').open() as handle:
            head = handle.read(32000)
        if "'x_residency': 'device_fp16'" not in head or 'Starting training with balanced batches' not in head:
            continue
        fit_spec = read(entry['fit_spec']['path'])
        assert bind(entry['fit_spec']['path']) == entry['fit_spec']
        binding_path = Path(fit_spec['output_dir'])/'fit_binding.json'
        if not binding_path.exists():
            continue
        binding = read(binding_path)
        assert binding['train_rows'] == 4000000 and binding['dimension'] in (2, 3)
        assert binding['constructor']['gpu_resident_data'] is True
        assert binding['runner_source_sha256'] == policy['numerical_runner']['sha256']
        child = state['child']
        immutable(path, dict(status='cap_reduced', job_id=identifier,
            job_spec_sha256=state['spec_sha256'], child_pid=child['pid'], child_start_ticks=child['start_ticks'],
            previous_memory_gib=state['spec']['memory_gib'], memory_gib=entry['phase_memory_gib'],
            elapsed_at_transition=window[-1]['elapsed_seconds'], preceding_resource_window=window,
            device_resident_training_marker=True, fit_binding=bind(binding_path),
            policy=bind(policy_path), source=bind(Path(__file__)), transition_utc=now(),
            enforcement='One-way hard per-job RSS cap reduction for this process identity; enforced by scheduler_phase_v3. Aggregate reservation and20GiBavailable-memory floor remain enforced.'))


def qualify():
    import tempfile
    samples=[dict(utc=now(), elapsed_seconds=float(i), rss_bytes=2*1024**3) for i in range(0, 302, 2)]
    assert qualified_window(samples) is not None
    assert qualified_window(samples[:-1]) is None
    assert qualified_window(samples[-4:]) is None
    changed=[dict(s) for s in samples]
    changed[-2]['rss_bytes']=9*1024**3
    assert qualified_window(changed) is None
    with tempfile.TemporaryDirectory(dir=ROOT/'data') as directory:
        root=Path(directory)
        state=dict(id='fixture',spec=dict(memory_gib=38),spec_sha256='original',child=dict(pid=123,start_ticks=456))
        assert memory_limit(state,root)==38
        record=dict(status='cap_reduced',job_spec_sha256='original',child_pid=123,child_start_ticks=456,memory_gib=16)
        write(root/'memory-phases/fixture.json',record)
        assert memory_limit(state,root)==16
        for key,value in [('job_spec_sha256','changed'),('child_pid',124),('child_start_ticks',457),('memory_gib',39)]:
            write(root/'memory-phases/fixture.json',{**record,key:value})
            try:
                memory_limit(state,root)
            except AssertionError:
                pass
            else:
                raise AssertionError(('unsafe phase proof accepted',key))
    write(ROOT/'reports/neural-memory-phases-qualification-v1.json',dict(status='passed',
        first_five_minutes_rejected=True,short_or_high_memory_window_rejected=True,
        unqualified_job_keeps_full_cap=True,accepted_phase_is_one_way_hard_cap=True,
        wrong_spec_pid_start_time_and_cap_increase_rejected=True,core=bind(Path(__file__)),completed_utc=now()))
    print('MEMORY PHASES QUALIFIED',flush=True)


if __name__=='__main__':
    qualify()
