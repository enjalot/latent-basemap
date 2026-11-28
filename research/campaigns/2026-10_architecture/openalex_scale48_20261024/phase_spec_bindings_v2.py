"""Canonical serialized job-spec bindings for unchanged memory phase guards.

The scheduler hashes json.dumps(spec, sort_keys=True), whereas immutable spec
files use pretty-printed JSON. Keep both provenance hashes and give the phase
guards an actual file whose bytes equal the scheduler's canonical encoding.
"""
from .common import *
from .memory_phases import transition as neural_transition, memory_limit
from .umap_memory_phases import transition as umap_transition
import copy
import tempfile
from datetime import timedelta


POLICIES = {
    'neural': ('neural-memory-phases-v1', 'neural-memory-phases-bindings-v2'),
    'dino': ('dino-neural-memory-policy-v1', 'dino-neural-memory-policy-bindings-v2'),
    'umap': ('umap-memory-phases-v1', 'umap-memory-phases-bindings-v2'),
}


def policy(kind):
    return ROOT/'registrations'/(POLICIES[kind][1]+'.json')


def stage():
    records = []
    for kind, (oldname, newname) in POLICIES.items():
        old = ROOT/'registrations'/(oldname+'.json'); original = read(old)
        new = copy.deepcopy(original)
        for identifier, entry in new['jobs'].items():
            original_file = entry['spec']; assert bind(original_file['path']) == original_file
            spec = read(original_file['path'])
            data = json.dumps(spec, sort_keys=True).encode()
            path = ROOT/'canonical-phase-specs'/(identifier+'.json')
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                assert path.read_bytes() == data
            else:
                path.write_bytes(data)
            assert read(path) == spec
            entry['original_pretty_printed_spec'] = original_file
            entry['spec'] = bind(path)
            assert entry['spec']['sha256'] == hashlib.sha256(data).hexdigest()
            records.append(dict(kind=kind, identifier=identifier, original=original_file,
                                canonical=entry['spec'], numerical_job_unchanged=True))
        new['original_policy'] = bind(old)
        new['binding_adapter'] = bind(Path(__file__))
        new['binding_change'] = 'Same job object, stored using the exact canonical JSON bytes hashed by scheduler_phase_v3. Original file SHA remains separately bound.'
        new['binding_registered_utc'] = now()
        immutable(ROOT/'registrations'/(newname+'.json'), new)
    immutable(ROOT/'reports/phase-spec-binding-audit-v2.json', dict(status='passed', records=records,
        scheduler=bind(Path(__file__).with_name('scheduler_phase_v3.py')),
        original_mismatch='File-byte SHA of indented JSON differs from scheduler canonical-object SHA; original guards rejected before reducing any live cap.',
        source=bind(Path(__file__)), completed_utc=now()))
    print('CANONICAL PHASE SPEC BINDINGS', len(records), flush=True)


def transitions(running):
    neural_transition(running, policy_path=policy('neural'))
    neural_transition(running, policy_path=policy('dino'))
    umap_transition(running, policy_path=policy('umap'))


def qualify():
    for kind in POLICIES:
        p = read(policy(kind))
        assert p['binding_adapter'] == bind(Path(__file__))
        for identifier, entry in p['jobs'].items():
            assert bind(entry['spec']['path']) == entry['spec']
            assert bind(entry['original_pretty_printed_spec']['path']) == entry['original_pretty_printed_spec']
            assert read(entry['spec']['path']) == read(entry['original_pretty_printed_spec']['path'])
    p = read(policy('umap'))
    identifier = 'bench4m-jina-fineweb-en-U2-d-admission-v2'
    entry = p['jobs'][identifier]; spec = read(entry['spec']['path'])
    state = dict(id=identifier, spec=spec, spec_sha256=hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest(),
                 child=dict(pid=123, start_ticks=456))
    stamp = datetime.now(timezone.utc).replace(microsecond=0)
    with tempfile.TemporaryDirectory(dir=ROOT/'data') as folder:
        root = Path(folder); job = root/'jobs'/identifier; job.mkdir(parents=True)
        samples = [dict(utc=(stamp-timedelta(seconds=120-i)).isoformat(), elapsed_seconds=1000+i,
                        rss_bytes=13*1024**3) for i in range(0, 121, 2)]
        (job/'resources.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in samples))
        marker = (stamp-timedelta(seconds=300)).strftime('%a %b %d %H:%M:%S %Y')
        (job/'stdout.log').write_text(marker+' Using adam layout optimizer\n')
        try:
            umap_transition([state], root=root, policy_path=ROOT/'registrations/umap-memory-phases-v1.json')
        except AssertionError:
            pass
        else:
            raise AssertionError('Original file-vs-canonical binding mismatch did not reproduce')
        umap_transition([state], root=root, policy_path=policy('umap'))
        assert memory_limit(state, root) == 22
        phase = read(root/'memory-phases'/(identifier+'.json'))
        assert phase['job_spec_sha256'] == state['spec_sha256']
        assert phase['child_pid'] == 123 and phase['child_start_ticks'] == 456
        # Existing one-way transitions still verify process identity on replay.
        umap_transition([state], root=root, policy_path=policy('umap'))
        changed = copy.deepcopy(state); changed['child']['pid'] += 1
        try:
            umap_transition([changed], root=root, policy_path=policy('umap'))
        except AssertionError:
            pass
        else:
            raise AssertionError('Changed process identity was accepted')
    write(ROOT/'reports/phase-spec-binding-qualification-v2.json', dict(status='passed',
        all_policy_objects_identical_to_original_specs=True, original_hash_mismatch_reproduced=True,
        real_umap_job_spec_full_transition_fixture_passed=True, canonical_identity_retained_in_phase=True,
        wrong_process_identity_rejected=True, unchanged_guard_and_hard_enforcement=True,
        policies={k: bind(policy(k)) for k in POLICIES}, source=bind(Path(__file__)), completed_utc=now()))


if __name__ == '__main__':
    import sys
    {'stage': stage, 'qualify': qualify}[sys.argv[1]]()
