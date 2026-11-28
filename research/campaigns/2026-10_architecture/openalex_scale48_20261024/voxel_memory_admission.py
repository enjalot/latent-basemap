"""One measured hard-cap reduction for the active reference-only 4M voxel fit."""
from .common import *
from .memory_phases import qualified_window, memory_limit
from .scheduler_phase_v3 import process
import copy
import re
import sys

IDENTIFIER = 'support4m-N3-metis512extruded-s42-cold1000-s42-fit'
QUAL = ROOT/'reports/voxel-memory-admission-qualification-v1.json'
POLICY = ROOT/'registrations/voxel-memory-admission-v1.json'


def assess(state, samples, log, current):
    spec = state['spec']
    if state['id'] != IDENTIFIER or spec['memory_gib'] != 20 or spec['gpu'] or not spec['is_fit']:
        return None
    if spec['argv'][2:4] != [MODULE+'.support_voxel_layout', 'support4m-N3-metis512extruded-s42']:
        return None
    counts = re.findall(r'SUPPORT COLD support4m-N3-metis512extruded-s42-cold1000-s42 (\d+) 512 ', log)
    if not counts or max(map(int, counts)) < 225:
        return None
    window = qualified_window(samples, minimum_elapsed=3600, maximum_rss_gib=2)
    if window is None or max(s['rss_bytes'] for s in samples) > 2*1024**3:
        return None
    if not 0 <= (current-datetime.fromisoformat(window[-1]['utc'])).total_seconds() <= 10:
        return None
    return window


def qualify():
    state = read(ROOT/'jobs'/IDENTIFIER/'state.json'); current = datetime.now(timezone.utc)
    samples = [dict(utc=current.isoformat(), elapsed_seconds=float(i), rss_bytes=1024**3)
               for i in range(3480, 3602, 2)]
    log = 'SUPPORT COLD support4m-N3-metis512extruded-s42-cold1000-s42 225 512 '
    assert assess(state, samples, log, current) is not None
    for key, value in [('gpu', True), ('is_fit', False), ('memory_gib', 19)]:
        bad = copy.deepcopy(state); bad['spec'][key] = value
        assert assess(bad, samples, log, current) is None
    assert assess(dict(state, id='another-fit'), samples, log, current) is None
    assert assess(state, samples[:-1], log, current) is None
    assert assess(state, samples, log.replace('225', '193'), current) is None
    bad = copy.deepcopy(samples); bad[0]['rss_bytes'] = 3*1024**3
    assert assess(state, bad, log, current) is None
    from datetime import timedelta
    assert assess(state, samples, log, current+timedelta(seconds=11)) is None
    immutable(QUAL, dict(status='passed', source=bind(Path(__file__)),
        original_enforcement=bind(Path(__file__).with_name('memory_phases.py')),
        guards='Exact job and argv, CPU fit, original20GiB cap, at least3600s and225 completed roots, all measured RSS<=2GiB, qualified120s window andfresh sample.',
        rejection_fixtures_passed=True, numerical_runner_unchanged=True, completed_utc=now()))


def admit():
    q = read(QUAL); assert q['status'] == 'passed' and q['source'] == bind(Path(__file__))
    folder = ROOT/'jobs'/IDENTIFIER; state = read(folder/'state.json')
    raw = (folder/'resources.jsonl').read_text(); lines = raw.splitlines()
    if not raw.endswith('\n'): lines = lines[:-1]
    samples = [json.loads(line) for line in lines]
    window = assess(state, samples, (folder/'stdout.log').read_text(), datetime.now(timezone.utc))
    assert window is not None and not (folder/'receipt.json').exists()
    child = state['child']; current = process(child['pid'])
    assert current and current['start_ticks'] == child['start_ticks']
    assert memory_limit(state) == 20
    immutable(POLICY, dict(status='registered', source=bind(Path(__file__)), qualification=bind(QUAL),
        job=bind(folder/'spec.json'), child_pid=child['pid'], child_start_ticks=child['start_ticks'],
        previous_memory_gib=20, memory_gib=16, observed_peak_rss_gib=max(s['rss_bytes'] for s in samples)/1024**3,
        reasoning='Keep16GiB as an enforced cap, at least8times the maximum admitted measured RSS. Free4GiB of aggregate reservation so a20GiB graph job can coexist with the64GiB spectral fit. No numerical code, thread allocation or campaign cap changes.',
        registered_utc=now()))
    path = ROOT/'memory-phases'/(IDENTIFIER+'.json')
    immutable(path, dict(status='cap_reduced', job_id=IDENTIFIER, job_spec_sha256=state['spec_sha256'],
        child_pid=child['pid'], child_start_ticks=child['start_ticks'], previous_memory_gib=20, memory_gib=16,
        elapsed_at_transition=window[-1]['elapsed_seconds'], preceding_resource_window=window,
        policy=bind(POLICY), source=bind(Path(__file__)), transition_utc=now(),
        enforcement='One-way hard RSS cap reduction for this exact process; existing scheduler enforces16GiB, the102GiB aggregate cap and20GiB available-memory floor.'))
    assert memory_limit(state) == 16
    print('Active4M voxel fit hard cap reduced20to16GiB; observed peak', read(POLICY)['observed_peak_rss_gib'], flush=True)


if __name__ == '__main__':
    {'qualify': qualify, 'admit': admit}[sys.argv[1]]()
