"""One conservative 80-to-64 GiB transition for the observed DINO optimizer."""
from .common import *
from .umap_memory_phases import transition, post_spectral_window, marker_time
from .memory_phases import memory_limit
from .scheduler import alive
from datetime import timedelta
import copy
import tempfile


IDENTIFIER = 'bench4m-monet-dino-full-U2-n60-admission-v2-time-v3'
POLICY = ROOT/'registrations/dino-umap-middle-memory-phase-v1.json'
QUAL = ROOT/'reports/dino-umap-middle-memory-qualification-v1.json'


def run():
    original_path = ROOT/'registrations/umap-memory-phases-bindings-v2.json'
    original = read(original_path); entry = copy.deepcopy(original['jobs'][IDENTIFIER])
    assert entry['phase_memory_gib'] == 40 and entry['maximum_observed_rss_gib'] == 28
    state = read(ROOT/'jobs'/IDENTIFIER/'state.json')
    assert state['status'] == 'running' and alive(state['child'])
    assert state['spec']['memory_gib'] == 80 and state['spec_sha256'] == entry['spec']['sha256']
    assert not (ROOT/'memory-phases'/(IDENTIFIER+'.json')).exists()
    assert bind(entry['spec']['path']) == entry['spec'] and bind(entry['fit_spec']['path']) == entry['fit_spec']
    fit = read(entry['fit_spec']['path'])
    assert not fit.get('projections') and fit['roles']['train']['rows'] == 4000000
    log = ROOT/'jobs'/IDENTIFIER/'stdout.log'; marker = marker_time(log.read_text())
    assert marker is not None and datetime.now(timezone.utc)-marker > timedelta(minutes=20)
    resource = ROOT/'jobs'/IDENTIFIER/'resources.jsonl'; raw = resource.read_text(); lines = raw.splitlines()
    if not raw.endswith('\n'): lines = lines[:-1]
    samples = [json.loads(line) for line in lines]
    window = post_spectral_window(samples, marker, 52)
    assert window is not None and post_spectral_window(samples, marker, 28) is None
    assert (datetime.now(timezone.utc)-datetime.fromisoformat(window[-1]['utc'])).total_seconds() < 10
    # Stronger one-time evidence than the inherited minimum guard: the most
    # recent ten optimizer minutes must also stay below the same 52 GiB bound.
    end = datetime.fromisoformat(samples[-1]['utc'])
    recent = [s for s in samples if datetime.fromisoformat(s['utc']) >= end-timedelta(minutes=10)]
    assert len(recent) >= 120 and end-datetime.fromisoformat(recent[0]['utc']) >= timedelta(minutes=9)
    assert all(datetime.fromisoformat(s['utc']) >= marker for s in recent)
    maximum = max(s['rss_bytes'] for s in recent)/1024**3; assert maximum <= 52
    entry.update(phase_memory_gib=64, maximum_observed_rss_gib=52)
    immutable(POLICY, dict(status='registered', core=original['core'], qualification=original['qualification'],
        numerical_runner=original['numerical_runner'], jobs={IDENTIFIER: entry}, original_policy=bind(original_path),
        source=bind(Path(__file__)), observed_optimizer_marker=marker.isoformat(), observed_resource_window=window,
        preceding_ten_minute_samples=recent, observed_ten_minute_maximum_rss_gib=maximum,
        observed_cap_headroom_gib=64-maximum, cap_headroom_at_guard_threshold_gib=12,
        scope='This currently running process only; no future DINO fit is automatically admitted.',
        reason='The full 1536D DINO optimizer exceeds the original 28 GiB guard for a 40 GiB cap. After at least twenty observed optimizer minutes and a fresh ten-minute window, retain a conservative 64 GiB hard cap with at least 12 GiB headroom at the 52 GiB guard. The benchmark has no inline public projections; saved layout serialization and input hashing remain in its unchanged runner.',
        smaller_original_guard_not_waived=True, one_way_enforced_cap=True,
        future_rss_growth_policy='The unchanged scheduler stops and records any later 64 GiB breach; this is not a guarantee of future memory use.',
        registered_utc=now()))
    stamp = datetime.now(timezone.utc).replace(microsecond=0); synthetic_marker = stamp-timedelta(seconds=300)
    with tempfile.TemporaryDirectory(dir=ROOT/'data') as directory:
        root = Path(directory); folder = root/'jobs'/IDENTIFIER; folder.mkdir(parents=True)
        synthetic = [dict(utc=(stamp-timedelta(seconds=120-i)).isoformat(), elapsed_seconds=1000+i,
            rss_bytes=51*1024**3) for i in range(0, 121, 2)]
        (folder/'stdout.log').write_text(synthetic_marker.strftime('%a %b %d %H:%M:%S %Y')+' Using adam layout optimizer\n')
        (folder/'resources.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in synthetic))
        assert post_spectral_window(synthetic, synthetic_marker, 28) is None
        high = [dict(s) for s in synthetic]; high[-1]['rss_bytes'] = 53*1024**3
        assert post_spectral_window(high, synthetic_marker, 52) is None
        assert post_spectral_window(synthetic[-4:], synthetic_marker, 52) is None
        assert post_spectral_window(synthetic, None, 52) is None
        transition([state], root=root, policy_path=POLICY); assert memory_limit(state, root) == 64
        for key in ['pid', 'start_ticks']:
            altered = copy.deepcopy(state); altered['child'][key] += 1
            try: memory_limit(altered, root)
            except AssertionError: pass
            else: raise AssertionError('Changed process identity accepted')
        altered = copy.deepcopy(state); altered['spec_sha256'] = 'different'
        try: memory_limit(altered, root)
        except AssertionError: pass
        else: raise AssertionError('Changed job spec accepted')
    immutable(QUAL, dict(status='passed', policy=bind(POLICY), source=bind(Path(__file__)),
        unchanged_transition_core=original['core'], existing_guard_qualification=original['qualification'],
        actual_canonical_spec_and_fit_contract_fixture=True,
        above28_below52_window_accepts_64=True, above52_window_rejected=True,
        missing_marker_and_short_window_rejected=True, wrong_spec_pid_and_start_ticks_rejected=True,
        actual_live_window=window, observed_ten_minute_maximum_rss_gib=maximum, completed_utc=now()))
    current = read(ROOT/'jobs'/IDENTIFIER/'state.json')
    assert current['status'] == 'running' and current['child'] == state['child'] and alive(current['child'])
    transition([current], policy_path=POLICY)
    assert memory_limit(current) == 64
    phase = ROOT/'memory-phases'/(IDENTIFIER+'.json')
    immutable(ROOT/'reports/dino-umap-middle-memory-transition-v1.json', dict(status='complete',
        qualification=bind(QUAL), phase=bind(phase), previous_hard_cap_gib=80, current_hard_cap_gib=64,
        observed_cap_headroom_gib=64-maximum, all_numerical_jobs_uninterrupted=True,
        original_smaller_guard_not_waived=True, queue_controller_unchanged=True, completed_utc=now()))
    print('DINO optimizer transitioned 80 to 64 GiB; ten-minute observed maximum', maximum, 'GiB', flush=True)


if __name__ == '__main__': run()
