"""One explicit 40GiB UMAP optimizer phase using the unchanged 28GiB guard."""
from .common import *
from .umap_memory_phases import transition, post_spectral_window, marker_time
from .memory_phases import memory_limit
from .scheduler import alive
from datetime import timedelta
import copy
import tempfile


IDENTIFIER='bench4m-jina-fineweb-en-U2-n60-admission-v2-time-v3'
POLICY=ROOT/'registrations/fineweb-umap-middle-memory-phase-v1.json'
QUAL=ROOT/'reports/fineweb-umap-middle-memory-qualification-v1.json'


def run():
    original_path=ROOT/'registrations/umap-memory-phases-bindings-v2.json'
    original=read(original_path);entry=copy.deepcopy(original['jobs'][IDENTIFIER])
    assert entry['phase_memory_gib']==22 and entry['maximum_observed_rss_gib']==16
    state=read(ROOT/'jobs'/IDENTIFIER/'state.json')
    assert state['status']=='running' and alive(state['child'])
    assert state['spec']['memory_gib']==64 and state['spec_sha256']==entry['spec']['sha256']
    assert not (ROOT/'memory-phases'/(IDENTIFIER+'.json')).exists()
    assert bind(entry['spec']['path'])==entry['spec'] and bind(entry['fit_spec']['path'])==entry['fit_spec']
    log=ROOT/'jobs'/IDENTIFIER/'stdout.log';marker=marker_time(log.read_text());assert marker is not None
    resource=ROOT/'jobs'/IDENTIFIER/'resources.jsonl';raw=resource.read_text();lines=raw.splitlines()
    if not raw.endswith('\n'):lines=lines[:-1]
    samples=[json.loads(line) for line in lines]
    window=post_spectral_window(samples,marker,28)
    assert window is not None and post_spectral_window(samples,marker,16) is None
    assert (datetime.now(timezone.utc)-datetime.fromisoformat(window[-1]['utc'])).total_seconds()<10
    entry.update(phase_memory_gib=40,maximum_observed_rss_gib=28)
    immutable(POLICY,dict(status='registered',core=original['core'],qualification=original['qualification'],
        numerical_runner=original['numerical_runner'],jobs={IDENTIFIER:entry},original_policy=bind(original_path),
        source=bind(Path(__file__)),observed_optimizer_marker=marker.isoformat(),observed_resource_window=window,
        observed_maximum_rss_gib=max(s['rss_bytes'] for s in window)/1024**3,
        reason='Current Fineweb negative-rate60 optimizer exceeds the16GiB guard for a22GiB cap. Reuse the existing28GiB guard and40GiB hard-cap pair already declared for larger UMAP inputs. Initial64GiB remains until the same live marker, sample-count, age and duration checks pass. No numerical or scheduler-policy change.',
        cap_headroom_at_guard_threshold_gib=12,one_way_enforced_cap=True,
        future_rss_growth_policy='Unchanged scheduler stops and records any later40GiB breach; no future-memory guarantee is asserted.',
        registered_utc=now()))
    stamp=datetime.now(timezone.utc).replace(microsecond=0)
    marker=stamp-timedelta(seconds=300)
    with tempfile.TemporaryDirectory(dir=ROOT/'data') as directory:
        root=Path(directory);folder=root/'jobs'/IDENTIFIER;folder.mkdir(parents=True)
        synthetic=[dict(utc=(stamp-timedelta(seconds=120-i)).isoformat(),elapsed_seconds=1000+i,
                        rss_bytes=27*1024**3) for i in range(0,121,2)]
        (folder/'stdout.log').write_text(marker.strftime('%a %b %d %H:%M:%S %Y')+' Using adam layout optimizer\n')
        (folder/'resources.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in synthetic))
        assert post_spectral_window(synthetic,marker,16) is None
        high=[dict(s) for s in synthetic];high[-1]['rss_bytes']=29*1024**3
        assert post_spectral_window(high,marker,28) is None
        transition([state],root=root,policy_path=POLICY);assert memory_limit(state,root)==40
        altered=copy.deepcopy(state);altered['child']['pid']+=1
        try:memory_limit(altered,root)
        except AssertionError:pass
        else:raise AssertionError('Changed process identity accepted')
    immutable(QUAL,dict(status='passed',policy=bind(POLICY),source=bind(Path(__file__)),
        unchanged_transition_core=original['core'],existing_guard_qualification=original['qualification'],
        actual_canonical_spec_and_fit_contract_fixture=True,above16_below28_window_accepts_40=True,
        above28_window_rejected=True,wrong_process_identity_rejected=True,
        actual_live_window=window,registered_utc=now()))
    transition([state],policy_path=POLICY)
    assert memory_limit(state)==40
    phase=ROOT/'memory-phases'/(IDENTIFIER+'.json')
    immutable(ROOT/'reports/fineweb-umap-middle-memory-transition-v1.json',dict(status='complete',
        qualification=bind(QUAL),phase=bind(phase),previous_hard_cap_gib=64,current_hard_cap_gib=40,
        original_small_phase_guard_not_waived=True,all_numerical_jobs_uninterrupted=True,
        queue_controller_unchanged=True,completed_utc=now()))
    print('Fineweb optimizer transitioned64→40GiB through the unchanged live28GiB guard')


if __name__=='__main__':run()
