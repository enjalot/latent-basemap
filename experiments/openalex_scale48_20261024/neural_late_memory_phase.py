"""One measured late-phase hard-cap reduction for the active Fineweb N2 fit."""
from .common import *
from .memory_phases import memory_limit,qualified_window
from .scheduler_phase_v3 import admission_lock,alive
import tempfile


NAME='bench4m-jina-fineweb-en-N2-memory-v2'
REFERENCE='bench4m-openalex-denseon-N3-priority-v3'
REG=ROOT/'registrations/fineweb-neural-late-memory-v1.json'
QUAL=ROOT/'reports/fineweb-neural-late-memory-qualification-v1.json'
OUT=ROOT/'reports/fineweb-neural-late-memory-transition-v1.json'
TARGET=10


def samples(path):
    raw=Path(path).read_text();lines=raw.splitlines()
    if not raw.endswith('\n'):lines=lines[:-1]
    return [json.loads(line) for line in lines]


def run():
    reference_folder=ROOT/'jobs'/REFERENCE
    receipt=read(reference_folder/'receipt.json');assert receipt['status']=='complete'
    review=ROOT/'benchmarks/openalex-denseon/4m/N3/review.json'
    assert read(review)['status']=='passed'
    prior_phase=read(ROOT/'memory-phases'/(REFERENCE+'.json'))
    reference_binding=read(prior_phase['fit_binding']['path'])
    assert bind(prior_phase['fit_binding']['path'])==prior_phase['fit_binding']
    history=[x for x in samples(reference_folder/'resources.jsonl') if x['elapsed_seconds']>=300]
    assert len(history)>1000 and history[-1]['elapsed_seconds']>=receipt['wall_seconds']-10
    assert max(x['rss_bytes'] for x in history)<4*1024**3
    with tempfile.TemporaryDirectory(dir=ROOT/'data',prefix='late-phase-') as temp:
        root=Path(temp);state=dict(id='fixture',spec=dict(memory_gib=38),spec_sha256='same',child=dict(pid=123,start_ticks=456))
        original=dict(status='cap_reduced',job_spec_sha256='same',child_pid=123,child_start_ticks=456,memory_gib=16)
        write(root/'memory-phases/fixture.json',original);assert memory_limit(state,root)==16
        reduced=dict(original,memory_gib=TARGET,previous_memory_gib=16)
        write(root/'memory-phases/fixture.json',reduced);assert memory_limit(state,root)==TARGET
        for key,value in [('job_spec_sha256','other'),('child_pid',124),('child_start_ticks',457)]:
            write(root/'memory-phases/fixture.json',dict(reduced,**{key:value}))
            try:memory_limit(state,root)
            except AssertionError:pass
            else:raise AssertionError('Mismatched identity accepted')
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),
        enforcement_core=bind(Path(__file__).with_name('memory_phases.py')),
        same_process_sixteen_to_ten_hard_cap_checked=True,wrong_spec_pid_start_rejected=True,
        historical_completed_fit=bind(reference_folder/'receipt.json'),historical_review=bind(review),
        full_post_initialization_samples=bind(reference_folder/'resources.jsonl'),
        post300_peak_rss_bytes=max(x['rss_bytes'] for x in history),historical_samples=len(history),
        all_other_resource_limits_unchanged=True,completed_utc=now()))
    with admission_lock(ROOT):
        folder=ROOT/'jobs'/NAME;state=read(folder/'state.json')
        assert state['status']=='running' and alive(state['child']) and alive(state['controller'])
        phasepath=ROOT/'memory-phases'/(NAME+'.json');old=read(phasepath);assert memory_limit(state)==16
        binding=read(old['fit_binding']['path']);assert bind(old['fit_binding']['path'])==old['fit_binding']
        assert binding['runner_source_sha256']==reference_binding['runner_source_sha256']
        assert binding['input_dim']==reference_binding['input_dim']==768
        assert binding['train_rows']==reference_binding['train_rows']==4000000
        assert binding['constructor']['gpu_resident_data'] is reference_binding['constructor']['gpu_resident_data'] is True
        for key in ['architecture','hidden_dim','n_layers','batch_size','use_amp','gpu_resident_vram_budget_gb']:
            assert binding['constructor'][key]==reference_binding['constructor'][key]
        assert binding['dimension']==2 and reference_binding['dimension']==3
        live=samples(folder/'resources.jsonl');window=qualified_window(live,minimum_elapsed=3600,maximum_rss_gib=4)
        assert window and (datetime.now(timezone.utc)-datetime.fromisoformat(window[-1]['utc'])).total_seconds()<10
        after300=[x for x in live if x['elapsed_seconds']>=300]
        assert max(x['rss_bytes'] for x in after300)<4*1024**3
        saved=ROOT/'memory-phase-history'/(NAME+'-initial16-v1.json');saved.parent.mkdir(parents=True,exist_ok=True)
        assert not saved.exists();saved.write_bytes(phasepath.read_bytes());assert bind(saved)['sha256']==bind(phasepath)['sha256']
        immutable(REG,dict(status='registered',job=NAME,source=bind(Path(__file__)),qualification=bind(QUAL),
            preserved_previous_phase=bind(saved),fit_binding=old['fit_binding'],reference_fit_binding=prior_phase['fit_binding'],
            spec_sha256=state['spec_sha256'],child_pid=state['child']['pid'],child_start_ticks=state['child']['start_ticks'],
            original_hard_memory_gib=16,new_hard_memory_gib=TARGET,
            active_post300_peak_rss_bytes=max(x['rss_bytes'] for x in after300),preceding_resource_window=window,
            scope='This active Fineweb N2 process only. Same numerical runner,768 input dimensions,4M rows and device-resident architecture as completed N3 evidence. Observed late-phase peak below4GiB;10GiB remains a hard cap. No automatic application to other fits.',
            registered_utc=now()))
        reduced=dict(old,previous_memory_gib=16,memory_gib=TARGET,policy=bind(REG),source=bind(Path(__file__)),
            previous_phase=bind(saved),transition_utc=now(),elapsed_at_transition=window[-1]['elapsed_seconds'],
            preceding_resource_window=window,
            enforcement='Second one-way hard RSS reduction for the same live process. Original phase retained byte-for-byte. Existing scheduler memory_limit enforces10GiB; all other caps and floors remain.')
        assert read(phasepath)==old and alive(state['child']);write(phasepath,reduced)
        assert memory_limit(state)==TARGET
        immutable(OUT,dict(status='complete',registration=bind(REG),qualification=bind(QUAL),
            previous_phase=bind(saved),current_phase=bind(phasepath),
            current_hard_memory_gib=memory_limit(state),numerical_producer_unchanged=True,completed_utc=now()))
    print(json.dumps(dict(job=NAME,hard_cap_gib=TARGET,former_cap_gib=16,
        active_peak_after300_gib=max(x['rss_bytes'] for x in after300)/1024**3,
        completed_N3_peak_after300_gib=max(x['rss_bytes'] for x in history)/1024**3)))


if __name__=='__main__':run()
