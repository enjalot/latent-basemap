"""Retire only a superseded full state after a verified safe-stop continuation."""
from .common import *
from .scheduler_v3 import admission_lock, alive
import resource
import sys


def run(name):
    import torch
    torch.set_num_threads(1)
    before = resource.getrusage(resource.RUSAGE_SELF)
    resume_path = ROOT/'registrations'/f'{name}-safe-resume-v2.json'
    resume = read(resume_path)
    original_job = checked(resume['original_job'])
    original = read(original_job)
    assert original['status'] == 'failed' and original['returncode'] == 124
    retained = checked({k: resume['checkpoint'][k] for k in ['path', 'sha256']})
    out = SECONDARY/'fits'/name
    assert name == resume['cell'] and out.parent == SECONDARY/'fits'
    with admission_lock(ROOT):
        for p in (ROOT/'jobs').glob('*/state.json'):
            state = read(p)
            if name in p.parent.name:
                assert not (state.get('status') == 'running' and
                            (alive(state.get('controller', {})) or alive(state.get('child', {}))))
        identity = read(checked(resume['identity']))
        checkpoint = torch.load(retained, map_location='cpu', weights_only=False)
        stats = checkpoint['train_stats']
        assert checkpoint['step_checkpoint'] and checkpoint['card012_identity'] == identity
        assert stats['uc_safe_stop_requested']
        assert stats['positive_lr_optimizer_steps'] == resume['start_successful_updates']
        assert stats['uc_last_counted_update'] == resume['start_successful_updates']
        assert all(k in checkpoint for k in resume['complete_state_fields'])
        for binding in resume['preexisting_scientific_exports']:
            checked(binding)
        candidates = [p for p in out.glob('ckpt-step*.pt')
                      if int(p.stem.split('step')[1]) < resume['start_successful_updates']]
        assert candidates, 'No superseded rolling full state to retire'
        retired = [dict(**bind(p), bytes=p.stat().st_size,
                        allocated_bytes=p.stat().st_blocks*512,
                        successful_updates=int(p.stem.split('step')[1])) for p in candidates]
        assert all(p.stat().st_nlink == 1 for p in candidates)
        # No registered continuation consumes an older state. Its inference
        # exports and learning-curve records remain byte-identical.
        for p in (ROOT/'registrations').glob('*safe-resume*.json'):
            registered = read(p).get('checkpoint', {}).get('path')
            assert registered not in {str(p) for p in candidates}
        manifest = ROOT/'retentions'/f'{name}-rolling-state-retirement-v1.json'
        immutable(manifest, dict(status='registered', created_utc=now(), source=bind(__file__),
            continuation=bind(resume_path), retained_checkpoint=resume['checkpoint'],
            retired_full_states=retired, preserved_exports=resume['preexisting_scientific_exports'],
            reason='A newer verified full safe-stop state supersedes these rolling optimizer states. '
                   'All registered inference exports, learning curves and the exact continuation input remain.',
            recoverability='Older full optimizer states are retired, not archived. The latest exact resume state remains.'))
        for binding in retired:
            checked({k: binding[k] for k in ['path', 'sha256']}).unlink()
        checked({k: resume['checkpoint'][k] for k in ['path', 'sha256']})
        for binding in resume['preexisting_scientific_exports']:
            checked(binding)
        receipt = dict(status='complete', completed_utc=now(), registration=bind(manifest),
                       bytes_reclaimed=sum(x['allocated_bytes'] for x in retired),
                       latest_state_verified=True, scientific_exports_unchanged=True)
        immutable(ROOT/'audits'/f'{name}-rolling-state-retirement-v1.json', receipt)
    after = resource.getrusage(resource.RUSAGE_SELF)
    write(ROOT/'accounting'/f'{name}-rolling-state-retirement-v1.json',
          dict(id=f'{name}-rolling-state-retirement-v1', card='shared', category='preparation',
               cpu_seconds=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime+1,
               gpu_stage_seconds=0, updated_utc=now()))
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    run(sys.argv[1])
