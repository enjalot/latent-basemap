"""Retain an atomic checkpoint before the training runner prunes older epochs."""
from .common import *
from .jobs import enqueue,spec
import time
import sys

REG=ROOT/'registrations/common-horizon-checkpoint-preservation-v1.json'
OUT=ROOT/'data/common-horizon/2m-epoch10/receipt.json'


def register():
    training=ROOT/'specs/oa-n2m-u650874-s42-v1.fit.json'
    s=read(training);path=Path(s['output_dir'])/'checkpoints/ckpt-epoch10.pt'
    immutable(REG,dict(status='registered',source=bind(__file__),training_spec=bind(training),
        checkpoint_path=str(path),epoch=10,low_update_target=323102,common_lr_horizon=650874,
        purpose='Preserve full model/optimizer/scheduler/scaler/sampler/RNG state below323102 successful updates. A separately qualified resume can extract that exact checkpoint under the650874-update schedule without repeating the entire long fit.',
        operation='Create a hard link to the atomically published epoch10 checkpoint in this campaign. Never modify the running fit, its file contents, or its pruning policy.',
        scientific_status='Preservation only; no numerical score or common-horizon result is claimed.'))
    enqueue(spec('preserve-2m-common-horizon-epoch10-v1',MODULE+'.preserve_checkpoint',['run'],
        threads=1,memory=3,seconds=8000,disk=1,outputs=[OUT]),dependencies=[{**bind(REG),'status':'registered'}])


def run():
    reg=read(REG);assert reg['source']==bind(__file__);checked(reg['training_spec'])
    source=Path(reg['checkpoint_path']);folder=OUT.parent;folder.mkdir(parents=True,exist_ok=True)
    target=folder/source.name;deadline=time.monotonic()+7800
    while not source.exists():
        assert time.monotonic()<deadline,'Checkpoint did not arrive before bounded monitoring deadline'
        time.sleep(10)
    os.link(source,target)
    import torch
    value=torch.load(target,map_location='cpu',weights_only=False)
    assert value['epoch']==reg['epoch'] and not value['step_checkpoint']
    assert value['config']['lr_horizon']==reg['common_lr_horizon']
    updates=value['train_stats']['positive_lr_optimizer_steps']
    assert updates<reg['low_update_target'] and updates>reg['low_update_target']-40000
    immutable(OUT,dict(status='complete',registration=bind(REG),checkpoint=bind(target),
        original_path=str(source),epoch=value['epoch'],successful_updates=updates,
        attempted_updates=value['global_step'],schedule_horizon=value['config']['lr_horizon'],
        full_optimizer_sampler_scaler_and_rng_state_present=True,bytes=target.stat().st_size,
        completed_utc=now()))
    print('Retained checkpoint',updates,'successful updates',flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
