"""Independent CPU audit of immutable production milestones, never mutable rolling files."""
from pathlib import Path
import hashlib
import json
import os
import signal
import sys
import time
import traceback

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
CODE = C/'nce-kernel-noise-training-code-v1'
OUT = C/'nce-kernel-noise-checkpoint-audit-v1'
sys.path.insert(0,str(CODE))
from common import STUDY, cases, binding, qualify, guard, read, write_json, sha256, now


def audit_saved(saved, expected):
    import torch
    groups,states = saved['optimizer']['param_groups'],saved['optimizer']['state']
    assert len(groups)==2 and len(groups[1]['params'])==1
    model_ids,eta_ids = groups[0]['params'],groups[1]['params']
    assert set(model_ids).isdisjoint(eta_ids) and set(states)==set(model_ids+eta_ids)
    assert {int(states[i]['step']) for i in model_ids}=={300000+expected}
    assert {int(states[i]['step']) for i in eta_ids}=={expected}
    assert groups[0]['lr']==.0003 and groups[0]['weight_decay']==.01
    assert groups[1]['lr']==.001 and groups[1]['weight_decay']==0
    assert saved['completed_additional']==expected and saved['additional_overflows']>=0
    assert saved['eta'].shape==torch.Size([]) and torch.isfinite(saved['eta'])
    for tensor in saved['model'].values():
        assert torch.isfinite(tensor).all()
    for v in states.values():
        for tensor in v.values():
            if isinstance(tensor,torch.Tensor):
                assert torch.isfinite(tensor).all()
        assert torch.all(v['exp_avg_sq']>=0)
    assert saved['scaler']['scale']>0 and saved['generator'].numel()>0
    assert saved['cpu_rng'].numel()>0 and len(saved['cuda_rng'])==1
    return {'all_model_parameter_optimizer_steps':300000+expected,'normalizer_optimizer_step':expected,
        'all_model_and_optimizer_values_finite':True,'normalizer':float(saved['eta']),
        'additional_AMP_overflow_retries':saved['additional_overflows'],'AMP_scale':saved['scaler']['scale'],
        'model_parameter_groups':len(groups),'optimizer_model_parameters':len(model_ids),
        'CPU_and_CUDA_and_sampling_RNG_states_present':True}


def run():
    import torch
    from state import digest
    from threadpoolctl import threadpool_limits
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    qualify(False)
    assert sha256(CODE/'manifest.json')==read(OUT/'contract.json')['production_manifest_sha256']
    started=time.monotonic()
    with threadpool_limits(limits=2):
        # Independent audit-code check on a preserved already-qualified split checkpoint.
        split=C/'nce-kernel-noise-cuda-v1/2d-native-low/split2.pt'
        saved=torch.load(split,map_location='cpu',weights_only=False)
        fixture=audit_saved(saved,2)
        write_json(OUT/'qualification.json',{'status':'passed','utc':now(),'split2_sha256':sha256(split),'checks':fixture})
        del saved
        completed={}
        while len(completed)<16:
            guard()
            for case in cases():
                for milestone in [50000,100000]:
                    key=f'{case["name"]}-u{milestone:06d}'
                    folder=STUDY/'fits'/case['name']/f'u{milestone:06d}'
                    if key in completed or not (folder/'complete.json').exists():
                        continue
                    guard()
                    receipt=read(folder/'complete.json')
                    assert receipt['binding']==binding(case)
                    path=folder/'checkpoint.pt'
                    assert sha256(path)==receipt['checkpoint_sha256']==receipt['files']['checkpoint.pt']
                    saved=torch.load(path,map_location='cpu',weights_only=False)
                    assert saved['binding']==receipt['binding']
                    checks=audit_saved(saved,milestone)
                    actual=digest(saved)
                    assert actual==receipt['typed_state_sha256']
                    completed[key]={'status':'passed','utc':now(),'case':case,'milestone':milestone,
                        'checks':checks,'receipt_sha256':sha256(folder/'complete.json'),
                        'checkpoint_sha256':sha256(path),'typed_state_sha256':actual,
                        'audit_source_sha256':sha256(Path(__file__)),'GPU_used':False,'final_test_queries_used':False}
                    write_json(OUT/f'{key}.json',completed[key])
                    write_json(OUT/'progress.json',{'utc':now(),'completed':len(completed),'total':16,'latest':key})
                    del saved
            if (STUDY/'fit-error.json').exists():
                raise RuntimeError('Production fit incomplete; completed checkpoint audits retained')
            if len(completed)<16:
                time.sleep(5)
        write_json(OUT/'complete.json',{'status':'passed','utc':now(),'all16_immutable_milestones':completed,
            'seconds_including_wait':time.monotonic()-started,'GPU_used':False,'final_test_queries_used':False})


if __name__=='__main__':
    def interrupt(*unused):
        raise InterruptedError('Own checkpoint audit interrupted')
    signal.signal(signal.SIGTERM,interrupt)
    signal.signal(signal.SIGINT,interrupt)
    try:
        run()
    except BaseException:
        write_json(OUT/'error.json',{'status':'incomplete','utc':now(),'traceback':traceback.format_exc(),
            'prior_audits_retained':True,'GPU_used':False,'final_test_queries_used':False})
        raise
