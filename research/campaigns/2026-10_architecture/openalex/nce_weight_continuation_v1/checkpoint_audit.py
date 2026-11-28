"""Independent CPU inspection of immutable continued NCE checkpoints and Adam counters."""
import math
from common import *


def typed_digest(value):
    import torch
    h=hashlib.sha256()
    def visit(item):
        h.update(type(item).__name__.encode()+b':')
        if isinstance(item,torch.Tensor):
            a=item.detach().cpu().contiguous().numpy()
            h.update(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes())
        elif isinstance(item,dict):
            for key in sorted(item,key=repr):visit(key);visit(item[key])
        elif isinstance(item,(tuple,list)):
            h.update(str(len(item)).encode()+b':')
            for v in item:visit(v)
        else:h.update(json.dumps(item,allow_nan=False).encode()+b';')
    visit(value)
    return h.hexdigest()


def audit_saved(saved,expected):
    import torch
    groups,states=saved['optimizer']['param_groups'],saved['optimizer']['state']
    assert [len(g['params']) for g in groups]==[12,1]
    original,eta=(g['params'] for g in groups)
    ids=original+eta
    assert len(set(ids))==13 and set(states)==set(ids)
    assert {int(states[i]['step']) for i in original}=={300000+expected}
    assert {int(states[i]['step']) for i in eta}=={expected}
    for g,lr,wd in [(0,.0003,.01),(1,.001,0.)]:
        assert groups[g]['lr']==lr and groups[g]['weight_decay']==wd
    assert saved['completed_additional']==expected and saved['additional_overflows']>=0
    assert saved['eta'].shape==torch.Size([]) and torch.isfinite(saved['eta'])
    assert len(saved['model'])==12
    for tensor in saved['model'].values():assert torch.isfinite(tensor).all()
    for row in states.values():
        for tensor in row.values():
            if isinstance(tensor,torch.Tensor):assert torch.isfinite(tensor).all()
        assert torch.all(row['exp_avg_sq']>=0)
    assert math.isfinite(saved['scaler']['scale']) and saved['scaler']['scale']>0
    assert saved['generator'].numel()>0 and saved['cpu_rng'].numel()>0 and len(saved['cuda_rng'])==1
    return {'original_model_optimizer_step':300000+expected,'study_additional_updates':expected-100000,
            'normalizer_optimizer_step':expected,'all_model_and_optimizer_values_finite':True,
            'additional_AMP_overflow_retries':saved['additional_overflows'],'AMP_scale':saved['scaler']['scale'],
            'all_CPU_CUDA_and_sampling_RNG_states_present':True}


def audit_milestone(folder,case):
    import torch
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(2)
    guard();receipt=read(folder/'complete.json')
    assert receipt['binding']==binding(case)
    path=folder/'checkpoint.pt'
    assert sha256(path)==receipt['checkpoint_sha256']==receipt['files']['checkpoint.pt']
    saved=torch.load(path,map_location='cpu',weights_only=False)
    assert saved['binding']==receipt['binding']
    checks=audit_saved(saved,receipt['milestone'])
    actual=typed_digest(saved)
    assert actual==receipt['typed_state_sha256']
    assert not torch.cuda.is_initialized()
    return {'status':'passed','utc':now(),'receipt_sha256':sha256(folder/'complete.json'),
            'checkpoint_sha256':sha256(path),'typed_state_sha256':actual,'checks':checks,
            'audit_source_sha256':sha256(Path(__file__)),'CUDA_used':False,'final_test_queries_used':False}
