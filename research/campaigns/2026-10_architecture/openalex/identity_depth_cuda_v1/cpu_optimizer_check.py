"""Verify preservation of inherited Adam moments and counter separation on CPU."""
import gc
import traceback
import torch
from threadpoolctl import threadpool_limits
import native
from common import *
from objective import nce_loss
from state import attach_depth,counters,digest


def run():
    started=time.monotonic();qualify(False)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_initialized()
    x=torch.from_numpy(np.array(np.load(GRAPH/'anchor-vectors.f32.npy',mmap_mode='r')[:96],
                               dtype=np.float16).astype(np.float32))
    records={}
    for case in cases():
        assert time.monotonic()-started<600,'CPU qualification elapsed cap'
        guard();d=case['dimension']
        path=C/f'dose/constant-{d}d/u0300000/checkpoint.pt'
        assert sha256(path)==read(STUDY/'contract.json')['input_sha256'][str(path)]
        parent=torch.load(path,map_location='cpu',weights_only=False)
        model=native.make_model(d,device='cpu').train();model.load_state_dict(parent['model'])
        optimizer=native.optimizer_for(model);optimizer.load_state_dict(parent['optimizer'])
        eta=torch.nn.Parameter(torch.tensor(binding(case)['normalizer_initialization'],dtype=torch.float32))
        optimizer.add_param_group({'params':[eta],'lr':.001,'weight_decay':0.})
        before=digest(optimizer.state_dict());rng=torch.get_rng_state().clone()
        original,extra=attach_depth(model,optimizer)
        after=optimizer.state_dict()
        assert not after['param_groups'][2]['params'][0] in after['state']
        assert not after['param_groups'][2]['params'][1] in after['state']
        after['param_groups']=after['param_groups'][:2]
        assert digest(after)==before,'Depth insertion reset inherited optimizer state'
        assert torch.equal(rng,torch.get_rng_state())
        initial=counters(optimizer,original,extra,eta,0)
        optimizer.zero_grad(set_to_none=True)
        z=model(x)
        loss=nce_loss(z[:16],z[16:32],z[32:64],z[64:96],torch.arange(32),torch.arange(16,48),
                      N,eta,case['kernel'],case['m'])
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in list(model.parameters())+[eta])
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        initial_added=[p.detach().clone() for p in extra]
        optimizer.step()
        final=counters(optimizer,original,extra,eta,1)
        changes=[float((p.detach()-v).abs().max()) for p,v in zip(extra,initial_added)]
        assert min(changes)>0
        assert all(torch.isfinite(v).all() for p in list(model.parameters())+[eta]
                   for v in optimizer.state[p].values() if isinstance(v,torch.Tensor))
        records[case['name']]={'status':'passed','inherited_optimizer_bytes_preserved_by_insertion':True,
            'insertion_preserved_CPU_RNG':True,'initial_counters':initial,'after_one_update_counters':final,
            'added_weight_and_bias_maximum_changes':changes,'gradient_norm_before_clip':float(norm),
            'training_witnesses_only':True}
        del parent,model,optimizer,eta,original,extra,after,z,loss,initial_added
        gc.collect()
    assert not torch.cuda.is_initialized() and time.monotonic()-started<600
    write_json(STUDY/'CPU-optimizer-complete.json',{'status':'passed','utc':now(),'cases':records,
        'contract_sha256':sha256(STUDY/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json'),
        'seconds':time.monotonic()-started,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'CUDA_used':False,'map_quality_evaluated':False,'production_admitted':False,'final_test_queries_used':False})


if __name__=='__main__':
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    try:
        with threadpool_limits(limits=2):run()
    except BaseException:
        write_json(STUDY/'CPU-error.json',{'status':'failed','utc':now(),'traceback':traceback.format_exc()})
        raise
