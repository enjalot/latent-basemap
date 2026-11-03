"""Initial CUDA forward/gradient witnesses before discarding all canary updates."""
import torch
import native
from objective import nce_loss
from state import digest
from common import N, ORIGINAL, read


def check_identity(state,parent,features,case,check):
    check()
    before=digest(state.snapshot())
    ids=__import__('numpy').load(ORIGINAL/'preprocessing-witness-ids.u32.npy').astype('int64')
    x=features[torch.from_numpy(ids).cuda()].float()
    assert len(x)==1026
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        base=native.make_model(case['dimension']).train()
        base.load_state_dict(parent['model'])
        output_errors={}
        with torch.no_grad():
            for amp in [False,True]:
                with torch.autocast('cuda',dtype=torch.float16,enabled=amp):
                    a,b=base(x),state.model(x)
                assert torch.equal(a,b),'Identity insertion changed CUDA initial outputs'
                output_errors['FP16AMP' if amp else 'FP32']=float((a-b).abs().max())
        base.zero_grad(set_to_none=True)
        state.optimizer.zero_grad(set_to_none=True)
        eta=state.eta.detach().clone().requires_grad_(True)
        nh,nt=torch.arange(32,device='cuda'),torch.arange(16,48,device='cuda')
        def loss(z,e):
            return nce_loss(z[:16],z[16:32],z[32:64],z[64:96],nh,nt,N,e,case['kernel'],case['m'])
        a,b=loss(base(x[:96]),eta),loss(state.model(x[:96]),state.eta)
        a.backward();b.backward()
        torch.testing.assert_close(a,b,atol=2e-6,rtol=5e-5)
        error=0.
        for original,expanded in zip(base.parameters(),state.original_parameters):
            torch.testing.assert_close(original.grad,expanded.grad,atol=2e-6,rtol=5e-5)
            error=max(error,float((original.grad-expanded.grad).abs().max()))
        torch.testing.assert_close(eta.grad,state.eta.grad,atol=2e-6,rtol=5e-5)
        norms=[float(torch.linalg.vector_norm(p.grad)) for p in state.added_parameters]
        assert all(__import__('math').isfinite(v) and v>0 for v in norms)
        result={'status':'passed','initial_forward_witnesses':1026,'initial_forward_max_errors':output_errors,
                'initial_FP32_loss_error':float((a-b).abs().detach()),
                'initial_FP32_original_parameter_gradient_max_error':error,
                'initial_added_weight_and_bias_gradient_norms':norms,
                'original_optimizer_steps':state.verify_steps(),
                'scope':'Before clipping. Added gradients change the global norm and subsequent optimizer updates.'}
        state.optimizer.zero_grad(set_to_none=True)
        del base,a,b,eta,nh,nt
    assert digest(state.snapshot())==before,'Identity qualification changed serialized training state'
    return result
