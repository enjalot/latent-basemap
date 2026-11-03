"""Qualify a fixed MONET learned-code roster before production admission."""
from .common import *
from .jobs import enqueue,spec
import sys
import time
import numpy as np

REG=ROOT/'registrations/code-learning-qualification-v2.json'
OUT=ROOT/'reports/code-learning-qualification-v2.json'


def register():
    from . import code_learning_models as models
    earlier=read(ROOT/'registrations/code-prefix-precision-v1.json');base=read(checked(earlier['baseline_spec']))
    graph=Path(base['upstream_artifacts']['graph_receipt']['path'])
    g=read(graph);assert g['status']=='complete' and g['exact_sample_audit']['gate']['passed']
    fit=read(checked(earlier['baseline_fit']))
    immutable(REG,dict(status='registered',experiment_id='BDS-P5-code-learning-qualification-v2',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),source=bind(__file__),supersedes=bind(ROOT/'registrations/code-learning-qualification-v1.json'),repair='v1 supplied an extra bytes field to the strict two-field artifact checker. The actual neighbor SHA matches the inherited receipt; v2 normalizes the binding shape. No source data, model, objective or gate changed.',models=bind(models.__file__),
        prior_screen=bind(ROOT/'reports/code-prefix-precision-v1.json'),role_manifest=earlier['manifest'],
        baseline_spec=earlier['baseline_spec'],baseline_fit=earlier['baseline_fit'],graph=bind(graph),
        gathered_vectors=dict(path=g['source_vectors']['path'],sha256=g['source_vectors']['sha256']),
        neighbors={k:g['artifacts']['knn_indices.npy'][k] for k in ['path','sha256']},native_train_coordinates=dict(path=fit['inference_roles']['train']['coordinates']['path'],sha256=fit['inference_roles']['train']['coordinates']['sha256']),
        population='Existing paired MONET full-DINO training2M,1536 storedFP16 dimensions. No source graph change. Existing256 exposed queries/16384 held-out references from the earlier precision screen remain the intended development evaluation panel. No fresh/reserve outcomes.',
        roster=['independent16','independent32','independent96','nested16/32/96'],
        fixed_design=dict(architecture='1536->512 SiLU->code; independently normalized prefixes; a separate width->128 SiLU->2 decoder per width.',
            retrieval='MSE between original normalized-source cosine and normalized-code cosine;512 pairs per retrieval update, half existing training-kNN positives and half uniform random nonself pairs.',
            display='Normalized coordinate MSE to the frozen native2 training map;1024 uniform training rows. Mean/scalar RMS calibrated on the same65536 training positions as the PCA screen. Decode restores the native frame.',
            alternation='Exactly one retrieval then one display update. Nested loss averages three widths; independent models use one. Same pair/row draws across models; count per-width and aggregate events and actual compute separately.',
            optimization='AdamW3e-4,weight_decay.01,common16384-update cosine horizon,8192/16384 checkpoints,FP32,noAMP/TF32.',
            precision='GPU resident original gatheredFP16 rows, decoded and unit-normalized FP32 per batch. Evaluation uses originalSource FP32 normalization and its exact original-space truth. Prefix quantization calibration remains training-only.',
            comparison_scope='Learned independent versus nested uses identical2M support. Earlier PCA fit uses65536 rows; a learned-versus-PCA difference alone does not isolate architecture or fitting support.'),
        qualification='Verify retained graph/cache/role binding and original-source row parity; finite updates, unit prefixes, deterministic replay and fixed-batch query reorder. Time256 alternating updates on each architecture before forecasting production.',
        stopping='Qualification only, no quality selection or production fit. One fixed roster, no joint-weight sweep. Hard180s GPU stage,4threads,18GiB host,0.1GiB new storage.'))
    enqueue(spec('code-learning-qualification-v2',MODULE+'.code_learning_qualification_v2',['run'],threads=4,memory=18,
        seconds=180,gpu=True,disk=.1,outputs=[OUT],card='P5',experiment='BDS-P5-code-learning-qualification-v2',
        registration=REG,sources=[__file__,models.__file__,Path(__file__).with_name('common.py')]))


def load(r):
    import torch
    from threadpoolctl import threadpool_limits
    from experiments.openalex_scale48_20261024.public_source import Source
    raw=np.load(checked(r['gathered_vectors']),mmap_mode='r');neighbors=np.load(checked(r['neighbors']),mmap_mode='r')
    native=np.load(checked(r['native_train_coordinates']),mmap_mode='r')
    assert raw.shape==(2000000,1536) and raw.dtype==np.float16 and neighbors.shape==(2000000,15)
    source=Source('monet-dino-full');sample=np.linspace(0,len(raw)-1,16,dtype=np.int64)
    original=source.vectors('train_2m',sample);np.testing.assert_array_equal(raw[sample].astype(np.float32),original);source.close()
    calibration=np.linspace(0,len(raw)-1,65536,dtype=np.int64);mean=np.mean(native[calibration],axis=0,dtype=np.float64).astype(np.float32)
    scale=float(np.sqrt(np.mean((native[calibration].astype(np.float64)-mean)**2)));assert scale>0
    tensor=torch.empty(raw.shape,dtype=torch.float16,device='cuda')
    with threadpool_limits(limits=4):
        for begin in range(0,len(raw),16384):tensor[begin:begin+16384].copy_(torch.from_numpy(np.array(raw[begin:begin+16384],copy=True)))
    return dict(raw=tensor,neighbors=neighbors,display=torch.from_numpy(np.array(native,copy=True)).cuda(),
        display_mean=torch.from_numpy(mean).cuda(),display_scale=scale,calibration_positions=calibration)


def draws(data,count=256):
    import torch
    rng=np.random.default_rng(2026102753);result=[];n=len(data['raw'])
    for _ in range(count):
        left=rng.integers(n,size=512);right=rng.integers(n-1,size=512);right+=right>=left
        rank=rng.integers(15,size=256);right[:256]=data['neighbors'][left[:256],rank]
        assert np.all(left!=right)
        result.append(dict(pairs=torch.from_numpy(np.column_stack((left,right))).cuda(),
            display=torch.from_numpy(rng.integers(n,size=1024)).cuda()))
    return result


def run():
    import torch
    from . import code_learning_models as models
    from .scale_models import setup
    r=read(REG);checked(r['source']);checked(r['models']);setup();started=time.monotonic()
    data=load(r);schedule=draws(data);results={}
    for arm in models.ARMS:
        model=models.CodeModel(arm).cuda();opt=models.optimizer(model)
        torch.cuda.synchronize();tick=time.monotonic();loss=[]
        for i,draw in enumerate(schedule):loss.append(models.step(model,opt,data,draw,i))
        torch.cuda.synchronize();seconds=time.monotonic()-tick
        sample=torch.nn.functional.normalize(data['raw'][:512].float(),dim=1)
        model.eval()
        with torch.inference_mode():
            outputs=model(sample);reverse=model(sample.flip(0))
            for w,z in outputs.items():
                assert torch.max(torch.abs(torch.linalg.vector_norm(z,dim=1)-1))<1e-6
                assert torch.equal(z,reverse[w].flip(0))
        # Data and optimizer state are explicit; deterministic replay checks the same256-step path.
        other=models.CodeModel(arm).cuda();otheropt=models.optimizer(other)
        for i,draw in enumerate(schedule):models.step(other,otheropt,data,draw,i)
        assert all(torch.equal(v,other.state_dict()[k]) for k,v in model.state_dict().items())
        results[arm]=dict(parameters=sum(v.numel() for v in model.parameters()),widths=model.widths,
            updates256_seconds=seconds,forecast16384_fit_seconds=seconds*64*2+60,
            exact_replay=True,exact_request_reorder=True,unit_prefixes=True,
            mean_loss_gradient=torch.stack(loss).mean(0).cpu().tolist())
        del model,opt,other,otheropt;torch.cuda.empty_cache()
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),qualification_passed=True,
        arms=results,training_rows=len(data['raw']),input_source_parity=True,display_scale=data['display_scale'],
        display_mean=data['display_mean'].cpu().tolist(),peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
        no_quality_outcomes=True,elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
