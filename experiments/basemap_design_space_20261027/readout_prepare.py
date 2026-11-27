"""Freeze readout data and qualify its finite capacity roster before fitting."""
from .common import *
from .jobs import enqueue,spec
import sys
import time
import numpy as np

REG=ROOT/'registrations/frozen-code-readout-preparation-v1.json'
OUT=ROOT/'reports/frozen-code-readout-preparation-v1.json'
QUAL=ROOT/'reports/frozen-code-readout-qualification-v1.json'
FOLDER=ROOT/'data/frozen-code-readout-v1'


def register():
    from . import readout_models,code_learning_models,code_learning_screen,code_precision,scale_models
    from experiments.openalex_scale48_20261024 import public_source
    original=ROOT/'registrations/code-learning-qualification-v2.json';o=read(original)
    immutable(REG,dict(status='registered',experiment_id='BDS-P5-frozen-readout-preparation-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),
        models=bind(readout_models.__file__),encoder_models=bind(code_learning_models.__file__),encoder_projection=bind(code_learning_screen.__file__),pca_core=bind(code_precision.__file__),checkpoint=bind(scale_models.__file__),reader=bind(public_source.__file__),
        original=bind(original),raw=o['gathered_vectors'],native_target=o['native_train_coordinates'],manifest=o['role_manifest'],
        learned_fit=bind(ROOT/'fits/code-learning-independent96-v1/fit.json'),pca=bind(ROOT/'targets/code-prefix-precision-v1/model96.npz'),
        reference_scale_audit=bind(ROOT/'reports/followup-audit-precision-v2.json'),reference_projection=bind(ROOT/'projections/code-reference-scale-v1/learned.json'),
        question='Does a fixed96D retrieval code contain enough information to recover the native2 display with a larger decoder, or does failure persist even on fitted training coordinates?',
        arms=readout_models.ARMS,design='Freeze learned independent96D encoder andPCA96 projection. Fresh96->128->2 versus96->512->512->2 isolates readout capacity. PCA96 with the same512x512 head is a representation control. Source1536 with512x512 is an information/feasibility control with more input-layer parameters, not a pure compression effect.',
        training='All existing2M training identities and native2 coordinate targets. No retrieval objective and no encoder update. Same32768x1024 uniform training draws, seed2026102798, all arms. Original training-only display mean/scalar RMS reused. AdamW3e-4,wd.01,cos32768,FP32/noAMP/TF32. Fresh zero output heads;16384/32768 fixed checkpoints.',
        evaluation='All4096 exposed MONET dev queries/1M heldout references under already verified full source truth. Exact full2M training coordinate MSE is descriptive finite-population fit, not an independent sample. Dev native-coordinate MSE/neighbor recovery and tails are distinct; no fresh/reserve or confirmation.',
        qualification='Original source parity on16 fixed training positions; frozen encoder and PCA reused exactly;16 versus8+numeric checkpoint+8 coordinates/optimizer values;256 training-only updates and forecast32768 before admission. Every request uses fixed2048 padded projection.',
        stopping='One code-capacity hypothesis, one fixed roster, no learning-rate/width sweep. Preparation and qualification only; larger readout fits require measured forecast and separate frozen gates.',
        forecast=dict(preparation_gpu_hard_seconds=600,qualification_gpu_hard_seconds=300,threads=4,host_gib=16,new_storage_gib=1.7,max_gpu_stage_hours=.25,max_cpu_core_hours=1.0)))
    sources=[__file__,readout_models.__file__,code_learning_models.__file__,code_learning_screen.__file__,code_precision.__file__,scale_models.__file__,public_source.__file__,Path(__file__).with_name('common.py')]
    for mode,seconds,disk,output in [('prepare',600,1.65,OUT),('qualify',300,.03,QUAL)]:
        job=spec('frozen-readout-'+mode+'-v1',MODULE+'.readout_prepare',[mode],threads=4,memory=16,seconds=seconds,gpu=True,disk=disk,outputs=[output],
            card='P5',experiment='BDS-P5-frozen-readout-preparation-v1',registration=REG,sources=sources,category='followup')
        job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'};enqueue(job,dependencies=[] if mode=='prepare' else [dict(path=str(OUT),status='complete')])


def prepare():
    import torch
    from threadpoolctl import threadpool_limits
    from . import scale_models,code_learning_models,code_learning_screen
    from .code_precision import norm
    from experiments.openalex_scale48_20261024.public_source import Source
    started=time.monotonic();r=read(REG);checked(r['source']);scale_models.setup();FOLDER.mkdir(parents=True,exist_ok=False)
    raw=np.load(checked(r['raw']),mmap_mode='r');assert raw.shape==(2000000,1536) and raw.dtype==np.float16
    source=Source('monet-dino-full');sample=np.linspace(0,len(raw)-1,16,dtype=np.int64);np.testing.assert_array_equal(raw[sample].astype(np.float32),source.vectors('train_2m',sample));source.close()
    f=read(checked(r['learned_fit']));model=code_learning_models.CodeModel('independent96').cuda();opt=code_learning_models.optimizer(model)
    assert scale_models.restore(checked(f['checkpoints']['16384']['model']),model,opt)==16384
    pca=np.load(checked(r['pca']));learned=np.lib.format.open_memmap(FOLDER/'learned96.npy',mode='w+',dtype=np.float32,shape=(len(raw),96));pc=np.lib.format.open_memmap(FOLDER/'pca96.npy',mode='w+',dtype=np.float32,shape=(len(raw),96))
    with threadpool_limits(limits=4):
        for begin in range(0,len(raw),8192):
            x=norm(np.asarray(raw[begin:begin+8192],np.float32));learned[begin:begin+len(x)]=code_learning_screen.project(model,x)[96];pc[begin:begin+len(x)]=norm((x-pca['mean'])@pca['basis'])
    learned.flush();pc.flush();draws=np.random.default_rng(2026102798).integers(len(raw),size=(32768,1024),dtype=np.int32);np.save(FOLDER/'draws.npy',draws)
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),raw=r['raw'],target=r['native_target'],
        features=dict(learned=bind(FOLDER/'learned96.npy'),pca=bind(FOLDER/'pca96.npy')),draws=bind(FOLDER/'draws.npy'),
        display_mean=f['display_mean'],display_scale=f['display_scale'],training_rows=len(raw),original_source_parity=True,encoder_frozen=True,
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def qualify():
    import torch
    from . import readout_models as m,scale_models
    started=time.monotonic();r=read(REG);checked(r['source']);scale_models.setup();p=read(OUT);results={};folder=FOLDER/'qualification';folder.mkdir(exist_ok=False)
    for arm in m.ARMS:
        data=m.load(p,arm);model=m.Readout(arm).cuda();opt=m.optimizer(model)
        for i in range(16):m.step(model,opt,data,i)
        other=m.Readout(arm).cuda();otheropt=m.optimizer(other)
        for i in range(8):m.step(other,otheropt,data,i)
        cp=folder/(arm+'.pt');scale_models.save_checkpoint(cp,other,otheropt,8);del other,otheropt
        other=m.Readout(arm).cuda();otheropt=m.optimizer(other);assert scale_models.restore(cp,other,otheropt)==8
        for i in range(8,16):m.step(other,otheropt,data,i)
        assert all(torch.equal(v,other.state_dict()[k]) for k,v in model.state_dict().items())
        for pa,pb in zip(model.parameters(),other.parameters()):
            for k,v in opt.state[pa].items():
                if torch.is_tensor(v):assert torch.equal(v.cpu(),otheropt.state[pb][k].cpu())
        del other,otheropt;torch.cuda.synchronize();tick=time.monotonic()
        for i in range(16,256):m.step(model,opt,data,i)
        torch.cuda.synchronize();elapsed=time.monotonic()-tick;sample=data['features'][:256]
        one=m.project(model,sample,data['mean'],data['scale'],data['raw_source']);two=m.project(model,sample.flip(0),data['mean'],data['scale'],data['raw_source'])
        np.testing.assert_array_equal(one,two[::-1]);results[arm]=dict(parameters=sum(v.numel() for v in model.parameters()),exact_numeric_restart=True,exact_request_reorder=True,
            measured240_updates_seconds=elapsed,forecast32768_seconds=elapsed/240*32768,safety2_fit_forecast_seconds=elapsed/240*32768*2)
        print(arm,results[arm],flush=True);del data,model,opt;torch.cuda.empty_cache()
    immutable(QUAL,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),preparation=bind(OUT),qualification_passed=True,arms=results,no_quality_outcomes=True,
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]]()
