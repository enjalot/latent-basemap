"""Bounded CPU inference/export feasibility; no retraining or quality scoring."""
from .common import *
from .jobs import enqueue,spec
import sys
import time
import numpy as np

REG=ROOT/'registrations/numap-cpu-repair-probe-v2.json'
OUT=ROOT/'reports/numap-cpu-repair-probe-v2.json'
OLD=Path('/data/latent-basemap/worktrees/base-0941b37')
PKG=Path('/data/latent-basemap/toolchains/numap-v0.2.3-py312-r0179/lib/python3.12/site-packages')
R181=Path('/data/latent-basemap/runs/round-0181/queue/artifacts/numap-fixed-normalization-200k')
R206=Path('/data/latent-basemap/runs/round-0206/queue/artifacts/fresh-grease-200k/reference')


def register():
    sources=[OLD/'experiments/round0181_numap_reference.py',OLD/'experiments/round0179_numap_reference.py',
        PKG/'numap/numap.py',PKG/'numap/umap_pytorch/model.py',PKG/'numap/umap_pytorch/main.py',
        PKG/'grease/_reduction.py',PKG/'grease/_cluster.py',PKG/'grease/_models/_spectralnet_model.py']
    immutable(REG,dict(status='registered',experiment_id='BDS-XNUMAP-cpu-repair-v2',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),portfolio=bind(ROOT/'registrations/portfolio-v1.json'),source=bind(__file__),
        retained_object=bind(R181/'reference/numap-model.dill'),queries=bind(R181/'held-query-embeddings.npy'),
        historical_failure=bind(R206/'execution.json'),
        r206_checkpoint=bind(R206/'lightning_logs/version_0/checkpoints/epoch=9-step=31250.ckpt'),
        source_inventory=[bind(p) for p in sources],
        predecessor_attempt=bind(ROOT/'jobs/numap-cpu-repair-probe-v1/receipt.json'),
        repair='Retained dill function globals omit torch. Restore only torch and the bound grease_reduction module in legacy methods; retain their bytecode, weights, normalization and all inference gates.',
        hypothesis='A fixed CPU packet context and complete numeric export may recover a pointwise inference contract without retraining. Historical GPU batch-shape discrepancy may still remain unexplained; the R0206 Lightning checkpoint may omit GrEASE state.',
        protocol='CPU only. Load trusted retainedR0181 object with torch storages explicitly remapped to CPU. Use first257 previously exposed query rows. Compare full,64-row chunks and reordered calls; compare retained package with an explicit fixed64 numeric path; serialize/reload numeric state and require exact fixed64/reordered results. InspectR0206 checkpoint keys without claiming to reconstruct absent state.',
        gates='Finite outputs; fixed packet/export/reorder max error<=1e-4, exact equality additionally reported. No change to old failed gates. No new source-neighbor scores or fresh outcomes.',
        limits='Initial NUMAP allocation remains<=1 CPU-core hour, zero GPU. Hard600s at4 threads plus scheduler overhead is<=3100 CPU seconds;8GiB RAM,.05GiB output.',
        conclusion_scope='Engineering feasibility on one retained trained model and CPU context; no GPU equivalence, recipe-quality or family-superiority claim. A failed probe remains engineering-unresolved.'))
    enqueue(spec('numap-cpu-repair-probe-v2',MODULE+'.numap_probe_v2',['run'],threads=4,memory=8,
        seconds=600,disk=.05,outputs=[OUT],python='/data/latent-basemap/toolchains/numap-v0.2.3-py312-r0179/bin/python',
        card='shared',experiment='BDS-XNUMAP-cpu-repair-v2',registration=REG,
        sources=[__file__,Path(__file__).with_name('common.py'),*sources]))


def run():
    import copy
    import io
    import torch
    import dill
    import basemap
    import experiments
    from threadpoolctl import threadpool_limits
    started=time.monotonic();r=read(REG);checked(r['source'])
    for binding in r['source_inventory']:checked(binding)
    assert not torch.cuda.is_available()
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    basemap.__path__.append(str(OLD/'basemap'));experiments.__path__.append(str(OLD/'experiments'))
    from experiments.round0181_numap_reference import StoredTrainNormalizationGrEASE
    # The historical script was run as __main__; its class is explicitly bound.
    setattr(sys.modules['__main__'],'StoredTrainNormalizationGrEASE',StoredTrainNormalizationGrEASE)
    old_loader=torch.storage._load_from_bytes
    torch.storage._load_from_bytes=lambda value:torch.load(io.BytesIO(value),map_location='cpu',weights_only=False)
    try:
        with checked(r['retained_object']).open('rb') as stream:model=dill.load(stream)
    finally:torch.storage._load_from_bytes=old_loader
    import experiments.round0181_numap_reference as legacy
    repaired=[]
    for name in ['_normalize_copy','_normalize_inplace','transform','_package_identity_normalizer']:
        method=getattr(type(model.grease),name)
        for function in [method,getattr(method,'__wrapped__',None)]:
            if function is None:continue
            function.__globals__['torch']=torch
            function.__globals__['grease_reduction']=legacy.grease_reduction
        repaired.append(name)
    with threadpool_limits(limits=4):
        model.grease._spectralnet.device=torch.device('cpu')
        net=model.grease._spectralnet.spec_net.cpu().eval()
        model.pumap.model.cpu().eval()
        q=np.asarray(np.load(checked(r['queries']),mmap_mode='r')[:257],np.float32)
        original=lambda x:np.asarray(model.transform(torch.from_numpy(np.array(x,np.float32))),np.float32)
        full=original(q);chunk=np.concatenate([original(q[i:i+64]) for i in range(0,len(q),64)])
        reordered=original(q[::-1])[::-1]
        # Export only inference state. No optimizer, source graph or training rows.
        layers=copy.deepcopy(net.layers).cpu().eval();encoder=copy.deepcopy(model.pumap.model.encoder).cpu().eval()
        grease=model.grease
        values=dict(mean=grease.normalization_mean.cpu(),std=grease.normalization_std.cpu(),
            mask=grease.normalization_nonzero_mask.cpu(),orth_weights=net.orthonorm_weights.cpu(),
            ortho=np.asarray(grease.ortho_matrix),eigen=np.asarray(grease.eigenvalues),
            true_eigenvectors=bool(grease.should_true_eigenvectors),first_eigenvector=bool(grease.should_return_first_eigenvector),
            time=grease.t,se_dim=model.se_dim,architecture=[int(v[0].out_features) for v in layers],
            layer_state=layers.state_dict(),encoder_state=encoder.state_dict())
        def numeric(x,state,ln,en,fixed=True):
            output=[];batch=64 if fixed else len(x)
            with torch.inference_mode():
                for start in range(0,len(x),batch):
                    part=np.asarray(x[start:start+batch],np.float32);n=len(part)
                    z=torch.from_numpy(part[np.minimum(np.arange(batch),n-1)].copy())
                    mask=state['mask'];z[:,mask]=(z[:,mask]-state['mean'][mask])/state['std'][mask]
                    h=z
                    for layer in ln:h=layer(h)
                    spectral=(h@state['orth_weights']).numpy()
                    if state['true_eigenvectors']:
                        spectral=spectral@state['ortho']
                        if not state['first_eigenvector']:
                            spectral=(spectral@np.diag((1-state['eigen'])**state['time']))[:,1:]
                    sx=torch.cat((torch.from_numpy(spectral[:,:state['se_dim']]),z),dim=1)
                    output.append(en(sx).numpy()[:n])
            return np.concatenate(output).astype(np.float32)
        direct=numeric(q,values,layers,encoder,fixed=False)
        fixed=numeric(q,values,layers,encoder)
        reverse=numeric(q[::-1].copy(),values,layers,encoder)[::-1]
        folder=ROOT/'models/numap-cpu-probe-v2';folder.mkdir(parents=True,exist_ok=False)
        path=folder/'numeric-state.pt';torch.save(values,path)
        saved=torch.load(path,map_location='cpu',weights_only=False)
        layers2=copy.deepcopy(layers);encoder2=copy.deepcopy(encoder)
        layers2.load_state_dict(saved['layer_state']);encoder2.load_state_dict(saved['encoder_state'])
        replay=numeric(q,saved,layers2,encoder2)
        errors=dict(package_full_vs_chunk=float(np.max(np.abs(full-chunk))),
            package_full_vs_reordered=float(np.max(np.abs(full-reordered))),
            explicit_vs_package_same_full_shape=float(np.max(np.abs(direct-full))),
            fixed_packet_vs_full=float(np.max(np.abs(fixed-full))),
            fixed_packet_reorder=float(np.max(np.abs(reverse-fixed))),
            numeric_reload=float(np.max(np.abs(replay-fixed))))
        checkpoint=torch.load(checked(r['r206_checkpoint']),map_location='cpu',weights_only=False)
        state_keys=list(checkpoint.get('state_dict',{}))
        passed=all(np.isfinite(a).all() for a in [full,chunk,direct,fixed,reverse,replay]) and max(errors[k] for k in ['explicit_vs_package_same_full_shape','fixed_packet_reorder','numeric_reload'])<=1e-4
        immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),
            engineering_gate_passed=passed,errors=errors,numeric_export=bind(path),legacy_globals_rebound=repaired,
            export_bytes=path.stat().st_size,rows=len(q),r206_checkpoint_state_keys=state_keys,
            spectral_orth_weights_in_state_dict='orthonorm_weights' in net.state_dict(),
            numeric_export_exact_reload=bool(np.array_equal(replay,fixed)),
            numeric_export_exact_reorder=bool(np.array_equal(reverse,fixed)),
            decisions=dict(validity='RetainedR0181 CPU inference only; full numeric-state inventory made explicit.',
                mechanism='Batch shape, normalization, fixed orthogonal weights and export state are independently observable; historicalR0206 GPU cause is not inferred from CPU success.',
                utility='Engineering feasibility only; no map fidelity scored.',promotion='not_assessed'),
            elapsed_seconds=time.monotonic()-started,completed_utc=now()))
        print(json.dumps(dict(status='complete',passed=passed,errors=errors)),flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
