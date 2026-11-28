"""Freeze the CPU-only depth check; preserve the original pre-contract preparation failure."""
from datetime import datetime,timezone
import ast
import hashlib
import json
from pathlib import Path
import shutil


def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
    p=Path(p);q=p.with_suffix('.tmp');q.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');q.replace(p)
def now():return datetime.now(timezone.utc).isoformat()


def run():
    C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
    R=Path('/home/enjalot/code/latent-basemap/experiments/openalex')
    source=Path(__file__).parent
    S=C/'identity-depth-feasibility-v2';D=C/'identity-depth-feasibility-code-v2';P=C/'nce-kernel-noise-cuda-v1'
    assert not S.exists() and not D.exists()
    for p in source.glob('*.py'):ast.parse(p.read_text())
    assert sha(source/'depth.py')==sha(C/'identity-depth-feasibility-code-v1/depth.py')
    previous=(C/'identity-depth-feasibility-code-v1/qualify_cpu.py').read_text()
    expected=previous.replace("STUDY=C/'identity-depth-feasibility-v1'","STUDY=C/'identity-depth-feasibility-v2'").replace(
        "CODE=C/'identity-depth-feasibility-code-v1'","CODE=C/'identity-depth-feasibility-code-v2'")
    assert (source/'qualify_cpu.py').read_text()==expected
    D.mkdir()
    for p in source.glob('*.py'):shutil.copy2(p,D/p.name)
    write(D/'manifest.json',{p.name:sha(p) for p in sorted(D.glob('*.py'))})
    S.mkdir()
    inputs=[P/'preprocessing-witness-ids.u32.npy',P/'complete.json',C/'large-tsne-2m-v1/graph/anchor-vectors.f32.npy']
    for d in [2,3]:inputs += [C/f'dose/constant-{d}d/u0300000/checkpoint.pt',P/f'normalizer-{d}d.json']
    prior=read(P/'contract.json')['input_sha256']
    bind={str(p):(prior[str(p)] if str(p) in prior else sha(p)) for p in inputs}
    write(S/'contract.json',{'status':'CPU_only_function_and_gradient_feasibility','utc':now(),
        'operation':'Insert trainable2048x2048 identity affine plusReLU between the native up/ReLU output and original linear readout. Original parameter objects retained; CPU RNG restored.',
        'algebra':'The existing up/ReLU output h is componentwise nonnegative, so ReLU(Ih+0)=h. This adds depth and4,196,352 parameters, not width.',
        'dimensions':[2,3],'training_witnesses':1026,
        'CPU_FP32_requirement':'All witness outputs bit-exact before/after identity insertion.',
        'CPU_FP64_requirement':'Both kernels and both NCE priors on96 training witnesses: same loss and original unclipped parameter/normalizer gradients; nonzero finite aggregate gradients in the new weight and bias.',
        'scope':'No model-quality evaluation, optimizer updates, CUDA use or production admission. Full CUDA memory/timing and state-restoration qualification would still be required for a fitting study.',
        'future_control_requirement':'A fitting study must compare same objective/data/dose and original optimizer treatment, explicitly account for new-layer optimizer state and global gradient clipping, and retain4M practical controls.',
        'source':'https://arxiv.org/html/1511.05641v4','source_method':'Net2DeeperNet; adapting identity insertion to the native residual MLP is our implementation.',
        'CPU_threads':2,'maximum_RSS_gib':4,'host_available_floor_gib':16,'disk_free_floor_gib':150,
        'elapsed_cap_seconds':600,'additional_storage_plan_gib':.02,'production_admitted':False,'final_test_queries_used':False,
        'preserved_preparation_failure':str(C/'identity-depth-feasibility-v1/preparation-failure-review.json'),
        'preserved_preparation_failure_sha256':sha(C/'identity-depth-feasibility-v1/preparation-failure-review.json'),
        'scientific_source_unchanged_except_version_paths':True,'input_sha256':bind,
        'manifests_sha256':{str(p):sha(p/'manifest.json') for p in [D,C/'nce-kernel-noise-cuda-code-v1']}})
    write(S/'execution.json',{'contract_sha256':sha(S/'contract.json'),'manifest_sha256':sha(D/'manifest.json')})
    comparison=R/'comparison.json';obj=read(comparison);fc=obj['fidelity_campaign']
    assert 'identity_depth_feasibility' not in fc
    fc['storage_plan_gib_with_registered_followups']=round(fc['storage_plan_gib_with_registered_followups']+.02,2)
    fc['identity_depth_feasibility']={'status':'CPU_qualification_registered','root':str(S),'code':str(D),**read(S/'execution.json'),
        'additional_storage_plan_gib':.02,'GPU_admitted':False,'production_admitted':False,'final_test_queries_used':False,
        'preserved_preparation_failure':str(C/'identity-depth-feasibility-v1')}
    write(comparison,obj)
    print(json.dumps({'registered':read(S/'execution.json'),'storage_plan_gib':fc['storage_plan_gib_with_registered_followups']}))


if __name__=='__main__':run()
