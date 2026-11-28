"""Shared exact source truth for independently scored new reference roles."""
from .common import *
from .jobs import spec,enqueue
from . import sources,evaluation_roles
import numpy as np
import sys,time,gc

REG=ROOT/'registrations/U2-reference-truth-v1.json'


def register():
    from experiments.benchmark_20261019 import truth,truth_gpu
    inputs=[__file__,sources.__file__,evaluation_roles.__file__,truth.__file__,truth_gpu.__file__]
    immutable(REG,dict(status='registered',experiment_id='UC-U2-reference-truth-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),evaluation_panels=bind(evaluation_roles.REG),sources=[bind(p) for p in inputs],
        question='What are the true nearest source neighbors at each declared reference density, without an ANN candidate restriction?',
        roster=[dict(dataset=ds,policy=p,reference_counts=[1000000,4000000]) for ds in ['openalex','monet'] for p in ['clean','serving']],
        clean_queries='All 6656 registered queries, with dev/fitted-A/B/C/calibration reported separately.',
        serving_queries='Only the prospectively frozen 1024 dev density-panel queries; same identities at both densities.',
        source_arithmetic='Inherited exact exhaustive CUDA FP32 GEMM, TF32 disabled, cosine with explicit norms; every exact cutoff tie retained with fractional mass. Query tile32, reference tile262144; 16 subset elementwise/FP64 witnesses plus4 full-reference elementwise witnesses. A witness disagreement blocks that truth identity.',
        scope='Truth changes with R for the task at each density; a later fixed-target competition readout must retain the 1M truth explicitly. No confirmation data.',
        forecast=dict(per_job_gpu_stage_hours_bound=1.5,host_gib=48,new_disk_gib=.03),
        cost='Reference materialization/PCA, both tiers, auditing and serialization all belong to this new preparation cost; reusable source truth is shared across models.'))
    for c in read(REG)['roster']:
        ds,p=c['dataset'],c['policy'];out=ROOT/'data'/ds/f'truth-{p}-v1'
        j=spec(f'12-truth-{ds}-{p}',MODULE+'.reference_truth',['build',ds,p],threads=4,memory=48,seconds=5400,gpu=True,disk=.03,
            outputs=[out/'complete.json'],card='U6',experiment='UC-U2-reference-truth-v1',registration=REG,sources=inputs,category='preparation')
        j['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
        enqueue(j,[dict(path=str(ROOT/'data'/ds/'evaluation-v1/complete.json'),status='complete')])


def build(ds,policy):
    from basemap.run_controller import require_active_lease
    require_active_lease();t=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    from experiments.benchmark_20261019.truth_gpu import build_truth_gpu
    from experiments.benchmark_20261019.truth import save_truth
    er=read(ROOT/'data'/ds/'evaluation-v1/complete.json');q=np.load(checked(er['queries']))
    positions=np.arange(len(q['ids'])) if policy=='clean' else q['dense_positions']
    qx=q['vectors'][positions];qi=q['ids'][positions]
    source=sources.Source(ds);role=source.role('reference_'+policy,4000000)
    load_start=time.monotonic();x=role.materialize();load_seconds=time.monotonic()-load_start
    out=ROOT/'data'/ds/f'truth-{policy}-v1';out.mkdir(exist_ok=True);records={}
    for n in [1000000,4000000]:
        tr=build_truth_gpu(qx,x[:n],qi,role.ids[:n],metric='cosine',k=15,query_batch=32,
            reference_chunk_rows=262144,max_resident_reference_bytes=12*GIB,
            audit_query_count=16,audit_reference_count=4096,global_audit_query_count=4)
        folder=out/str(n);save_truth(tr,folder)
        records[str(n)]=dict(truth=bind(folder/'truth.json'),directory=str(folder),references=n,
            full_normalized_reference_sha256=hashlib.sha256(memoryview(x[:n]).cast('B')).hexdigest(),
            mean_source_radius=float(tr['cutoff'].mean()),source_radius_quantiles=np.quantile(tr['cutoff'],[0,.1,.5,.9,.99,1]).tolist(),
            computation=tr['cuda_receipt'])
        del tr;gc.collect()
    immutable(out/'complete.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),dataset=ds,policy=policy,
        evaluation=bind(ROOT/'data'/ds/'evaluation-v1/complete.json'),query_pack_positions=positions.tolist(),
        role=source.roles['records'][role.name],records=records,load_seconds=load_seconds,
        pca_recomputed_rows=source.verified_rows,elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
