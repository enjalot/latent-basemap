"""Retain the rejected clustered canary and admit a two-index training graph."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate


def run():
    previous='bench4m-monet-dino-full-graph-native-batching-v1'
    assert not (ROOT/'jobs'/previous/'state.json').exists()
    failed=ROOT/'jobs/qualify-dino-native-batching-v1/receipt.json'
    assert read(failed)['status']=='failed'
    canary=ROOT/'data/graph-host-clustered-qualification/clustered8/graph_receipt.json'
    reject=read(canary)
    assert not reject['exact_sample_audit']['gate']['passed']
    predecessor=ROOT/'registrations/dino4m-graph-native-batching-v2.json'
    qual=ROOT/'reports/graph-sharded-qualification-v1.json'
    identifier='bench4m-monet-dino-full-graph-sharded-v1'
    immutable(ROOT/'queue-cancelled'/(previous+'.json'),dict(status='cancelled',successor=identifier,
        reason='Native clustered32Ktraining canary failed unchanged exact recall gate. No full4Mgraph admitted.',
        failed_canary_receipt=bind(failed),failed_graph_audit=bind(canary),created_utc=now()))
    base=ROOT/'benchmarks/monet-dino-full/4m/specs'
    old=base/'graph.host-clustered-v1.json';spec=read(old)
    for key in ['required_host_qualification','n_clusters','candidate_degree','intermediate_graph_degree','max_iterations','termination_threshold']:
        spec.pop(key,None)
    spec.update(required_sharded_qualification=str(qual),shard_rows=2000000,candidate_count=128,
        query_batch_rows=128,gpu_memory_cap_bytes=28*1024**3,exact_tile_rows=65536)
    sp=base/'graph.sharded-v1.json';immutable(sp,spec)
    qid='qualify-dino-training-graph-sharded-v1'
    job(qid,['/data/latent-basemap/cuml-env/bin/python','-m',MODULE+'.qualify_graph_sharded'],
        gpu=True,seconds=600,threads=4,memory=8,disk=.1,outputs=[qual],
        dependencies=[ROOT/'reports/sharded-search-qualification-v1.json'],priority=18)
    job(identifier,['/data/latent-basemap/cuml-env/bin/python','-m',MODULE+'.graph_sharded',sp],
        gpu=True,seconds=7200,threads=4,memory=40,disk=.6,
        outputs=[Path(spec['output_dir'])/'graph_receipt.json'],
        dependencies=[qual,spec['gather_receipt_path']],priority=40)
    for jid in [qid,identifier]:validate(read(ROOT/'specs'/(jid+'.job.json')),read(ROOT/'campaign.json'))
    immutable(ROOT/'registrations/dino4m-training-sharded-graph-v1.json',dict(status='registered',
        predecessor=bind(predecessor),failed_canary=bind(canary),failed_job=bind(failed),
        source=bind(Path(__file__)),core=bind(Path(__file__).with_name('graph_sharded.py')),
        qualification_source=bind(Path(__file__).with_name('qualify_graph_sharded.py')),
        specification=bind(sp),jobs=[bind(ROOT/'specs'/(jid+'.job.json')) for jid in [qid,identifier]],
        gate=dict(mean_minimum=.95,p10_minimum=.9,audit_queries=256),
        method='Each4Mtraining row searches both disjoint2Mindexes. Self is excluded before exactFP32candidate top15merge. Full-support exact recall gate remains unchanged.',
        comparison='All new4MDINOmethods share this graph if admitted. Different construction backend remains an explicit support-scaling confound;no graph equality claim.',
        registered_utc=now()))
    print('Sharded DINO training graph qualification and4Mjob staged',flush=True)


if __name__=='__main__':run()
