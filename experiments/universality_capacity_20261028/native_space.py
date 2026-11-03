"""Bounded original-DINO truth audit on the same protected eligible roles."""
from .common import *
from .jobs import spec,enqueue
from . import sources,density_cpu,density_scores,profiles
import numpy as np
import sys,time,math

REG=ROOT/'registrations/U0-original-dino-truth-v1.json'


def register():
    files=[__file__,sources.__file__,density_cpu.__file__,density_scores.__file__,profiles.__file__]
    immutable(REG,dict(status='registered',experiment_id='UC-U0-original-dino-truth-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in files],
        question='How much source-neighbor information is lost when original DINO1536 is represented by the frozen PCA768 space used in this batch?',
        roles='MONET only, identical clean1M reference prefix. First256 frozen calibration queries for measured cost; then the prospectively frozen1024 dev density queries. Only authorized role selectors are passed to the inherited verified raw store; no new dataset, embedding, or confirmation access.',
        arithmetic='Stored original DINO FP16 decoded and L2-normalized in FP32, then exhaustive CPU FP64 cosine with complete exact boundary ties and4independent full-reference scalar witnesses. PCA comparison uses existing CPU FP64 truth on its canonical FP32 vectors. This distinguishes representations without conflating source arithmetic.',
        outcomes='Per-query fractional15-neighbor mass overlap, overlap quantiles/zero,2000family bootstrap interval and cutoff profiles. This is a representation audit, not a trained-map performance claim or a redefinition of primary PCA768 truth.',
        admission='Cal256/clean1M wall bound1800s,8threads/8GiB; forecast1024dev scan as2*(measured read_seconds+4*math_seconds)+120. Full scan admitted only if that entire bound fits remaining resources.',
        stopping='Verified source/role/count/tie-witness failures stop the audit. A numerical failure is not evidence for or against PCA quality. Preserve both truth identities.'))
    enqueue(spec('17-dino-cost',MODULE+'.native_space',['run','calibration'],threads=8,memory=8,seconds=1800,disk=.01,
        outputs=[ROOT/'reports/original-dino-calibration-v1.json'],card='U0',experiment='UC-U0-original-dino-truth-v1',registration=REG,sources=files,category='preparation'))
    enqueue(spec('17b-dino-admission',MODULE+'.native_space',['admit'],threads=1,memory=1,seconds=120,disk=.002,
        outputs=[ROOT/'reports/original-dino-admission-v1.json'],card='U0',experiment='UC-U0-original-dino-truth-v1',registration=REG,sources=files,category='preparation'),
        [dict(path=str(ROOT/'reports/original-dino-calibration-v1.json'),status='complete')])


def admit():
    p=ROOT/'reports/original-dino-calibration-v1.json';pilot=read(p);timing=pilot['timing'];seconds=math.ceil(2*(timing['read_seconds']+4*timing['math_seconds'])+120)
    reg=ROOT/'registrations/U0-original-dino-dev-admission-v1.json';immutable(reg,dict(status='admitted_for_resource_checked_queue',created_utc=now(),parent=bind(REG),calibration=bind(p),wall_bound_seconds=seconds,
        threads=8,host_gib=8,new_disk_gib=.02,selection='Frozen1024dev query roster; calibration cost only.'))
    enqueue(spec('18-dino-native-truth',MODULE+'.native_space',['run','dev'],threads=8,memory=8,seconds=seconds,disk=.02,
        outputs=[ROOT/'reports/original-dino-dev-v1.json'],card='U0',experiment='UC-U0-original-dino-truth-v1',registration=reg,sources=[b['path'] for b in read(REG)['sources']],category='preparation'),
        [dict(path=str(ROOT/'data/monet/density-truth-v1/complete.json'),status='complete')])
    immutable(ROOT/'reports/original-dino-admission-v1.json',dict(status='complete',admission=bind(reg),completed_utc=now()))


def run(population):
    from experiments.benchmark_20261019.truth import array_sha256
    from threadpoolctl import threadpool_limits
    t=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    source=sources.Source('monet');ref=source.role('reference_clean',1000000);er=read(ROOT/'data/monet/evaluation-v1/complete.json');q=np.load(checked(er['queries']))
    if population=='calibration':
        qr=source.role('calibration',256);a=er['query_ranges']['calibration'][0];pos=np.arange(a,a+256);pca_binding=read(ROOT/'reports/cpu-density-cost-monet-v1.json')['truth']
    else:
        assert population=='dev';qr=source.role('dev',4096);pos=q['dense_positions'];qr=sources.Role(source,qr.name,qr.rows[pos],qr.ids[pos])
        pca_binding=read(ROOT/'data/monet/density-truth-v1/complete.json')['records']['clean-1000000']['arrays']
    assert np.array_equal(q['ids'][pos],qr.ids)
    def original(rows):
        x=source.store.read_rows(np.asarray(rows,np.int64),dtype=np.float32);assert x.shape==(len(rows),1536)
        norm=np.linalg.norm(x,axis=1,keepdims=True);assert np.isfinite(x).all() and np.all(norm>0);return x/norm
    query=original(qr.rows);order=np.argsort(ref.rows,kind='stable');digest=hashlib.sha256()
    def blocks():
        for a in range(0,len(ref),20000):
            ix=order[a:a+20000];x=original(ref.rows[ix]);digest.update(ref.rows[ix].tobytes());digest.update(x.tobytes());yield ref.ids[ix],x
    with threadpool_limits(limits=8):tr,timing=density_cpu.stream_truth(query,qr.ids,blocks(),len(ref))
    pca=dict(np.load(checked(pca_binding)));assert np.array_equal(pca['query_ids'],tr['query_ids']);overlap=[]
    for i in range(len(query)):
        a,b=tr['offsets'][i:i+2];c,d=pca['offsets'][i:i+2];weights={int(k):float(v) for k,v in zip(tr['ids'][a:b],tr['weights'][a:b])}
        overlap.append(sum(min(weights.get(int(k),0),float(v)) for k,v in zip(pca['ids'][c:d],pca['weights'][c:d]))/15)
    overlap=np.asarray(overlap);out=ROOT/'data/monet/original-dino-truth-v1';out.mkdir(exist_ok=True);path=out/(population+'.npz')
    np.savez_compressed(path,**tr,eligible_counts=np.full(len(query),len(ref),np.int64),pca_fractional_overlap=overlap)
    immutable(ROOT/'reports'/f'original-dino-{population}-v1.json',dict(status='complete',registration=bind(REG),population=population,queries=len(query),references=len(ref),truth=bind(path),pca_truth=pca_binding,
        roles=bind(source.role_path),raw_source_bindings=source.source_bindings,normalized_original_source_chunk_sha256=digest.hexdigest(),
        query_ids_sha256=array_sha256(np.asarray(qr.ids,np.int64)),reference_ids_set_sha256=array_sha256(np.sort(np.asarray(ref.ids,np.int64))),
        mean_fractional_neighbor_overlap=float(overlap.mean()),quantile_levels=[0,.05,.1,.5,.9,.95,1],overlap_quantiles=np.quantile(overlap,[0,.05,.1,.5,.9,.95,1]).tolist(),
        zero_overlap_fraction=float(np.mean(overlap==0)),conditional_family_interval=profiles.mean_intervals(overlap[:,None],q['families'][pos]),
        original_cutoff_quantiles=np.quantile(tr['cutoff'],[0,.1,.5,.9,1]).tolist(),pca_cutoff_quantiles=np.quantile(pca['cutoff'],[0,.1,.5,.9,1]).tolist(),
        timing=timing,validity='Both truth paths use the same eligible source IDs and exhaustive FP64 comparisons with complete fractional ties.',
        mechanism='Representation-level source-neighbor retention; not a learned-map or population-universality claim.',promotion='Not assessed.',elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
