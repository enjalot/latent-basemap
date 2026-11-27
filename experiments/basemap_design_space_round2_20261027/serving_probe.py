"""One fixed candidate-budget diagnostic, no codec/model/index retraining."""
from .common import *
from .jobs import spec,enqueue
from .substrate import DATASETS
from . import serving
import numpy as np
import sys,time,gc,resource
REG=ROOT/'registrations/serving-probe128-v1.json'

def register():
    immutable(REG,dict(status='registered',experiment_id='BDS-R2-serving-probe128-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),scoring=bind(serving.__file__),
       observed='Exposed initial OpenAlex/FineWeb endpoints show tiny SQ loss but roughly1-3ppB250 and2-5ppB2000 loss from nprobe32. MONET outcomes are not required to admit the same fixed cross-dataset diagnostic.',
       hypothesis='Most broad-quality loss is coarse candidate exclusion and can be recovered by fourfold candidate-list coverage at a bounded latency cost; quantization is not the limiting factor.',
       intervention='Reload each of the six existing IVFSQ8 indices unchanged, set nprobe128 once, keep same32/96PCA, codec, roles and1024development queries. No retraining, query expansion, threshold selection or additional nprobe values. Initial nprobe32 gates/outcomes retained.',
       evaluation='Same sixbudgets, full cutoff ties, inverse/zero/density tails, source excess and128queries x3 single-query latency passes at4096 candidates. Paired99.5833%family CIs relative to initial32probe and exhaustiveSQ8. Initial quality/utility margins apply descriptively as anewmechanism experiment, not retroactivepromotion.',
       qualification='Original serving-qualified scalar witnesses and range/reload receipts required. Report all six cells, including any failure or resource-limited case.',
       forecast=dict(cpu_wall_each=600,threads=4,host_gib=8,new_disk_gib=.06,gpu_h=0),stopping='One fourfold expansion only. Remaining misses or cost failures stay unresolved within this configuration; no open-ended search-budget sweep.'))
    for ds in DATASETS:
        for width in [32,96]:
            enqueue(spec(f'17-serving-probe128-{ds}-{width}',MODULE+'.serving_probe',['run',ds,str(width)],threads=4,memory=8,seconds=600,disk=.01,outputs=[ROOT/'scores'/f'serving-probe128-{ds}-{width}.json'],card='P5',experiment='BDS-R2-serving-probe128-v1',registration=REG,sources=[__file__,serving.__file__,Path(__file__).with_name('common.py')]),[dict(path=str(ROOT/'scores'/f'serving-{ds}-{width}.json'),status='complete'),dict(path=str(ROOT/'reports'/f'serving-qualification-{ds}.json'),status='complete')])

def run(ds,width):
    import faiss
    from experiments.openalex_scale48_20261024.public_source import Source
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.benchmark_20261019 import metrics
    from experiments.basemap_design_space_20261027.code_learning_screen import interval
    from threadpoolctl import threadpool_limits
    started=time.monotonic();width=int(width);faiss.omp_set_num_threads(4);folder=ROOT/'data'/ds;prep=read(folder/'serving.json');priorpath=ROOT/'scores'/f'serving-{ds}-{width}.json';prior=read(priorpath);qualification=read(ROOT/'reports'/f'serving-qualification-{ds}.json');assert qualification['qualification_passed'];a=read(folder/'audit.json');entry=prep['artifacts'][str(width)];tq=np.load(checked(entry['training_query']));q=tq['query'];pos=tq['query_positions'];source=Source(ds);meta,t=_load_truth_panel(checked(prep['truth']).parent);groups=np.load(checked(a['query_components']))[pos];idx=faiss.read_index(str(checked(prior['retained_index'])));assert idx.nprobe==32;idx.nprobe=128
    with threadpool_limits(limits=4):
        queries=np.linspace(0,len(q)-1,128,dtype=int)
        for j in queries[:16]:idx.search(q[j:j+1],4096)
        lat=[]
        for repeat in range(3):
            for j in queries:
                tick=time.perf_counter();idx.search(q[j:j+1],4096);lat.append(time.perf_counter()-tick)
        tick=time.monotonic();D,I=idx.search(q,16384);batch=time.monotonic()-tick;v,receipt=serving.quality(D,I,source,pos,meta,t);p=ROOT/'scores'/f'serving-probe128-{ds}-{width}.npz';np.savez(p,**v);rec=v['recall'];density=np.digitize(t['cutoff'][pos],np.quantile(t['cutoff'][pos],[.25,.5,.75]));contrasts={}
        for key in ['ivf-sq8','flat-sq8','flat-fp32']:
            before=np.load(checked(prior['results'][key]['arrays']))['recall'];contrasts[key]=interval(rec-before,groups,.05/12)
    source.close();immutable(ROOT/'scores'/f'serving-probe128-{ds}-{width}.json',dict(status='complete',experiment_id='BDS-R2-serving-probe128-v1',registration=bind(REG),prior=bind(priorpath),qualification=bind(ROOT/'reports'/f'serving-qualification-{ds}.json'),dataset=ds,width=width,nprobe=128,arrays=bind(p),means=rec.mean(0).tolist(),interval=interval(rec,groups,.05/12),zero_fraction=(rec==0).mean(0).tolist(),zero_interval=interval((rec==0).astype(float),groups,.05/12),candidate_truth_mass=float(v['candidate_truth_mass'].mean()),inverse=dict(quantiles=np.quantile(v['inverse'],[.5,.9,.95,1],axis=0).tolist(),censored_above10000=(v['inverse']>10000).mean(0).tolist()),source_excess=metrics._distance_excess_summary(v['source_excess']),source_density={str(k):dict(rows=int((density==k).sum()),means=rec[density==k].mean(0).tolist(),zero_fraction=(rec[density==k]==0).mean(0).tolist()) for k in np.unique(density)},contrasts=contrasts,latency=dict(p50_ms=float(np.quantile(lat,.5)*1000),p95_ms=float(np.quantile(lat,.95)*1000),p99_ms=float(np.quantile(lat,.99)*1000),queries=128,repeats=3,threads=4,returned_candidates=4096),quality_batch_seconds=batch,index_bytes_unchanged=True,native_display_bitwise_unchanged=True,elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
