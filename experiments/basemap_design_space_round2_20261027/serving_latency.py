"""Balanced paired timing after initial science; no new retrieval/model outcomes."""
from .common import *
from .jobs import spec,enqueue
from .substrate import DATASETS
import numpy as np
import sys,time,gc
REG=ROOT/'registrations/serving-balanced-latency-v1.json'
OUT=ROOT/'reports/serving-balanced-latency-v1.json'

def register():
    immutable(REG,dict(status='registered',experiment_id='BDS-R2-serving-balanced-latency-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),
      reason='Initial endpoint timings ran during independent studies and do not provide paired latency uncertainty. Measure fixed endpoints under balanced order and retain per-query samples. This is serving instrumentation, not fit-seed replication or confirmation.',
      protocol='After all39initial student/growth fits andscores complete, use64fixed evenly spaced queries per dataset/width,16warmqueries,3cycles with cyclically balanced four-index order. CompareFlatFP32,FlatSQ8,IVFSQ8nprobe32/128, request4096, fourFAISS/BLASthreads. No model/codec/index parameter or query population choice from newquality outcomes.',
      controls='Same full reference codes/training calibration and frozenIVFSQ artifacts. Native2cache unchanged. Record other live numerical jobs atstart/end. Reserve20CPUslots/84GiB to limit competing numerical memory bandwidth; up to4CPUslots/12GiB remain for independentGPUfit ifneeded. Actual consumption separately measured.',
      uncertainty='10000 pairedquery-cluster bootstrap draws ofp95andp50 latency ratios vsFlatFP32,95% descriptiveintervals. Three timingpasses are withinquery observations, not new query families or scientific fitseeds. Raw latencies retained. Allreferencebundle plusnativequery-modelbytes reported separately.',
      gates='Originalqualitygatesandlatencythresholds unchanged. This receipt refines cost uncertainty only; initialtimings are retained. No timing-basedselection ofconfiguration.',
      forecast=dict(cpu_wall=600,threads_reserved=20,faiss_threads=4,host_reserved_gib=84,actual_expected_peak_gib=8,new_disk_gib=.02,gpu_h=0),stopping='One fixed balancedmeasurement. No repetitionuntilafavorable ratio. Materialcompetingload is reported.'))
    deps=[]
    for ds in DATASETS:
        for kind,arms in [('teacher',['native','relational','frame','anchor','frame_anchor']),('propagation',['native','raw_distinct','cal_distinct','cal_distinct_bias','cal_average_bias']),('growth',['simultaneous','random_batches','coherent_batches'])]:
            for arm in arms:deps.append(dict(path=str(ROOT/'scores'/f'{kind}-{ds}-{arm}.json'),status='complete'))
        for w in [32,96]:deps.append(dict(path=str(ROOT/'scores'/f'serving-probe128-{ds}-{w}.json'),status='complete'))
    enqueue(spec('19-serving-balanced-latency',MODULE+'.serving_latency',['run'],threads=20,memory=84,seconds=600,disk=.02,outputs=[OUT],card='P5',experiment='BDS-R2-serving-balanced-latency-v1',registration=REG,sources=[__file__,Path(__file__).with_name('common.py')]),deps)

def live():
    return [p.parent.name for p in (ROOT/'jobs').glob('*/state.json') if read(p)['status']=='running']

def run():
    import faiss
    from threadpoolctl import threadpool_limits
    started=time.monotonic();faiss.omp_set_num_threads(4);before=live();records={};raw={};rng=np.random.default_rng(2026102798)
    with threadpool_limits(limits=4):
        for ds in DATASETS:
            a=read(ROOT/'data'/ds/'audit.json');prep=read(ROOT/'data'/ds/'serving.json')
            for w in [32,96]:
                e=prep['artifacts'][str(w)];codes=np.load(checked(e['reference']),mmap_mode='r');tq=np.load(checked(e['training_query']));q=tq['query'];prior=read(ROOT/'scores'/f'serving-{ds}-{w}.json');indices=[]
                fp=faiss.IndexFlatL2(w);fp.add(np.asarray(codes));indices.append(fp)
                sq=faiss.IndexScalarQuantizer(w,faiss.ScalarQuantizer.QT_8bit,faiss.METRIC_L2);sq.train(tq['training']);sq.add(np.asarray(codes));indices.append(sq)
                for nprobe in [32,128]:
                    v=faiss.read_index(str(checked(prior['retained_index'])));v.nprobe=nprobe;indices.append(v)
                positions=np.linspace(0,len(q)-1,64,dtype=int)
                for j in positions[:16]:
                    for index in indices:index.search(q[j:j+1],4096)
                lat=np.empty((64,3,4),np.float64)
                for rep in range(3):
                    for row,j in enumerate(positions):
                        for k in (np.arange(4)+row+rep)%4:
                            tick=time.perf_counter();indices[k].search(q[j:j+1],4096);lat[row,rep,k]=time.perf_counter()-tick
                point=np.quantile(lat.reshape(-1,4),[.5,.95],axis=0);boot=[]
                for _ in range(100):
                    draw=rng.integers(64,size=(100,64));sample=lat[draw].reshape(100,192,4);v=np.quantile(sample,[.5,.95],axis=1);boot.append(v/v[:,:,:1])
                ratios=np.concatenate(boot,axis=1);key=ds+'-'+str(w);raw[key]=lat
                records[key]=dict(endpoint_order=['flat-fp32','flat-sq8','ivf32-sq8','ivf128-sq8'],p50_ms=(point[0]*1000).tolist(),p95_ms=(point[1]*1000).tolist(),p50_ratio_vs_flatfp32=(point[0]/point[0,0]).tolist(),p95_ratio_vs_flatfp32=(point[1]/point[1,0]).tolist(),ratio_ci95=np.quantile(ratios,[.025,.975],axis=1).tolist(),native_query_model_bytes=Path(a['parent_model']['path']).stat().st_size,query_rows=64,repeats=3,threads=4)
                del indices,fp,sq,v;gc.collect()
    path=ROOT/'reports/serving-balanced-latency-v1.npz';np.savez(path,**raw);immutable(OUT,dict(status='complete',experiment_id='BDS-R2-serving-balanced-latency-v1',registration=bind(REG),records=records,raw_timings=bind(path),live_jobs_before=before,live_jobs_after=live(),elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
