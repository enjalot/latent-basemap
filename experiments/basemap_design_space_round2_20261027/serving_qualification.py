"""Independent complete-reference scalar witnesses and whole-serving-bundle costs."""
from .common import *
from .jobs import spec,enqueue
from .substrate import DATASETS
import numpy as np
import sys,time
REG=ROOT/'registrations/serving-qualification-v1.json'

def register():
    from . import serving
    immutable(REG,dict(status='registered',experiment_id='BDS-R2-serving-qualification-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),serving=bind(serving.__file__),
      purpose='Implement the separately reported complete-reference canonicalFP64 witnesses promised by serving-v1 before interpreting any endpoint. Four fixedqueries0/341/682/1023, both32/96 widths and all three datasets. Compare actualFAISSFP32 distances/sort against canonicalFP64, report top15 turnover and maximum distance error. Index/pipeline cost audit adds nativequery-model bytes to the reference-cache bundle; both definitions are reported.',
      validity='Finite distances, no negative indices, same physicalIDs; every scalarFP64 top15 point must appear in FAISS top64, else stop interpretation for that width. This is a bounded rank-witness tolerance, not bitwise distance equality. Record actualtop15 difference rather than hide arithmetic effects. SQ and IVF actual quality remain separately measured against original source truth.',
      forecast=dict(cpu_wall_each=300,threads=2,host_gib=8,new_disk_gib=.01),stopping='No tuning of indices or data. A failed witness requires a new evaluation identity; current endpoint cannot be interpreted as qualified.'))
    for ds in DATASETS:
        enqueue(spec('10b-serving-qualify-'+ds,MODULE+'.serving_qualification',['run',ds],threads=2,memory=8,seconds=300,disk=.003,outputs=[ROOT/'reports'/f'serving-qualification-{ds}.json'],card='P5',experiment='BDS-R2-serving-qualification-v1',registration=REG,sources=[__file__,serving.__file__,Path(__file__).with_name('common.py')]),[dict(path=str(ROOT/'data'/ds/'serving.json'),status='complete')])

def run(ds):
    import faiss
    from experiments.benchmark_20261019.metrics import _map_distance
    from threadpoolctl import threadpool_limits
    started=time.monotonic();faiss.omp_set_num_threads(2);a=read(ROOT/'data'/ds/'audit.json');p=read(ROOT/'data'/ds/'serving.json');native_model_bytes=Path(a['parent_model']['path']).stat().st_size;result={}
    with threadpool_limits(limits=2):
        for width in [32,96]:
            e=p['artifacts'][str(width)];r=np.load(checked(e['reference']),mmap_mode='r');q=np.load(checked(e['training_query']))['query'];idx=faiss.IndexFlatL2(width);idx.add(np.asarray(r));D,I=idx.search(q,64);checks=[]
            for j in [0,341,682,1023]:
                d=_map_distance(q[j],r);order=np.lexsort((np.arange(len(r)),d))[:15];contained=bool(np.isin(order,I[j]).all());assert contained,(ds,width,j)
                checks.append(dict(query=j,canonical_top15_contained_in_faiss64=contained,top15_overlap=float(np.isin(order,I[j,:15]).mean()),max_top64_distance_error=float(np.max(np.abs(D[j]-d[I[j]])))))
            result[str(width)]=checks
    immutable(ROOT/'reports'/f'serving-qualification-{ds}.json',dict(status='complete',qualification_passed=True,experiment_id='BDS-R2-serving-qualification-v1',registration=bind(REG),witnesses=result,native_query_model_bytes=native_model_bytes,cost_scope='serving-v1 bundle is reference index+IDs+native2 referencecache+PCA parameters. Add native_query_model_bytes for a pointwise-query display bundle; compute this same addition for every endpoint. Native query projection latency remains outside measured retrieval latency.',elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
