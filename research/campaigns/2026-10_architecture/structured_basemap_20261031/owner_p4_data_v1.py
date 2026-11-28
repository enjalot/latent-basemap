"""P4 canonical query/calibration input and full frozen source truth on CPU."""
from pathlib import Path
import hashlib
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_r4_truth_v1 import CanonicalRows,bundle


def source(spec,out):
    from .owner_p4_worker_v1 import environment,inputs
    _,torch,guard=environment(spec);scientific,reader,guard2=inputs(spec)
    try:
        from .owner_r4_assets_v1 import save_array
        families=np.load(checked(scientific['source_identity']['components']),mmap_mode='r',allow_pickle=False)
        records={}
        for role_name,count,label in [('dev',4096,'query'),('train_A_1000000',16384,'calibration')]:
            role=reader.role(role_name,count);order=np.argsort(role.rows,kind='stable')
            raw=np.empty((count,768),np.float32)
            for start in range(0,count,20000):
                selected=order[start:start+20000];raw[selected]=role[selected]
            directory=out/'retained'/label;directory.mkdir()
            records[label]=dict(canonical=save_array(directory/'canonical.npy',raw),ids=save_array(directory/'ids.npy',np.asarray(role.ids,np.int64)),families=save_array(directory/'families.npy',np.asarray(families[role.rows],np.int64)),role=reader.roles['records'][role_name],rows=count,canonical_bytes_sha256=hashlib.sha256(raw.tobytes()).hexdigest())
        return dict(roles=records,source_identity=scientific['source_identity'],source_read_seconds=reader.read_seconds,source_pca_seconds=reader.pca_seconds,scope='Exact declared query4096 and training-calibration16384; no protected role or new source representation.')
    finally:reader.close()


def truth(spec,out):
    from .architecture_truth_v1 import build_truth
    scientific=read(checked(spec['scientific']));scoring=read(checked(spec['scoring']));inputs=read(spec['data_result'])['result'];cached=read(spec['r4_cache_result'])['result']
    reference_count=spec['references'];query=inputs['roles']['query'];reference=cached['roles']['reference_clean']
    if reference_count not in (65536,262144) or query['rows']!=4096:raise ValueError('Frozen P4 tiers/queries required')
    if cached['canonical']['reference_clean']['shape'][0]!=1000000:raise ValueError('Complete authenticated reused reference cache required')
    r4science=read(checked(read(spec['r4_cache_result'])['scientific_registration']))
    if r4science['p1_source_identity']!=scientific['source_identity']:raise ValueError('Different inherited MONET source identity')
    registered=next(v for v in scoring['profiles'] if v['reference_prefix']==reference_count)
    if query['role']!=registered['query_role'] or reference['parent']!=registered['reference_role']:raise ValueError('P4 exact role definitions differ')
    q=CanonicalRows(query['canonical']);r=CanonicalRows(cached['canonical']['reference_clean'],reference_count)
    try:
        qi=np.load(checked(query['ids']),allow_pickle=False);qf=np.load(checked(query['families']),allow_pickle=False)
        ri=np.load(checked(reference['ids']),allow_pickle=False)[:reference_count];rf=np.load(checked(reference['families']),allow_pickle=False)[:reference_count]
        result=build_truth(q,r,qi,ri,qf,rf,provenance=dict(scientific=spec['scientific'],scoring=spec['scoring'],query=query,reference=reference,reference_count=reference_count,reused_cache=bind(spec['r4_cache_result']),cost='Cache construction charged once toR4; P4 pays all new reads, truth and consumers.'),query_batch_rows=32,reference_chunk_rows=20000,maximum_tied_entries=1000000)
        record=bundle(out/'retained/truth.npz',result);write(out/'retained/truth.json',record)
        return dict(truth=bind(out/'retained/truth.json'),reference_count=reference_count,queries=4096,query_ids=query['ids'],query_families=query['families'],reference_ids=reference['ids'],reference_families=reference['families'],source_reference=cached['canonical']['reference_clean'],timing=result['timing'])
    finally:q.close();r.close()


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    begun=time.monotonic();guard=threadpool_limits(1)
    try:
        result=globals()[spec['operation']](spec,out)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-begun))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-begun));raise

if __name__=='__main__':main(sys.argv[1])
