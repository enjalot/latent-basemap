"""Independent saved-window and graph checks; never rerun a local optimizer."""
from datetime import datetime, timezone
import argparse
import hashlib
import json
import mmap
from pathlib import Path
import resource
import shutil
import time
import numpy as np
from threadpoolctl import threadpool_limits

C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
START=time.monotonic()


def read(path):return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def guard():
    assert time.monotonic()-START<600
    assert shutil.disk_usage(C).free>150*2**30
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<12*2**30
    available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    assert available>16*2**30


def exited(study):
    for name in ['launch.json','worker-launch.json']:
        launch=read(study/name);p=Path('/proc',str(launch['pid']),'stat')
        assert not p.exists() or p.read_text().rsplit(')',1)[1].split()[19]!=str(launch['start_ticks'])


def fullsort_witnesses(features,neighbors,distances,rows):
    x=features.astype(np.float64);x/=np.sqrt(np.sum(x*x,axis=1))[:,None]
    matrix=np.clip(1-x@x[rows].T,0,2)
    recalls=[];maximum=0.
    for j,q in enumerate(rows):
        values=matrix[:,j];values[q]=np.inf
        radius=np.sort(values)[13]
        inner=np.flatnonzero(values<radius-1e-12)
        tied=np.flatnonzero(abs(values-radius)<=1e-12)
        nn=neighbors[q][neighbors[q]!=q][:14]
        mass=sum(int(v in inner)+(14-len(inner))/len(tied)*int(v in tied) for v in nn)
        recalls.append(float(mass/14))
        expected=np.clip(1-x[neighbors[q]]@x[q],0,2)
        maximum=max(maximum,float(abs(expected-distances[q]).max()))
    assert maximum<2e-6
    return recalls,maximum


def run(phase):
    vectors=np.load(C/'large-tsne-2m-v1/graph/anchor-vectors.f32.npy',mmap_mode='r')
    studies=[C/f'local-window-preflight-v{v}' for v in [1,2]] if phase=='preflight' else [C/'window-graph-v1']
    for study in studies:
        guard();exited(study)
        destination=study/'independent-array-audit.json';assert not destination.exists()
        terminal=read(study/'terminal.json');summary=read(study/'complete.json')
        assert terminal['status']==summary['status']=='complete' and terminal['complete_sha256']==sha(study/'complete.json')
        records=summary['windows'];evidence=[]
        for r in records:
            guard();d,k=r['dimension'],r['center_id'];key=f'{d}d-c{k:03d}'
            path=study/key if phase=='preflight' else study/'graphs'/key
            assert read(path/'complete.json')==r
            for name,digest in r['files'].items():assert sha(path/name)==digest
            ids=np.load(path/'anchor_indices.u32.npy')
            expected=np.load(C/'hierarchical-preflight-v1'/f'windows-{d}d.u32.npy',mmap_mode='r')[k]
            np.testing.assert_array_equal(ids,expected)
            neighbors=np.load(path/'knn-indices.i32.npy');distances=np.load(path/'knn-distances.f32.npy')
            assert neighbors.shape==distances.shape==(47059,15)
            assert np.all((neighbors>=0)&(neighbors<47059)) and np.isfinite(distances).all() and (distances>=0).all()
            assert np.all(np.diff(np.sort(neighbors,axis=1),axis=1)>0)
            if phase=='graphs':
                np.testing.assert_array_equal(neighbors[:,0],np.arange(47059));assert (distances[:,0]==0).all()
            quality=r['graph_audit'] if phase=='preflight' else r['quality']
            features=np.array(vectors[ids],dtype=np.float32)
            values,error=fullsort_witnesses(features,neighbors,distances,quality['query_local_rows'])
            np.testing.assert_allclose(values,quality['per_query_recall'],atol=1e-13,rtol=0)
            alignment_error=None
            if phase=='preflight':
                local=np.load(path/'local.f32.npy').astype(np.float64);aligned=np.load(path/'aligned.f64.npy')
                a=r['alignment'];rotation=np.array(a['rotation']);offset=np.array(a['offset'])
                oracle=a['scale']*local@rotation+offset
                np.testing.assert_allclose(oracle,aligned,atol=2e-10,rtol=0)
                np.testing.assert_allclose(rotation.T@rotation,np.eye(d),atol=2e-12,rtol=0)
                alignment_error=float(abs(oracle-aligned).max())
            evidence.append({'dimension':d,'center':k,'mean_recall':float(np.mean(values)),
                'p10_recall':float(np.quantile(values,.1)),'max_distance_error':error,'alignment_max_error':alignment_error})
            vectors._mmap.madvise(mmap.MADV_DONTNEED)
            del features,neighbors,distances
        record={'status':'passed','completed_utc':datetime.now(timezone.utc).isoformat(),'complete_sha256':sha(study/'complete.json'),
            'original_processes_exited':True,'all_saved_hashes_and_window_roles_passed':True,
            'all32_query_recalls_each_window_recomputed_by_fullsort':True,'windows_checked':len(records),'witnesses':evidence,
            'graph_gate_reproduced':all(r['mean_recall']>=.95 and r['p10_recall']>=.9 for r in evidence),
            'seconds_since_auditor_start':time.monotonic()-START,'worker_sha256':sha(Path(__file__)),
            'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'final_test_queries_used':False}
        destination.write_text(json.dumps(record,indent=2)+'\n')
        print({k:v for k,v in record.items() if k!='witnesses'},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['preflight','graphs'],required=True)
    with threadpool_limits(limits=4):run(parser.parse_args().phase)
