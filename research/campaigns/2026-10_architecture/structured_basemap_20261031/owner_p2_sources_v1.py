"""P2 source-only full development inputs and frozen source cohorts.

No fitted P2 outputs enter the source-region or support-distance definitions.
Existing canonical reference/training arrays are reused without duplication.
"""
from pathlib import Path
import hashlib
import json
import sys
import time
import traceback
from .durable_common import bind,checked,read,write


def prepare(spec,out,np,torch):
    from .sources import Source
    from .p1_pipeline_v1 import clamp_known_import_effects
    from .owner_r4_assets_v1 import save_array
    from .architecture_truth_v1 import ordered_distances
    scientific=read(checked(spec['scientific']));scoring=read(checked(spec['scoring']))
    cache_record=read(checked(spec['source_cache_result']));cached=cache_record['result']
    previous=read(checked(cache_record['scientific_registration']))
    if previous['p1_source_identity']!=scientific['source_identity']:
        raise ValueError('Canonical source identities differ')
    source=Source('openalex');guard,_=clamp_known_import_effects()
    canonical={key:value for key,value in cached['canonical'].items()}
    roles={key:value for key,value in cached['roles'].items()}
    arrays=[]
    try:
        if source.role_path!=Path(scientific['source_identity']['roles']['path']):
            raise ValueError('Source roles changed')
        role=source.role('dev',4096)
        values=np.ascontiguousarray(role[:4096])
        if values.shape!=(4096,768) or values.dtype!=np.float32:raise ValueError('Full fixed4096 query source required')
        old=np.load(checked(cached['canonical']['dev']),mmap_mode='r',allow_pickle=False);arrays.append(old)
        if not np.array_equal(values[:len(old)].view(np.uint32),old.view(np.uint32)):
            raise ValueError('Previously cached query source prefix differs')
        canonical['dev']=dict(**save_array(out/'retained/dev-canonical.npy',values),
            canonical_bytes_sha256=hashlib.sha256(values.tobytes()).hexdigest())
        components=np.load(checked(scientific['source_identity']['components']),mmap_mode='r',allow_pickle=False);arrays.append(components)
        roles['dev']=dict(parent=source.roles['records']['dev'],rows=4096,
            ids=save_array(out/'retained/dev-ids.npy',np.asarray(role.ids,np.int64)),
            families=save_array(out/'retained/dev-families.npy',np.asarray(components[role.rows],np.int64)))
        train=np.load(checked(canonical['train_A_1000000']),mmap_mode='r',allow_pickle=False);arrays.append(train)
        support=np.array(train[:16384],dtype=np.float32,copy=True)
        training_regions=np.zeros(len(train),np.uint8)
        for coordinate in range(4):training_regions|=(np.asarray(train[:,coordinate])>=0).astype(np.uint8)<<coordinate
        training_counts=np.bincount(training_regions,minlength=16)
        training_region_binding=save_array(out/'retained/training-source-regions.npy',training_regions)
        records={}
        for panel,role_name,count in (('clean','dev',4096),('fitted','fitted_A',512),('unseen_fitted','dev',512)):
            q=np.load(checked(canonical[role_name]),mmap_mode='r',allow_pickle=False)
            ids=np.load(checked(roles[role_name]['ids']),allow_pickle=False)[:count]
            families=np.load(checked(roles[role_name]['families']),allow_pickle=False)[:count]
            regions=np.zeros(count,np.uint8)
            for coordinate in range(4):regions|=(np.asarray(q[:count,coordinate])>=0).astype(np.uint8)<<coordinate
            minimum=np.empty(count,np.float64)
            for first in range(0,count,32):
                matrix=ordered_distances(np.array(q[first:min(first+32,count)],copy=True),support)
                minimum[first:first+len(matrix)]=matrix.min(axis=1)
            order=np.lexsort((ids,minimum));quartiles=np.empty(count,np.uint8)
            quartiles[order]=(4*np.arange(count)//count).astype(np.uint8)
            directory=out/'retained'/panel;directory.mkdir()
            records[panel]=dict(ids=save_array(directory/'ids.npy',ids),families=save_array(directory/'families.npy',families),
                regions=save_array(directory/'source-regions.npy',regions),support_distance=save_array(directory/'support-distance.npy',minimum),
                support_quartiles=save_array(directory/'support-quartiles.npy',quartiles),region_counts=np.bincount(regions,minlength=16).tolist(),
                support_counts=np.bincount(quartiles,minlength=4).tolist(),distinct_families=int(len(np.unique(families))),
                support_scope='Minimum ordered FP64 squaredL2 to first16384 original-order training rows, not all1M support; exact zero and ties retained.')
            q._mmap.close()
            write(out/'progress.json',dict(completed_source_cohorts=list(records)))
        return dict(canonical=canonical,roles=roles,cohorts=records,training_regions=training_region_binding,
            training_region_counts=training_counts.tolist(),source_only=True,
            scientific=spec['scientific'],scoring=spec['scoring'],reused_source=spec['source_cache_result'],
            source_density_cohorts='Remain dependent on complete source truth, fixed by the registered source-cutoff/stable-ID rank before model quality.',
            scope='No candidate coordinates, fitted quality or protected roles were read. Every prospective harm cohort is retained regardless of size.')
    finally:
        for array in arrays:
            if getattr(array,'_mmap',None) is not None:array._mmap.close()
        source.close()


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    begun=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=prepare(spec,out,np,torch)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-begun))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-begun,scientific_rejection=False));raise


if __name__=='__main__':main(sys.argv[1])
