"""Complete-reference source-distinct collision diagnostics for fixed P1 R1 maps."""
from pathlib import Path
import gc
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_r4_truth_v1 import CanonicalRows,bundle
from .architecture_collisions_v1 import profile as collision_profile


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    begun=time.monotonic();guard=threadpool_limits(1);reader=None
    try:
        cached=read(spec['source_cache_result'])['result'];routing=read(spec['projection_result'])['result'];scoring=read(checked(spec['scoring']))
        results={};unresolved={}
        for role in ('reference_clean','train_A_1000000'):
            reader=CanonicalRows(cached['canonical'][role]);ids=np.load(checked(cached['roles'][role]['ids']),allow_pickle=False)
            for definition in scoring['maps']:
                name=definition['id'];member=definition['membership'];ident=name+'--'+role
                if member is not None and not routing['validity'][member]['hard_route_qualified']:
                    unresolved[ident]='Unresolved registered map state; no substitute.';continue
                key='root2' if definition['coordinate']=='retained-small-A4M-root2' else definition['coordinate']
                if key not in routing['coordinates'][role]:
                    unresolved[ident]='Missing qualified local map export; no substitute.';continue
                coordinates=np.load(checked(routing['coordinates'][role][key]),mmap_mode='r',allow_pickle=False)
                membership=None if member is None else np.load(checked(routing['memberships'][member][role]),allow_pickle=False)
                record=collision_profile(coordinates,reader,ids,membership=membership);directory=out/'retained'/ident;directory.mkdir()
                views={}
                for view in ('raw_coordinates','display_addresses'):
                    if record[view] is not None:
                        result=bundle(directory/(view+'.npz'),record[view]);write(directory/(view+'.json'),result);views[view]=bind(directory/(view+'.json'))
                results[ident]=dict(views=views,policy=record['policy'],seconds=record['elapsed_seconds'],map=definition,coordinate_binding=routing['coordinates'][role][key],source_binding=cached['canonical'][role],rows=len(ids))
                coordinates._mmap.close();del record,coordinates,membership;gc.collect()
                write(out/'progress.json',dict(completed=list(results),elapsed_seconds=time.monotonic()-begun))
            reader.close();reader=None
        write(out/'result.json',dict(status='complete',result=dict(collisions=results,unresolved=unresolved,elapsed_seconds=time.monotonic()-begun,scope='Complete frozen1M clean and fitting references. Raw coordinate and exact chart-coordinate addresses, with full canonical source equality; no population sampling or direction-wide gate.')))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-begun));raise
    finally:
        if reader is not None:reader.close()

if __name__=='__main__':main(sys.argv[1])
