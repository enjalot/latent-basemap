"""Full frozen density-population collision audits; exact canonical-source equality."""
from pathlib import Path
import sys,time,traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_m4_truth_v1 import Rows
from .owner_r4_truth_v1 import bundle
from .architecture_collisions_v1 import profile


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    start=time.monotonic();guard=threadpool_limits(1);reader=None
    try:
        source=read(spec['source_result'])['result'];projection=read(spec['projection_result'])['result'];results={}
        for population,role,n in [('query2048','query',2048),('reference1M','reference',1000000),('reference4M','reference',4000000)]:
            reader=Rows(source[role],np.arange(n));ids=np.load(checked(source[role]['ids']),allow_pickle=False)[:n]
            charts=np.load(checked(projection[role]['charts']),allow_pickle=False)[:n]
            for arm in ('H3','H4'):
                name=population+'-'+arm;coordinates=np.load(checked(projection[role][arm]),mmap_mode='r',allow_pickle=False)
                record=profile(coordinates[:n],reader,ids,membership=charts);folder=out/'retained'/name;folder.mkdir()
                views={}
                for view in ('raw_coordinates','display_addresses'):
                    write(folder/(view+'.json'),bundle(folder/(view+'.npz'),record[view]));views[view]=bind(folder/(view+'.json'))
                results[name]=dict(views=views,policy=record['policy'],seconds=record['elapsed_seconds'],rows=n,source=source[role],coordinates=projection[role][arm],membership=projection[role]['charts'])
                coordinates._mmap.close();write(out/'progress.json',dict(completed=list(results),elapsed_seconds=time.monotonic()-start))
            reader.close();reader=None
        write(out/'result.json',dict(status='complete',result=dict(collisions=results,scientific=spec['scientific'],scope='Six complete populations/twelve raw-coordinate and chart-address audits. Query rows reused at both tiers; exact source equality with signed-zero handling, no sampled population, collapse inference or family gate.'),elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise
    finally:
        if reader is not None:reader.close()


if __name__=='__main__':main(sys.argv[1])
