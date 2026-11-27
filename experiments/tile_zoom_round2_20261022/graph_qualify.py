"""Strict equivalence and measured cost before enabling replay for large insertion."""
from .common import *
from .insertion import CachedInsertion
from .graph_insert import GraphInsertion
from .geometry import Geometry
from .tiles import grid_from_training
from .project import coordinates,parent_path
from .sources import Source
import numpy as np
import time


def run():
    from experiments.tile_zoom_20261022.teacher import setup
    torch=setup();results=[]
    for ds in ('openalex-denseon','monet-dino-pca768'):
        source=Source(ds);parent=read(parent_path(ds,262144));base=coordinates(parent,'train_2m');q=coordinates(parent,'dev_queries')
        ids=source.arrays('dev_queries')[1];grid=grid_from_training(base)
        anchors=np.load(read(OLDROOT/'teacher-neighbors262'/ds/'complete.json')['roles']['dev_queries']['neighbors']['path'])
        for geometry in ('parent','learned'):
            f=parent if geometry=='parent' else read(OLDROOT/'fits'/f'{ds}-262144-N2-teacher_tile_only-s42/fit_receipt.json')
            tc=coordinates(f,'train_2m',0 if geometry=='parent' else 3)
            old=CachedInsertion(base,tc,grid,3);new=GraphInsertion(base,tc,grid,3,geometry=Geometry(grid,3))
            total_old=total_new=0.
            for first in (0,1024,3072):
                take=slice(first,first+1024);t=time.monotonic();expected,detail=old.insert(q[take],ids[take],anchors[take]);total_old+=time.monotonic()-t
                t=time.monotonic();actual,other=new.insert(q[take],ids[take],anchors[take]);total_new+=time.monotonic()-t
                np.testing.assert_array_equal(expected.view(np.uint32),actual.view(np.uint32));assert detail==other
            ix=np.array([4095,17,2048,0,1023]);expected,detail=old.insert(q[ix],ids[ix],anchors[ix]);actual,other=new.insert(q[ix],ids[ix],anchors[ix])
            np.testing.assert_array_equal(expected.view(np.uint32),actual.view(np.uint32));assert detail==other
            for j in (0,2,4):
                single,_=new.insert(q[ix[j:j+1]],ids[ix[j:j+1]],anchors[ix[j:j+1]])
                np.testing.assert_array_equal(single.view(np.uint32),actual[j:j+1].view(np.uint32))
            torch.cuda.synchronize();t=time.monotonic()
            for _ in range(8):new.insert(q[:1024],ids[:1024],anchors[:1024])
            torch.cuda.synchronize();timing=time.monotonic()-t
            results.append(dict(dataset=ds,geometry=geometry,old_three_batches_seconds=total_old,new_three_batches_including_capture_seconds=total_new,
                graph_preparation_seconds=new.graph_preparation_seconds,replay_8192_seconds=timing,replay_rows_per_second=8192/timing,
                full_row_bitwise_coordinates_and_diagnostics=True,permutation_and_single_requests_bitwise=True))
            print('Graph qualified',results[-1],flush=True)
            del old,new;torch.cuda.empty_cache()
        source.close()
    write(ROOT/'reports/graph-insertion-qualification-v1.json',dict(status='passed',results=results,
        graph_source=bind(Path(__file__).with_name('graph_insert.py')),canonical_source=bind(Path(__file__).with_name('insertion.py')),
        registration=bind(ROOT/'registrations/graph-replay-cost-qualification-v1.json'),completed_utc=now()))

if __name__=='__main__':run()
