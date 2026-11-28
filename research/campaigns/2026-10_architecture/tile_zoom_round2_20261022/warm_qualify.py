from .common import *
from .graph_dose import GraphDoseInsertion
from .insertion import CachedInsertion
from .project import coordinates,parent_path
from .sources import Source
from .tiles import grid_from_training,numpy_owner
import numpy as np
import time


def run():
    from experiments.tile_zoom_20261022.teacher import setup
    torch=setup();results=[]
    for ds in ('openalex-denseon','monet-dino-pca768'):
        source=Source(ds);parent=read(parent_path(ds,262144));base=coordinates(parent,'train_2m');grid=grid_from_training(base)
        ids=source.arrays('dev_queries')[1];anchors=np.load(read(OLDROOT/'teacher-neighbors262'/ds/'complete.json')['roles']['dev_queries']['neighbors']['path'])
        for geometry in ('parent','learned'):
            meanfit=read(ROOT/'fits'/f'{ds}-262144-N2-r2_{geometry}_t0-s42/fit_receipt.json');centres=coordinates(meanfit,'dev_queries',3);tc=coordinates(meanfit,'train_2m',3)
            np.testing.assert_array_equal(numpy_owner(centres,grid,3),numpy_owner(coordinates(parent,'dev_queries'),grid,3))
            canonical=CachedInsertion(base,tc,grid,3)
            for steps in (16,64,256):
                cache=GraphDoseInsertion(base,tc,grid,3,steps=steps);t=time.monotonic()
                for rows in (np.arange(1024),np.array([4095,17,2048,0,1023])):
                    expected,detail=canonical.insert(centres[rows],ids[rows],anchors[rows],steps)
                    actual,other=cache.insert(centres[rows],ids[rows],anchors[rows],steps)
                    np.testing.assert_array_equal(actual.view(np.uint32),expected.view(np.uint32));assert detail==other
                single,_=cache.insert(centres[17:18],ids[17:18],anchors[17:18],steps)
                np.testing.assert_array_equal(single[0].view(np.uint32),actual[1].view(np.uint32))
                results.append(dict(dataset=ds,geometry=geometry,steps=steps,bitwise_passed=True,seconds=time.monotonic()-t))
                del cache;torch.cuda.empty_cache()
        source.close()
    write(ROOT/'reports/anchor-centred-qualification-v1.json',dict(status='passed',results=results,
        graph_source=bind(Path(__file__).with_name('graph_dose.py')),canonical_source=bind(Path(__file__).with_name('insertion.py')),
        registration=bind(ROOT/'registrations/anchor-centred-insertion-v1.json'),completed_utc=now()))
    print('Anchor-centred schedule qualification passed',flush=True)

if __name__=='__main__':run()
