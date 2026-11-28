"""Real-support insertion arithmetic regression after a rejected witness."""
import numpy as np
from .common import *
from .teacher import setup,insert
from .project import parent_path,coordinates
from .sources import Source
from .tiles import grid_from_training,numpy_owner

def run():
    setup();results=[]
    for ds in ('openalex-denseon','monet-dino-pca768'):
        source=Source(ds);parent=read(parent_path(ds,65536))
        base=np.array(coordinates(parent,'train_2m'),copy=True);grid=grid_from_training(base)
        rows=np.array([0,1,31,2048,4095]);q=np.array(coordinates(parent,'dev_queries')[rows],copy=True)
        ids=source.arrays('dev_queries')[1][rows]
        anchors=np.load(ROOT/'teacher-neighbors'/ds/'dev_queries.indices.npy')[rows]
        for arm in ('unconstrained','tile_only','ghost'):
            key=f'{ds}-65536-N2-teacher_{arm}-s42'
            folder=ROOT/'failed-attempts'/f'{key}-v1'
            for z in (2,3):
                train=np.load(folder/f'train_2m.z{z}.npy')
                full,detail=insert(q,ids,anchors,base,train,grid,z,arm)
                reverse,_=insert(q[::-1].copy(),ids[::-1].copy(),anchors[::-1].copy(),base,train,grid,z,arm)
                np.testing.assert_array_equal(full,reverse[::-1])
                for i in (0,2,4):
                    single,_=insert(q[i:i+1],ids[i:i+1],anchors[i:i+1],base,train,grid,z,arm)
                    np.testing.assert_array_equal(single[0],full[i])
                if arm!='unconstrained':np.testing.assert_array_equal(numpy_owner(full,grid,z),numpy_owner(q,grid,z))
                results.append(dict(dataset=ds,arm=arm,level=z,rows=rows.tolist(),steps=256,
                    batch_permutation_bitwise_equal=True,single_rows_bitwise_equal=[0,31,4095],
                    canonical_arithmetic_batch=1024,diagnostics=detail))
                print('fixed-batch review passed',ds,arm,z,flush=True)
        source.close()
    write(ROOT/'reports/coordinate-teacher-fixed-batch-review-v2.json',dict(status='passed',results=results,
        source=bind(Path(__file__).with_name('teacher.py')),
        registration=bind(ROOT/'registrations/coordinate-teacher-fixed-batch-v2.json'),completed_utc=now()))

if __name__=='__main__':run()
