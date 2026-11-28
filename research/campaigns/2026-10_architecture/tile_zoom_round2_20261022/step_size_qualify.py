from .common import *
from .step_size_insertion import StepSizeInsertion
from .step_size_graph import StepSizeGraph
from .insertion import CachedInsertion
from .graph_insert import GraphInsertion
from .project import coordinates,parent_path
from .sources import Source
from .tiles import grid_from_training
import numpy as np
import time


def run():
    from experiments.tile_zoom_20261022.teacher import setup
    torch=setup();results=[];timing=[]
    for ds in ('openalex-denseon','monet-dino-pca768'):
        source=Source(ds);parent=read(parent_path(ds,262144));base=coordinates(parent,'train_2m');grid=grid_from_training(base)
        qb=coordinates(parent,'dev_queries');ids=source.arrays('dev_queries')[1]
        anchors=np.load(read(OLDROOT/'teacher-neighbors262'/ds/'complete.json')['roles']['dev_queries']['neighbors']['path'])
        for geometry in ('parent','learned'):
            mf=read(ROOT/'fits'/f'{ds}-262144-N2-r2_{geometry}_t0-s42/fit_receipt.json')
            centre=coordinates(mf,'dev_queries',3);tc=coordinates(mf,'train_2m',3)
            original=CachedInsertion(base,tc,grid,3);t=time.monotonic()
            for first in range(0,4096,1024):
                sl=slice(first,first+1024);value,_=original.insert(qb[sl],ids[sl],anchors[sl],0)
                np.testing.assert_array_equal(value.view(np.uint32),centre[sl].view(np.uint32))
            mean_seconds=time.monotonic()-t
            baseline=GraphInsertion(base,tc,grid,3);baseline.insert(qb[:1024],ids[:1024],anchors[:1024])
            t=time.monotonic()
            for b in range(8):
                sl=slice((b%4)*1024,(b%4+1)*1024);baseline.insert(qb[sl],ids[sl],anchors[sl])
            baseline_seconds=time.monotonic()-t
            timing.append(dict(dataset=ds,geometry=geometry,rows=8192,original256_replay_seconds=baseline_seconds,
                original256_capture_seconds=baseline.graph_preparation_seconds,
                mean_precompute_rows=4096,mean_precompute_seconds=mean_seconds))
            del baseline;torch.cuda.empty_cache()
            for rate in (.05,.005,.01,.02):
                canonical=StepSizeInsertion(base,tc,grid,3,learning_rate=rate)
                graph=StepSizeGraph(base,tc,grid,3,steps=64,learning_rate=rate)
                for rows in [np.arange(first,first+1024) for first in range(0,4096,1024)]+[np.array([4095,17,2048,0,1023])]:
                    expected,detail=canonical.insert(centre[rows],ids[rows],anchors[rows],64)
                    actual,other=graph.insert(centre[rows],ids[rows],anchors[rows],64)
                    np.testing.assert_array_equal(actual.view(np.uint32),expected.view(np.uint32));assert detail==other
                    if rate==.05:
                        frozen,prior=original.insert(centre[rows],ids[rows],anchors[rows],64)
                        np.testing.assert_array_equal(expected.view(np.uint32),frozen.view(np.uint32));assert detail==prior
                single,_=graph.insert(centre[17:18],ids[17:18],anchors[17:18],64)
                np.testing.assert_array_equal(single[0].view(np.uint32),actual[1].view(np.uint32))
                t=time.monotonic()
                for b in range(8):
                    sl=slice((b%4)*1024,(b%4+1)*1024);graph.insert(centre[sl],ids[sl],anchors[sl],64)
                elapsed=time.monotonic()-t
                results.append(dict(dataset=ds,geometry=geometry,learning_rate=rate,steps=64,
                    four_full_batches_bits_and_diagnostics_equal=True,permutation_and_single_bits_equal=True,
                    frozen_default_parity_checked=rate==.05,replay_rows=8192,replay_seconds=elapsed,
                    graph_preparation_seconds=graph.graph_preparation_seconds))
                del canonical,graph;torch.cuda.empty_cache()
        source.close()
    sources=[bind(Path(__file__).with_name(name)) for name in ('insertion.py','graph_dose.py','step_size_insertion.py','step_size_graph.py')]
    write(ROOT/'reports/anchor-step-size-qualification-v1.json',dict(status='passed',results=results,
        matched_baseline_timing=timing,sources=sources,registration=bind(ROOT/'registrations/anchor-step-size-v1.json'),
        source=bind(Path(__file__)),completed_utc=now()))
    print('Step-size variants qualified',len(results),flush=True)


if __name__=='__main__':run()
