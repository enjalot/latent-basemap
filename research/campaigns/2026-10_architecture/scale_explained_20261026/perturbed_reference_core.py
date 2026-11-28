"""Frozen local optimizer; explicitly perturb its reference-only initialization."""
import numpy as np
import time
from experiments.openalex_scale48_20261024.reference_core import filter_references, query_anchors, cold_layout

NOISE_FRACTION = .01


def perturb(world,seed,fraction=NOISE_FRACTION):
    world=np.asarray(world,np.float64)
    assert world.ndim==2 and world.shape[1]==2 and np.isfinite(world).all()
    assert 0<=fraction<=.1
    if fraction==0:
        return world.copy()
    scale=np.maximum(world.std(axis=0),1e-8)
    return world + np.random.default_rng(seed).normal(size=world.shape)*scale*fraction


def task(args):
    graph_path,initial_path,transform,population,n,seed,arm=args
    assert arm=='cold1000'
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        start=time.monotonic()
        with np.load(graph_path) as graph:
            rows,indices=graph['rows'],graph['indices']
        kept,filtered=filter_references(rows,indices,n)
        world=np.asarray(np.load(initial_path,mmap_mode='r')[kept],np.float64)
        value=cold_layout(perturb(world,seed),filtered,seed)
        queries,source=query_anchors(rows,indices,n)
        return kept,value,queries,source,time.monotonic()-start,dict(initial_noise_fraction=NOISE_FRACTION)
