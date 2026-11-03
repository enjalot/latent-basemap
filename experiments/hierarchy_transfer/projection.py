"""Reuse the previously qualified frozen-reference placement implementation."""
import sys
import numpy as np
from common import PRIOR,guard

LEGACY=PRIOR/'code-v120'
sys.path.append(str(LEGACY))
from umap_frozen_transform import insert,wrapper_single


def project(reference,nearest,cosine,batch=256,parallel=True,progress=None):
    reference=np.ascontiguousarray(reference,np.float32);result=np.empty((len(nearest),reference.shape[1]),np.float32)
    for begin in range(0,len(nearest),batch):
        guard();end=min(begin+batch,len(nearest))
        result[begin:end],meta=insert(reference,nearest[begin:end],cosine[begin:end],epochs=100,
            negative_sample_rate=60,seed=42,check=guard,query_parallel=parallel)
        assert meta['fixed_reference_unchanged']
        if progress and (begin%(batch*64)==0 or end==len(nearest)):progress(end,len(nearest))
    return result
