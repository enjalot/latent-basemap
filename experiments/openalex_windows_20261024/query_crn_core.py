"""Couple negative-sampling streams for points sharing a training anchor."""
import numpy as np
from .query_fermi_core_v2 import stencil


def coupled_stencil(ids,anchors,query_owner,train_owner,nearest,order,begin,count,train_ids):
    assert len(ids)==len(anchors) and len(train_ids)==len(train_owner)
    mask=train_owner[anchors]==query_owner[:,None]
    chosen=anchors[np.arange(len(anchors)),np.argmax(mask,axis=1)]
    keys=np.asarray(train_ids[chosen],np.uint64)
    result=stencil(keys,anchors,query_owner,train_owner,nearest,order,begin,count)
    np.testing.assert_array_equal(result[0],chosen)
    return result
