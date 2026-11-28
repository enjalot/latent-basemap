"""Shared-stream identity, direct stencil parity and strict independent requests."""
from .common import *
from .prepare import setup
from .query_crn_core import coupled_stencil
from .query_fermi_core_v2 import stencil
from .query_fermi_nd_v3 import optimize
import numpy as np


def run():
    torch=setup();rng=np.random.default_rng(52);n=2048
    teacher=rng.uniform(-.7,.7,(n,3));owner=np.repeat([0,1],1024)
    from scipy.spatial import cKDTree
    nearest=np.empty((n,128),np.int32)
    for cell in range(2):
        rows=np.flatnonzero(owner==cell);nearest[rows]=rows[cKDTree(teacher[rows]).query(teacher[rows],k=128)[1]]
    ids=np.arange(10,dtype=np.int64)+100000;train_ids=np.arange(n,dtype=np.int64)*3+7
    qo=np.repeat([0,1],5);anchors=np.stack([rng.choice(np.arange(cell*1024,(cell+1)*1024),15,replace=False) for cell in qo])
    anchors[1]=anchors[0];order=np.arange(n);begin=np.array([0,1024]);count=np.full(2,1024)
    args=[ids,anchors,qo,owner,nearest,order,begin,count,train_ids]
    result=coupled_stencil(*args);chosen,candidate,weights,labels,active=result
    assert active.all()
    direct=stencil(train_ids[chosen],anchors,qo,owner,nearest,order,begin,count)
    for a,b in zip(result,direct):np.testing.assert_array_equal(a,b)
    for a in result:np.testing.assert_array_equal(a[0],a[1])
    reversed_result=coupled_stencil(ids[::-1],anchors[::-1],qo[::-1],owner,nearest,order,begin,count,train_ids)
    for a,b in zip(reversed_result,result):np.testing.assert_array_equal(a,b[::-1])
    base=teacher[chosen];inputs=[base,-np.ones_like(base),np.ones_like(base),np.full(10,.08),teacher[candidate],weights,labels]
    coordinates=optimize(torch,*inputs,1.,steps=64)
    np.testing.assert_array_equal(coordinates[0],coordinates[1])
    np.testing.assert_array_equal(optimize(torch,*[a[::-1] for a in inputs],1.,steps=64),coordinates[::-1])
    for row in [0,5,9]:np.testing.assert_array_equal(optimize(torch,*[a[row:row+1] for a in inputs],1.,steps=64)[0],coordinates[row])
    write(ROOT/'reports/round52-crn-qualification-v1.json',dict(status='passed',same_anchor_same_stencil=True,
        direct_seeded_stencil_bitwise=True,permuted_stencil_bitwise=True,full64step_individual_permuted_bitwise=True,
        core=bind(Path(__file__).with_name('query_crn_core.py')),optimizer_core=bind(Path(__file__).with_name('query_fermi_nd_v3.py')),
        inherited_qualification=bind(ROOT/'reports/round39-query-nd-qualification-v3.json'),source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':run()
