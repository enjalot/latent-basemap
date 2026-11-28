"""CPU execution adapter for the unchanged FP64 source-region metric."""
from .common import *
from . import region_purity_source as original
from .queue_phase_v11 import injected
import numpy as np
import sys

QUAL=ROOT/'reports/region-purity-cpu-qualification-v1.json'
REG=ROOT/'registrations/region-purity-cpu-execution-v1.json'


class CPUTorch:
    def __init__(self,module):self.module=module
    def __getattr__(self,name):
        assert name!='cuda','CPU adapter must not access CUDA'
        return getattr(self.module,name)
    def as_tensor(self,*args,**kwargs):
        if 'device' in kwargs:kwargs['device']='cpu'
        return self.module.as_tensor(*args,**kwargs)
    def full(self,*args,**kwargs):
        if 'device' in kwargs:kwargs['device']='cpu'
        return self.module.full(*args,**kwargs)


def setup():
    import torch
    torch.set_num_threads(4)
    return CPUTorch(torch)


def validate():
    original.check();q=read(QUAL)
    assert q['status']=='passed' and q['source']==bind(q['source']['path']) and q['adapter']==bind(__file__)
    for b in q['bound_sources']:assert bind(b['path'])==b
    for b in q['codebooks']:assert bind(b['path'])==b
    return q


def run(dataset,role):
    validate();r=read(REG)
    assert r['adapter']==bind(__file__) and r['qualification']==bind(QUAL)
    row=next(v for v in r['jobs'] if v['dataset']==dataset and v['role']==role)
    assert bind(row['job']['path'])==row['job']
    def publication(path,value):
        if Path(path).name=='complete.json':
            value=dict(value,execution_adapter=bind(__file__),execution_qualification=bind(QUAL),execution_registration=bind(REG),
                execution_backend='PyTorch CPU FP64; unchanged source metric, component boundary refinement and full-reference witnesses',
                original_numerical_producer=bind(original.__file__),gpu_used=False)
        write(path,value)
    routine=injected(original.universe,setup=setup,write=publication)
    assert routine.__code__ is original.universe.__code__
    routine(dataset,role)


if __name__=='__main__':run(*sys.argv[1:])
