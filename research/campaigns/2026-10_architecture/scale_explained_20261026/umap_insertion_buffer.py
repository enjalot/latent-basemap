"""Supply mutable private coordinate buffers to the pinned Numba insertion ABI."""
from .common import *
from .jobs import enqueue,spec
from . import umap_evaluation as parent,umap_placement_schema as schema
import sys
import types
import numpy as np

REG=ROOT/'registrations/umap-insertion-buffer-v1.json'


def load(binding):
    value=parent.load(binding)
    if value.ndim==2 and value.shape[1]==2 and value.dtype==np.float32:
        result=np.array(value,dtype=np.float32,order='C',copy=True)
        np.testing.assert_array_equal(result,value)
        assert result.flags.writeable and not np.shares_memory(result,value)
        return result
    return value


def register():
    failed=ROOT/'jobs/umap-window-insertion-qualification-v1/receipt.json'
    assert read(failed)['status']=='failed'
    r=read(parent.REG)
    immutable(REG,dict(status='registered',source=bind(__file__),evaluation=bind(parent.REG),
        placement_schema=bind(schema.REG),failed_qualification=bind(failed),
        change='Rebind only the coordinate-array loader to return a private C-contiguous writable FP32 copy. Exact array equality is checked; neighbor arrays, insertion function, seeds, batches, reference hashes and all numerical checks are unchanged.',
        reason='The pinned Numba rdist signature accepts mutable FP32 arrays. np.asarray of a read-only mmap retained its read-only flag and failed compilation before any placement. Private copies satisfy that ABI without mutating retained coordinates.',registered_utc=now()))
    path=ROOT/'queue/umap-window-insertion-qualification-v1.json'
    if path.exists():path.rename(ROOT/'queue-cancelled'/path.name)
    enqueue(spec('umap-window-insertion-buffer-qualification-v1',MODULE+'.umap_insertion_buffer',['qualify'],
        threads=4,memory=4,seconds=600,disk=.01,python=parent.UMAP_PYTHON,outputs=[parent.QUAL]),
        dependencies=[{**bind(REG),'status':'registered'}])
    for c in r['conditions']:
        if c['kind']!='new4m':continue
        name='umap-window-place-schema-'+c['id'];path=ROOT/'queue'/(name+'.json')
        assert not (ROOT/'jobs'/name/'receipt.json').exists()
        if path.exists():path.rename(ROOT/'queue-cancelled'/path.name)
        enqueue(spec('umap-window-place-buffer-'+c['id'],MODULE+'.umap_insertion_buffer',['place',c['id']],
            threads=4,memory=6,seconds=1800,disk=.03,python=parent.UMAP_PYTHON,outputs=[c['projection']]),
            dependencies=[{**bind(REG),'status':'registered'},dict(path=str(parent.QUAL),status='passed'),dict(path=c['fit'],status='complete')])


def validate():
    r=read(REG);assert r['source']==bind(__file__);checked(r['evaluation']);checked(r['placement_schema'])


def qualify():
    validate()
    def publish(path,value):immutable(path,dict(value,insertion_buffer_adapter=bind(REG)))
    f=types.FunctionType(parent.qualify.__code__,dict(parent.__dict__,load=load,immutable=publish))
    f()


def place(key):
    validate();s=read(schema.REG);assert s['source']==bind(schema.__file__) and s['adaptation']==schema.build()[1]
    def publish(path,value):schema.publish(path,dict(value,insertion_buffer_adapter=bind(REG)))
    f=schema.build()[0]
    types.FunctionType(f.__code__,dict(f.__globals__,load=load,immutable=publish))(key)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
