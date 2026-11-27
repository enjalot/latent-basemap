"""Validate rich coordinate metadata at the new refinement input boundary."""
from .common import *
from . import negative_window_refinement as original
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
import numpy as np
import types
import sys


QUAL=ROOT/'reports/negative-window-artifact-adapter-qualification-v1.json'
REG=ROOT/'registrations/round16-negative-window-artifact-adapter-v2.json'


def load(binding):
    assert sha(binding['path'])==binding['sha256']
    a=np.load(binding['path'],mmap_mode='r',allow_pickle=False)
    assert a.dtype==np.float32 and a.ndim==2 and a.shape[1]==2 and np.isfinite(a).all()
    if 'shape' in binding:assert list(a.shape)==binding['shape']
    if 'dtype' in binding:assert str(a.dtype)==binding['dtype']
    if 'bytes' in binding:assert Path(binding['path']).stat().st_size==binding['bytes']
    return a


def qualify():
    r=read(original.REG);cases=[]
    for s in r['scales']:
        b=s['starting_coordinates'];a=load(b);assert len(a)==s['rows']
        assert bind(b['path'])!={**b},'Expected rich artifact metadata,not only a path/hashpair'
        for key,value in [('shape',[len(a)+1,2]),('dtype','float64')]:
            try:load(dict(b,**{key:value}))
            except AssertionError:pass
            else:raise AssertionError('Changed coordinate metadata accepted')
        cases.append(dict(rows=len(a),artifact=b,extra_metadata_keys=sorted(set(b)-{'path','sha256'})))
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),original=bind(original.__file__),
        original_registration=bind(original.REG),actual_coordinate_metadata=cases,wrong_shape_and_dtype_rejected=True,
        artifact_issue='The originalhelper compared a two-field path/hashbinding to rich coordinate metadata, causing an assertion before numerical work. Thisadapter validates the supplied hash,shape,dtype andbytes while retaining original metadata.',
        numerical_fit_function_code_object_unchanged=True,completed_utc=now()))
    print('Rich coordinate artifact adapter qualified at all three scales')


def run(rows,arm):
    q=read(QUAL);assert q['source']==bind(Path(__file__)) and q['original']==bind(original.__file__)
    r=read(REG);assert r['qualification']==bind(QUAL)
    emit=original.immutable
    def save(path,value):
        emit(path,dict(value,artifact_adapter=dict(registration=bind(REG),qualification=bind(QUAL),source=bind(Path(__file__)))))
    function=types.FunctionType(original.fit.__code__,dict(original.fit.__globals__,load=load,immutable=save),
        original.fit.__name__,original.fit.__defaults__,original.fit.__closure__)
    function(rows,arm)


def stage():
    q=read(QUAL);assert q['source']==bind(Path(__file__));revisions=[]
    for c in read(original.REG)['conditions']:
        oldid=f"r16-negative-window-{c['rows']}-{c['arm']}-fit";oldq=read(ROOT/'queue'/(oldid+'.json'));s=read(oldq['job']['path'])
        assert not (ROOT/'jobs'/oldid/'state.json').exists() and not (ROOT/'jobs'/oldid/'receipt.json').exists()
        assert not any(Path(p).exists() for p in s['expected_outputs']);newid=oldid+'-artifact-v2'
        job(newid,[s['argv'][0],'-m',MODULE+'.negative_window_artifact_adapter','run',c['rows'],c['arm']],
            fit=True,seconds=s['seconds'],threads=s['threads'],memory=s['memory_gib'],disk=s['disk_gib'],outputs=s['expected_outputs'],
            dependencies=[*oldq['dependencies'],REG],priority=oldq['priority'],env=s['env'])
        validate(read(ROOT/'specs'/(newid+'.job.json')),read(ROOT/'campaign.json'))
        immutable(ROOT/'queue-cancelled'/(oldid+'.json'),dict(reason='Validate rich coordinate metadata at the refinement input boundary; numerical fit code unchanged.',successor=newid))
        revisions.append(dict(original=oldq['job'],successor=bind(ROOT/'specs'/(newid+'.job.json'))))
    immutable(REG,dict(status='registered',source=bind(Path(__file__)),qualification=bind(QUAL),revisions=revisions,
        original_registration=bind(original.REG),no_numerical_or_resource_change=True,registered_utc=now()))
    print('Twelve unstarted refinement input adapters registered')


if __name__=='__main__':{'qualify':qualify,'stage':stage,'run':run}[sys.argv[1]](*sys.argv[2:])
