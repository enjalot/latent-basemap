"""Place new points by shrinking a qualified independent local correction."""
from .common import *
from .scale_place_v2 import context
from .query_shrink_core import shrink, project_ball
import numpy as np
import sys
import time


def run(method,role,first='0',count='4096'):
    start=time.monotonic();first,count=int(first),int(count)
    rp=ROOT/'registrations/round57-v1.json';reg=read(rp);name=reg['teacher']
    assert method in reg['methods'] and role in ('dev_queries','ref_heldout','proj_8m')
    qualification_path=ROOT/'reports/round57-shrink-qualification-v1.json'
    qualification=read(qualification_path)
    assert qualification['status']=='passed' and qualification['core']==bind(Path(__file__).with_name('query_shrink_core.py'))
    manifest,fp,fit,p,geo,parent,base,tc,train_routing=context(name)
    receipts=[];arrays=[]
    for source in (reg['initial_method'],reg['optimized_method']):
        path=ROOT/'placements'/name/source/f'{role}.{first:08d}-{count}.json'
        receipt=read(path)
        assert receipt['status']=='complete' and receipt['bitwise_independent_requests']
        assert receipt['fit']==bind(fp) and bind(receipt['coordinates']['path'])==receipt['coordinates']
        receipts.append(bind(path));arrays.append(np.load(receipt['coordinates']['path'],mmap_mode='r'))
    initial,optimized=arrays
    rb=np.load(parent['roles'][role]['path'],mmap_mode='r')
    ab=manifest['anchors'][role]['neighbors'];assert bind(ab['path'])==ab
    anchors=np.load(ab['path'],mmap_mode='r')
    prep_path=ROOT/'data/microcharts'/name/'complete.json';prep=read(prep_path)
    assert prep['fit']==bind(fp) and bind(prep['radii']['path'])==prep['radii']
    radii=np.load(prep['radii']['path'],mmap_mode='r')
    parameter=reg['methods'][method]
    out=ROOT/'placements'/name/method/f'{role}.{first:08d}-{count}.npy'
    out.parent.mkdir(parents=True,exist_ok=True);assert not out.exists()
    result=np.lib.format.open_memmap(out,mode='w+',dtype='<f8',shape=(count,3))
    def insert(relative):
        rows=first+relative;routing,lower,upper=geo.route(rb[rows])
        if parameter['kind']=='shrink':
            value=shrink(np.asarray(initial[relative]),np.asarray(optimized[relative]),parameter['alpha'])
        else:
            assert parameter['kind']=='anchor_ball'
            aa=np.asarray(anchors[rows]);mask=np.all(train_routing[aa]==routing[:,None,:],axis=2)
            active=mask.any(axis=1);chosen=aa[np.arange(len(rows)),np.argmax(mask,axis=1)]
            center=np.asarray(tc[chosen],np.float64);radius=radii[chosen]
            value=project_ball(np.asarray(optimized[relative]),center,radius)
            value=np.where(active[:,None],value,rb[rows])
            assert (np.linalg.norm(value[active]-center[active],axis=1)<=radius[active]+1e-11).all()
        return np.clip(value,lower,upper)
    for offset in range(0,count,65536):
        selected=np.arange(offset,min(offset+65536,count));result[selected]=insert(selected)
    result.flush();witness=np.unique([0,count//2,count-1])
    np.testing.assert_array_equal(insert(witness),result[witness])
    np.testing.assert_array_equal(insert(witness[::-1]),result[witness[::-1]])
    for row in witness: np.testing.assert_array_equal(insert(np.array([row]))[0],result[row])
    audit=geo.audit(rb[first:first+count],result)
    assert audit['finite'] and audit['ownership_violations']==audit['outside_original_bounds']==0
    write(out.with_suffix('.json'),dict(status='complete',fit=bind(fp),partition=fit['partition'],
        role=role,first=first,rows=count,method=method,coordinates=bind(out),parent_coordinates=parent['roles'][role],
        anchors=ab,source_placements=receipts,microchart_preparation=bind(prep_path),parameters=parameter,
        containment=audit,bitwise_independent_requests=True,independent_request_witnesses=witness.tolist(),
        training_only_support=True,query_interactions=False,optimization_steps=0,
        registration=bind(rp),qualification=bind(qualification_path),source=bind(Path(__file__)),
        core=bind(Path(__file__).with_name('query_shrink_core.py')),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('QUERY SHRINK PLACEMENT COMPLETE',method,role,first,count,time.monotonic()-start,flush=True)


if __name__ == '__main__':
    run(*sys.argv[1:])
