"""Keep fitted coordinates unchanged while matching source-anchor insertion."""
import sys
import time
import numpy as np
from .common import *
from .teacher import setup,insert
from .project import parent_path,coordinates
from .sources import Source
from .tiles import grid_from_training,audit_coordinates

def run(dataset,arm):
    setup();start=time.monotonic();rp=ROOT/'registrations/coordinate-insertion-control-v1.json';reg=read(rp)
    assert dataset in reg['datasets'] and arm in reg['arms']
    pp=parent_path(dataset,65536);parent=read(pp);source=Source(dataset)
    base=np.array(coordinates(parent,'train_2m'),copy=True);grid=grid_from_training(base)
    npth=ROOT/'teacher-neighbors'/dataset/'complete.json';neighbors=read(npth)
    key=f'{dataset}-65536-N2-insertion_{arm}-s42';out=ROOT/'fits'/key;assert not out.exists();out.mkdir()
    roles={};audits={};insertion={};witness=[]
    for role,count in [('train_2m',65536),('dev_queries',4096),('ref_heldout',65536)]:
        rb=np.array(coordinates(parent,role)[:count],copy=True);ids=source.arrays(role)[1][:count]
        levels={'0':parent['inference_roles'][role]['coordinates']};audits[role]={};insertion[role]={}
        if role!='train_2m':
            rec=neighbors['roles'][role]['neighbors'];assert bind(rec['path'])==rec;anchors=np.load(rec['path'])
        for z in (2,3):
            if role=='train_2m':
                value=base;levels[str(z)]=parent['inference_roles'][role]['coordinates']
            else:
                t=time.monotonic();value=np.empty((count,2),np.float32);details=[]
                for first in range(0,count,1024):
                    take=slice(first,min(first+1024,count))
                    value[take],detail=insert(rb[take],ids[take],anchors[take],base,base,grid,z,arm)
                    details.append(detail)
                insertion[role][str(z)]=dict(seconds=time.monotonic()-t,rows=count,
                    identity_fallback_rows=sum(v['identity_fallback_rows'] for v in details),batch_loss_diagnostics=details)
                if role=='dev_queries':
                    single,_=insert(rb[:1],ids[:1],anchors[:1],base,base,grid,z,arm)
                    np.testing.assert_array_equal(single,value[:1]);witness.append(dict(level=z,batch_vs_single_bitwise=True,record=int(ids[0])))
                p=out/f'{role}.z{z}.npy';np.save(p,value,allow_pickle=False);levels[str(z)]=bind(p)
                np.testing.assert_array_equal(np.load(p),value)
            audit=audit_coordinates(rb,value,grid,z);assert audit['ownership_violations']==0;audits[role][str(z)]=audit
        roles[role]=dict(rows=count,stable_ids_prefix_of=bind(source.arrays(role)[3]),levels=levels)
    binding=dict(dataset=dataset,train_rows=65536,dimension=2,arm='insertion_'+arm,seed=42,updates=0,
        parent=bind(pp),registration=bind(rp),neighbors=bind(npth),source_roles_opened_for_fit=[],
        insertion_reference_roles=['train_2m'],parent_frozen=True,runner_source=bind(Path(__file__)),
        numerical_batch_correction=bind(ROOT/'registrations/coordinate-teacher-fixed-batch-v2.json'))
    write(out/'fit_receipt.json',dict(status='complete',binding=binding,grid=grid,model_path=parent['model_path'],
        model_sha256=parent['model_sha256'],inference_roles=roles,containment=audits,actual_updates=0,fit_seconds=0,
        insertion=insertion,insertion_batch_independence=witness,trainable_parameters=0,teacher_only=True,
        insertion_only=True,training_coordinates_reused=True,shared_neural_forward=False,
        elapsed_seconds=time.monotonic()-start,completed_utc=now(),sealed_test_opened=False))
    source.close();print('Insertion-only control complete',key,flush=True)

if __name__=='__main__':run(*sys.argv[1:])
