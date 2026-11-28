"""Verify actual common initialization and retain historical-default replay."""
from .common import *
from .jobs import enqueue,spec
import numpy as np
import sys

REG=ROOT/'registrations/umap-window-factorial-v1.json'
OUT=ROOT/'reports/umap-window-fit-review-v1.json'


def register():
    reg=read(REG)
    for c in reg['conditions']:
        job=read(ROOT/'specs'/(c['id']+'.job.json'))
        argv=job['argv'].copy();assert argv[3]=='--contract';argv.insert(3,'--preflight-only')
        value=dict(job,id=c['id']+'-runtime-preflight',argv=argv,memory_gib=6,seconds=300,
            disk_gib=.01,is_fit=False,expected_outputs=[])
        enqueue(value,dependencies=[{**bind(REG),'status':'registered'}])
    enqueue(spec('umap-window-fit-review-v1',MODULE+'.umap_review',['run'],threads=1,memory=3,
        seconds=300,disk=.02,outputs=[OUT]),dependencies=[dict(path=c['output'],status='complete') for c in reg['conditions']])


def run():
    reg=read(REG);records=[];witnesses={}
    for c in reg['conditions']:
        fit=read(c['output']);assert fit['status']=='complete'
        assert fit['parameters']['negative_selection_range']==fit['controlled_negative_selection_range']==c['negative_window']
        assert fit['training_size']==c['support_rows']
        assert fit['runner_source_sha256']==reg['runner']['sha256']
        initial=fit['initialization_witnesses'];assert len(initial)==1
        b=initial[0];assert sha(b['path'])==b['sha256']
        witnesses.setdefault(c['dataset'],[]).append(dict(condition=c['id'],initial=b))
        record=dict(condition=c,fit=bind(c['output']),initialization=b)
        if c['is_default']:
            parent=read(checked(c['parent_fit']))
            old=parent['coordinates']['train'];new=fit['coordinates']['train']
            assert sha(old['path'])==old['sha256'] and sha(new['path'])==new['sha256']
            a=np.load(old['path'],mmap_mode='r');z=np.load(new['path'],mmap_mode='r')
            assert a.shape==z.shape
            record['historical_default_replay']=dict(bitwise_equal=bool(np.array_equal(a,z)),
                maximum_absolute_coordinate_difference=float(np.max(np.abs(a-z))),
                old_coordinates=old,new_coordinates=new)
        records.append(record)
    for dataset,values in witnesses.items():
        assert len(values)==2 and len({v['initial']['sha256'] for v in values})==1, (dataset,'initialization differed')
    immutable(OUT,dict(status='passed',registration=bind(REG),source=bind(__file__),records=records,
        paired_initializations_bitwise_identical=True,
        scope='Fit qualification only; independent insertion, scoring, work-dose controls and inference remain required.',completed_utc=now()))
    print('UMAP paired fits share exact optimizer initialization.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
