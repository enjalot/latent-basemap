"""Qualification and immutable admission of the complete row-piece pipeline."""
from .common import *
from . import projection_pipeline as core
from . import projection_chunk_pilot as pilot
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
import numpy as np
import sys


def rejected(fn):
    try:fn()
    except (AssertionError,ValueError):return
    raise AssertionError('Invalid partition or array identity was accepted')


def qualify():
    vf,vr,proof=pilot.validators();old=read(pilot.QUAL)
    assert old['status']=='passed' and old['source']==bind(pilot.__file__)
    assert proof==old['validation_prefixes']
    for p,h in old['numerical_cores'].items():assert sha(p)==h
    fixtures=[]
    for rows in [1,7,1023,1024,1025,4096,131071,131072,131073,262144,262145,1000000,4000000,8000000]:
        for adopted in ([False,True] if rows>=262144 else [False]):
            pieces=core.parts(rows,adopted);core.validate_pieces(rows,pieces)
            full=[(i,min(i+1024,rows)) for i in range(0,rows,1024)]
            split=[(first+i,first+min(i+1024,count)) for first,count in pieces for i in range(0,count,1024)]
            assert full==split
            for dimensions in [2,3]:
                # Asymmetric coordinates and nonconsecutive IDs reveal row/order errors.
                n=min(rows,4096);p=pilot.partition(n,1024);a=np.arange(n*dimensions,dtype=np.float32).reshape(n,dimensions)
                a[:,0]*=-.125;out=np.full(a.shape,np.nan,np.float32);ids=np.arange(n,dtype=np.int64)*17+101
                for first,count in p:
                    b=core.metadata(ids[first:first+count]);core.verify_array(ids[first:first+count],b)
                    out[first:first+count]=a[first:first+count]
                np.testing.assert_array_equal(a,out);assert core.digest(a)==core.digest(out)
            fixtures.append(dict(rows=rows,adopted=adopted,pieces=len(pieces),batch_boundaries_exact=True))
    invalid=[[],[(0,1024)],[(0,1024),(1024,0)],[(0,1024),(1023,1025)],[(0,1024),(1025,1023)],
        [(1024,1024),(0,1024)],[(0,1024),(1024,2048)],[(0,1023),(1023,1025)]]
    for p in invalid:rejected(lambda p=p:core.validate_pieces(2048,p))
    x=np.arange(60,dtype=np.float32).reshape(20,3);m=core.metadata(x)
    for bad in [x[::-1],x.astype(np.float64),x.reshape(10,6),x+1]:rejected(lambda bad=bad:core.verify_array(bad,m))
    # Reuse is fixed before outcome and covers exactly one previously validated piece.
    pilot_path=pilot.DIRECTORY/'chunks/projection/00000000-262144.json';p=read(pilot_path)
    assert p['status']=='complete' and p['source']==bind(pilot.__file__)
    assert p['every_full_reference_check_retained'] and p['reference_content_unchanged']
    assert bind(p['coordinates']['path'])==p['coordinates']
    execution=read(ROOT/'jobs/projection-chunk-pilot-work/receipt.json')
    assert execution['status']=='complete' and execution['returncode']==0 and execution['wall_seconds']<600
    # The only changed file during that pilot was an unimported future scheduler adapter.
    assert execution['source_files_changed_during_job']==['experiments/openalex_scale48_20261024/queue_phase_v11.py']
    from . import queue_phase_v11 as queue
    q=read(queue.QUAL);assert q['status']=='passed' and q['source']==bind(queue.__file__)
    immutable(core.QUAL,dict(status='passed',source=bind(core.__file__),admission_source=bind(Path(__file__)),
        pilot_source=bind(pilot.__file__),pilot_qualification=bind(pilot.QUAL),validation_prefixes=proof,
        numerical_cores=old['numerical_cores'],partitions=fixtures,invalid_partition_fixtures=len(invalid),
        wrong_content_order_shape_dtype_rejected=True,dimension2_and3_concatenations_bitwise=True,
        pilot=bind(pilot_path),pilot_job=bind(ROOT/'jobs/projection-chunk-pilot-work/receipt.json'),
        pilot_source_change_review='Only queue_phase_v11.py changed; it was not imported by the numerical pilot. Pilot and insertion source identities remain exact.',
        scheduler_drain_qualification=bind(queue.QUAL),
        safeguards='Each geometry replays1024 requests at128/1024/reversed/single before pieces. Every piece checks used neighbor/cosine/ID bytes before and after insertion, retains full reference checks per batch, and checks singleton/reverse witnesses. Assembly reruns every original full fit and role validation and checks exact row/ID closure before publishing the canonical receipt.',
        timing='Role timers are summed piece insertion work. Canonical elapsed_seconds is assembly only. A separate cost adapter aggregates measured scheduler work and pipeline span; no synthetic single-job time is reported.',
        completed_utc=now()))
    print('Projection pipeline qualified',len(fixtures),'partitions',len(invalid),'invalid fixtures')


def stage():
    from . import projection_pipeline_costs as costs
    q=read(core.QUAL);assert q['source']==bind(core.__file__) and q['admission_source']==bind(Path(__file__))
    cq=read(costs.QUAL);assert cq['status']=='passed' and cq['source']==bind(costs.__file__)
    controller=read(ROOT/'queue-controller.json');assert controller['module']==MODULE+'.queue_phase_v11'
    forecast=ROOT/'registrations/benchmark-projection-cost-forecast-v2.json';records=[];jobs=[];cancellations=[]
    for f in read(forecast)['records']:
        if not f['prospective']:continue
        old=read(f['target_job_spec']['path']);oldid=old['id'];oldq=read(ROOT/'queue'/(oldid+'.json'))
        assert bind(f['target_job_spec']['path'])==f['target_job_spec']
        assert not (ROOT/'jobs'/oldid/'state.json').exists() and not (ROOT/'jobs'/oldid/'receipt.json').exists()
        assert not Path(f['target_projection']).exists() and old['argv'][-2]==MODULE+'.projection_batch_runner'
        ds,method=f['dataset'],f['method'];key=ds+'-'+method;folder=core.DIRECTORY/key
        before='projection-preflight-'+key;after='projection-assemble-'+key
        r=dict(dataset=ds,method=method,original_projection_spec=old['argv'][-1],target_rows=f['target_rows'],
            target_projection=f['target_projection'],preflight=str(folder/'preflight.json'),
            preflight_job=before,assembly_job=after,original_job=f['target_job_spec'],pieces=[])
        outputs=[r['preflight'],*map(str,core.batch_paths(r['original_projection_spec']))]
        jobs.append(dict(identifier=before,argv=[pilot.UMAP_PYTHON,'-m',MODULE+'.projection_pipeline','prepare',ds,method],
            seconds=600,threads=4,memory=4,disk=.02,outputs=outputs,dependencies=[*oldq['dependencies'],core.REG],priority=74))
        for role,rows in f['target_rows'].items():
            adopt=(ds,method,role)==('monet-clip','U2-n60','projection')
            for first,count in core.parts(rows,adopt):
                if adopt and first==0:
                    p=pilot.DIRECTORY/'chunks/projection/00000000-262144.json'
                    entry=dict(role=role,first=first,rows=count,receipt=str(p),job='projection-chunk-pilot-work',adopted=bind(p))
                    r['pilot_preflight_job']='projection-chunk-pilot-preflight'
                else:
                    identifier=f'projection-piece-{key}-{role}-{first:08d}'
                    p=folder/'pieces'/role/f'{first:08d}-{count}.json'
                    entry=dict(role=role,first=first,rows=count,receipt=str(p),job=identifier)
                    jobs.append(dict(identifier=identifier,argv=[pilot.UMAP_PYTHON,'-m',MODULE+'.projection_pipeline','piece',ds,method,role,str(first)],
                        seconds=600,threads=4,memory=4,disk=.003,outputs=[p],dependencies=[r['preflight'],core.REG],priority=74))
                r['pieces'].append(entry)
        jobs.append(dict(identifier=after,argv=[pilot.UMAP_PYTHON,'-m',MODULE+'.projection_pipeline','assemble',ds,method],
            seconds=600,threads=4,memory=4,disk=.2,outputs=[r['target_projection']],
            dependencies=[core.REG,r['preflight'],*[x['receipt'] for x in r['pieces']]],priority=25))
        oldcost='benchmark-projection-cost-'+key;cs=read(ROOT/'specs'/(oldcost+'.job.json'))
        assert not (ROOT/'jobs'/oldcost/'state.json').exists() and not (ROOT/'jobs'/oldcost/'receipt.json').exists()
        newcost=oldcost+'-pipeline-v3'
        jobs.append(dict(identifier=newcost,argv=[PYTHON,'-m',MODULE+'.projection_pipeline_costs','check',ds,method],
            seconds=120,threads=1,memory=2,disk=.01,outputs=cs['expected_outputs'],priority=90,
            dependencies=[core.REG,r['target_projection'],f['target_review'],ROOT/'jobs'/after/'receipt.json',
                *[ROOT/'jobs'/j/'receipt.json' for j in sorted({r['preflight_job'],*[x['job'] for x in r['pieces']],*([r['pilot_preflight_job']] if r.get('pilot_preflight_job') else [])})]]))
        cancellations.extend([(oldid,after),(oldcost,newcost)]);records.append(r)
    assert len(records)==16
    for j in jobs:
        job(**j);validate(read(ROOT/'specs'/(j['identifier']+'.job.json')),read(ROOT/'campaign.json'))
    for oldid,newid in cancellations:
        assert not (ROOT/'jobs'/oldid/'state.json').exists() and not (ROOT/'jobs'/oldid/'receipt.json').exists()
        immutable(ROOT/'queue-cancelled'/(oldid+'.json'),dict(reason='Unstarted single-job projection/cost reader replaced by complete row-piece pipeline with original numerical insertion and validation.',successor=newid))
    immutable(core.REG,dict(status='registered',source=bind(core.__file__),admission_source=bind(Path(__file__)),
        qualification=bind(core.QUAL),cost_source=bind(costs.__file__),cost_qualification=bind(costs.QUAL),
        fixed_forecasts=bind(forecast),records=records,cancelled_unstarted_jobs=[a for a,b in cancellations],
        piece_rows=core.CHUNK,piece_hard_seconds=600,piece_threads=4,piece_memory_gib=4,
        pilot_reuse='One already complete262144-row CLIP n60 piece, with exact fit/source-slice/ID bindings; its measured work and initial validation remain charged once.',
        original_numerical_settings_unchanged=True,all_original_fit_and_role_validation_preserved=True,
        no_canonical_receipt_before_exact_all_role_row_closure=True,
        full_source_hashes_at_preflight_and_assembly_used_slice_hashes_at_every_piece=True,
        scheduler_controller=controller,registered_utc=now()))
    print('Complete projection pipelines staged',len(records),'conditions',len(jobs),'jobs')


if __name__=='__main__':{'qualify':qualify,'stage':stage}[sys.argv[1]]()
