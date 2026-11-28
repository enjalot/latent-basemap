"""Read-only validation and bounded chunks of the unchanged public insertion.

This pilot does not replace any canonical projection producer. It first tests
one completed geometry, with receipts that can later participate in a complete
partition of a public role. Original validation statements are extracted
verbatim from the bound runners; only output-directory side effects are absent.
"""
from .common import *
import ast
import copy
import inspect
import importlib.util
import numpy as np
import sys
import time


BASE=REPO/'experiments/benchmark_20261019'
QUAL=ROOT/'reports/projection-chunk-qualification-v1.json'
REG=ROOT/'registrations/projection-chunk-pilot-v1.json'
DIRECTORY=ROOT/'data/projection-chunk-pilot/monet-clip-U2-n60'
CHUNK=262144
UMAP_PYTHON='/data/latent-basemap/umap06dev-env/bin/python'


def modules():
    sys.path.insert(0,str(BASE))
    import run as runner
    path=BASE/'projection_only.py'
    spec=importlib.util.spec_from_file_location('projection_chunk_original',path)
    original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    assert Path(runner.__file__).resolve()==BASE/'run.py'
    return runner,original


def assigned(node,name):
    return isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets)


def extracted(function,name,parameters,body):
    returned=ast.parse('return locals()').body[0]
    definition=ast.parse('def '+name+'('+','.join(parameters)+'):\n    pass').body[0]
    definition.body=copy.deepcopy(body)+[returned]
    module=ast.fix_missing_locations(ast.Module(body=[definition],type_ignores=[]))
    namespace=dict(function.__globals__);exec(compile(module,'<'+name+'>','exec'),namespace)
    return namespace[name],hashlib.sha256(ast.dump(ast.Module(body=body,type_ignores=[]),include_attributes=False).encode()).hexdigest()


def validators():
    runner,original=modules()
    tree=ast.parse(inspect.getsource(original.run)).body[0]
    # Retain exact spec/path setup and every original statement before the
    # insertion call. The original output-directory creation is not validation
    # of numerical inputs and must not create a premature canonical receipt.
    setup=[n for n in tree.body if any(assigned(n,key) for key in ['spec_file','spec','output','started'])]
    assert len(setup)==4
    body=next(n.body for n in tree.body if isinstance(n,ast.Try))
    index=next(i for i,n in enumerate(body) if assigned(n,'projection_results'))
    prefix=body[:index]
    assert assigned(prefix[-1],'projections')
    fit,fit_hash=extracted(original.run,'validate_fit',['spec_path'],setup+prefix)
    source=ast.parse(inspect.getsource(runner._project_roles)).body[0]
    loops=[n for n in ast.walk(source) if isinstance(n,ast.For) and isinstance(n.target,ast.Tuple)
           and [x.id for x in n.target.elts if isinstance(x,ast.Name)]==['role','spec_any']]
    assert len(loops)==1
    body=loops[0].body;end=next(i for i,n in enumerate(body) if assigned(n,'seed'))+1
    assert [body[i].targets[0].id for i in range(end-3,end)]==['epochs','negative_sample_rate','seed']
    role,role_hash=extracted(runner._project_roles,'validate_role',
        ['role','spec_any','roles','role_manifest_id','train_identity','fit_negative_sample_rate','default_seed'],body[:end])
    return fit,role,dict(fit_validation_ast_sha256=fit_hash,role_validation_ast_sha256=role_hash,
                         fit_statements=len(setup+prefix),role_statements=end)


def partition(rows,chunk=CHUNK):
    assert isinstance(rows,int) and rows>0 and chunk>0 and chunk%1024==0
    return [(first,min(chunk,rows-first)) for first in range(0,rows,chunk)]


def qualify():
    _,_,proof=validators()
    cases=[]
    for rows in [1,1023,1024,1025,4096,262143,262144,262145,1000000,4000000,8000000]:
        pieces=partition(rows);next_row=0
        for first,count in pieces:
            assert first==next_row and first%1024==0 and 0<count<=CHUNK
            next_row=first+count
            if next_row<rows:assert count%1024==0
        assert next_row==rows
        # Original full-role and chunked batch ranges are exactly identical,
        # including the final nonmultiple tail and very short roles.
        full=[(i,min(i+1024,rows)) for i in range(0,rows,1024)]
        split=[(first+i,first+min(i+1024,count)) for first,count in pieces for i in range(0,count,1024)]
        assert full==split
        cases.append(dict(rows=rows,chunks=len(pieces),full_and_partitioned_batch_ranges_identical=True))
    prior=ROOT/'reports/public-projection-batch1024-qualification-v1.json';q=read(prior)
    assert q['status']=='passed'
    for path,digest in q['numerical_cores'].items():assert sha(path)==digest
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),validation_prefixes=proof,
        original_projection_runner=bind(BASE/'projection_only.py'),original_role_runner=bind(BASE/'run.py'),
        original_batch_qualification=bind(prior),numerical_cores=q['numerical_cores'],
        partitions=cases,original_validation_statements_unchanged=True,
        only_omitted_original_prelude='Canonical output-directory existence check andcreation,receipt path; this pilot writes separate receipts.',
        numerical_insertion_core_unchanged=True,actual_geometry_replay_required=True,completed_utc=now()))
    print('Projection chunk structure qualified',len(cases),proof)


def check_qualification():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    assert q['original_projection_runner']==bind(BASE/'projection_only.py')
    assert q['original_role_runner']==bind(BASE/'run.py')
    for path,digest in q['numerical_cores'].items():assert sha(path)==digest
    fit,role,proof=validators();assert proof==q['validation_prefixes']
    return fit,role


def insert_function():
    sys.path.insert(0,str(REPO/'experiments/hierarchy'))
    from umap_frozen_transform import insert
    import numba
    numba.set_num_threads(4)
    return insert


def prepare():
    started=time.monotonic();reg=read(REG);validate_fit,validate_role=check_qualification()
    sp=Path(reg['original_projection_spec']['path']);assert bind(sp)==reg['original_projection_spec']
    context=validate_fit(str(sp));spec=context['spec'];fit=context['fit_receipt'];fit_spec=context['fit_spec']
    assert fit['training_size']==4000000 and fit['parameters']['dimension']==2
    assert spec['projection_batch_size']==128 and spec['projection_threads']==4
    assert set(spec['projections'])=={'dev_queries','projection','ref_heldout'}
    roles={};runtime={}
    identity=dict(ids_path=str(Path(fit_spec['roles']['train']['ids']).resolve()),ids_sha256=sha(fit_spec['roles']['train']['ids']))
    for role,rs in spec['projections'].items():
        c=validate_role(role,rs,fit_spec['roles'],fit_spec['role_manifest_id'],identity,
            int(fit['parameters']['negative_sample_rate']),int(fit['parameters']['transform_seed']))
        assert c['epochs']==100 and c['negative_sample_rate']==60 and c['seed']==42
        roles[role]=dict(rows=len(c['nearest']),shape=list(c['nearest'].shape),
            nearest=bind(rs['nearest_indices']),cosine=bind(rs['cosine_similarities']),
            query_ids=bind(fit_spec['roles'][role]['ids']),search_receipt=bind(rs['search_receipt_path']),
            epochs=c['epochs'],negative_sample_rate=c['negative_sample_rate'],seed=c['seed'])
        runtime[role]=c
    reference=context['train_coords'];c=runtime['dev_queries'];nn=c['nearest'];cs=c['cosine'];insert=insert_function()
    def place(rows):
        value,receipt=insert(reference,np.ascontiguousarray(nn[rows]),np.ascontiguousarray(cs[rows]),
            epochs=100,negative_sample_rate=60,seed=42,check=lambda:None,query_parallel=True)
        assert receipt['fixed_reference_unchanged'];return value
    old=np.concatenate([place(np.arange(i,i+128)) for i in range(0,1024,128)])
    new=place(np.arange(1024));np.testing.assert_array_equal(new,old)
    np.testing.assert_array_equal(place(np.arange(1023,-1,-1))[::-1],old)
    for row in [0,511,1023]:np.testing.assert_array_equal(place(np.array([row]))[0],old[row])
    assert hashlib.sha256(reference.tobytes()).hexdigest()==context['saved_digest']
    immutable(DIRECTORY/'preflight.json',dict(status='passed',registration=bind(REG),qualification=bind(QUAL),
        original_projection_spec=bind(sp),fit=bind(context['fit_receipt_path']),fit_spec=bind(context['fit_spec_path']),
        original_fit_input_contract_validated=True,all_three_original_source_role_validations_passed=True,
        reference=fit['coordinates']['train'],reference_content_sha256=context['saved_digest'],roles=roles,
        original_fit_and_role_identity_contract=context['role_contract'],
        first1024_old128_new1024_reversed_and_singles_bitwise=True,
        witness_content_sha256=hashlib.sha256(new.tobytes()).hexdigest(),
        source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-started,completed_utc=now()))
    print('Projection chunk actual geometry preflight passed',time.monotonic()-started,flush=True)


def chunk(role,first,count):
    started=time.monotonic();first=int(first);count=int(count);check_qualification()
    pp=DIRECTORY/'preflight.json';preflight=read(pp);assert preflight['status']=='passed'
    assert preflight['registration']==bind(REG) and preflight['qualification']==bind(QUAL)
    reg=read(REG);assert role==reg['pilot_role'] and first==reg['pilot_first'] and count==reg['pilot_rows']
    c=preflight['roles'][role];assert (first,count) in partition(c['rows'])
    for key in ['fit','fit_spec','original_projection_spec']:
        b=preflight[key];assert bind(b['path'])==b
    for key in ['nearest','cosine','query_ids','search_receipt']:
        b=c[key];assert bind(b['path'])==b
    b=preflight['reference'];assert sha(b['path'])==b['sha256']
    reference=np.array(np.load(b['path'],mmap_mode='r'),dtype=np.float32,order='C')
    assert list(reference.shape)==b['shape'] and hashlib.sha256(reference.tobytes()).hexdigest()==preflight['reference_content_sha256']
    nn=np.load(c['nearest']['path'],mmap_mode='r');cs=np.load(c['cosine']['path'],mmap_mode='r')
    assert list(nn.shape)==list(cs.shape)==c['shape']
    insert=insert_function();coords=np.full((count,reference.shape[1]),np.nan,np.float32);insert_start=time.monotonic()
    def place(rows):
        value,receipt=insert(reference,np.ascontiguousarray(nn[rows]),np.ascontiguousarray(cs[rows]),
            epochs=c['epochs'],negative_sample_rate=c['negative_sample_rate'],seed=c['seed'],
            check=lambda:None,query_parallel=True)
        assert receipt['fixed_reference_unchanged'];return value
    for begin in range(0,count,1024):
        end=min(begin+1024,count);coords[begin:end]=place(slice(first+begin,first+end))
    insertion_seconds=time.monotonic()-insert_start;assert np.isfinite(coords).all()
    witnesses=np.unique([0,count//2,count-1])
    for row in witnesses:np.testing.assert_array_equal(place(np.array([first+row]))[0],coords[row])
    reversed_rows=np.r_[np.arange(8),np.arange(count-8,count)][::-1]
    np.testing.assert_array_equal(place(first+reversed_rows),coords[reversed_rows])
    assert hashlib.sha256(reference.tobytes()).hexdigest()==preflight['reference_content_sha256']
    out=DIRECTORY/'chunks'/role;out.mkdir(parents=True,exist_ok=True)
    path=out/f'{first:08d}-{count}.npy';assert not path.exists();np.save(path,coords)
    immutable(path.with_suffix('.json'),dict(status='complete',registration=bind(REG),preflight=bind(pp),role=role,
        first=first,rows=count,role_total=c['rows'],coordinates=bind(path),dtype=str(coords.dtype),shape=list(coords.shape),
        source_neighbor_slice_sha256=hashlib.sha256(np.ascontiguousarray(nn[first:first+count]).tobytes()).hexdigest(),
        source_cosine_slice_sha256=hashlib.sha256(np.ascontiguousarray(cs[first:first+count]).tobytes()).hexdigest(),
        query_ids_slice_sha256=hashlib.sha256(np.ascontiguousarray(np.load(c['query_ids']['path'],mmap_mode='r')[first:first+count]).tobytes()).hexdigest(),
        every_full_reference_check_retained=True,source_parameters=c,
        same_global1024_batch_boundaries=True,single_request_witnesses=witnesses.tolist(),
        reversed_first_and_last_eight_bitwise=True,reference_content_unchanged=True,
        insertion_seconds=insertion_seconds,total_seconds=time.monotonic()-started,
        source=bind(Path(__file__)),completed_utc=now()))
    print('Projection chunk complete',role,first,count,insertion_seconds,time.monotonic()-started,flush=True)


def stage():
    from .stage_benchmarks import job
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    original=ROOT/'benchmarks/monet-clip/4m/specs/U2-n60.projection.json'
    assert original.exists();s=read(original)
    assert not (Path(s['output_dir'])/'receipt.json').exists()
    oldid='bench4m-monet-clip-U2-n60-projection-batch1024-memory-v2'
    oldspec=ROOT/'specs'/(oldid+'.job.json');old=read(oldspec)
    assert old['argv'][0]==UMAP_PYTHON and old['argv'][-1]==str(original)
    assert not (ROOT/'jobs'/oldid/'state.json').exists()
    immutable(REG,dict(status='registered',qualification=bind(QUAL),original_projection_spec=bind(original),
        original_full_projection_job_retained=bind(oldspec),original_output_directory_unchanged=True,
        pilot_role='projection',pilot_first=0,pilot_rows=CHUNK,chunk_rows=CHUNK,batch_size=1024,
        numerical_settings='Unchanged100epochs,negative_sample_rate60,seed42,4threads,fullreferencechecks beforeandaftereveryinsert.',
        purpose='Measure one bounded projection chunk andqualify exact row partitioning before admitting a complete multi-job pipeline. No canonical output orfit is replaced bythis pilot.',
        limits=dict(preflight_seconds=600,chunk_seconds=600,threads=4,memory_gib=4),
        future_requirements='Before expansion, preserve complete row/ID closure,all original fit/role validation,aggregate all jobcosts,andprevent further chunk admission while a ready GPUfit is draining existing CPUchunks. Future changes needtheir own registration.',
        source=bind(Path(__file__)),registered_utc=now()))
    job('projection-chunk-pilot-preflight',[UMAP_PYTHON,'-m',MODULE+'.projection_chunk_pilot','prepare'],
        seconds=600,threads=4,memory=4,disk=.01,outputs=[DIRECTORY/'preflight.json'],dependencies=[REG,QUAL,original],priority=74)
    output=DIRECTORY/'chunks/projection'/f'00000000-{CHUNK}.json'
    job('projection-chunk-pilot-work',[UMAP_PYTHON,'-m',MODULE+'.projection_chunk_pilot','chunk','projection','0',str(CHUNK)],
        seconds=600,threads=4,memory=4,disk=.01,outputs=[output],dependencies=[DIRECTORY/'preflight.json'],priority=74)
    print('One projection chunk pilot staged; canonical producer retained.')


if __name__=='__main__':
    {'qualify':qualify,'prepare':prepare,'chunk':chunk,'stage':stage}[sys.argv[1]](*sys.argv[2:])
