"""Complete public insertion as bounded, independently bound row partitions.

The numerical insertion and original fit/role validators are unchanged. A
canonical receipt is published only after exact row closure and full validation.
Role timers count insertion work; the final runner timer counts assembly only.
"""
from .common import *
from . import projection_chunk_pilot as pilot
from .projection_batch_runner import paths as batch_paths
import numpy as np
import sys
import time
import types


REG=ROOT/'registrations/public-projection-pipeline-v1.json'
QUAL=ROOT/'reports/public-projection-pipeline-qualification-v1.json'
DIRECTORY=ROOT/'data/projection-pipeline'
CHUNK=131072
ROLES=('dev_queries','ref_heldout','projection')


def digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def check():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    assert q['pilot_source']==bind(pilot.__file__)
    for path,h in q['numerical_cores'].items():assert sha(path)==h
    fit,role,proof=pilot.validators();assert proof==q['validation_prefixes']
    return fit,role


def record(dataset,method):
    check();r=read(REG);assert r['source']==bind(Path(__file__)) and r['qualification']==bind(QUAL)
    return next(x for x in r['records'] if (x['dataset'],x['method'])==(dataset,method))


def parts(rows,adopt=False):
    first=262144 if adopt else 0
    assert rows>0 and (not adopt or rows>=first)
    result=[(0,first)] if adopt else []
    if rows>first:result.extend((first+i,n) for i,n in pilot.partition(rows-first,CHUNK))
    return result


def validate_pieces(rows,pieces):
    end=0
    for first,count in pieces:
        assert first==end and first%1024==0 and count>0
        end=first+count
        assert end<=rows and (end==rows or count%1024==0)
    assert end==rows


def metadata(array):
    return dict(shape=list(array.shape),dtype=str(array.dtype),content_sha256=digest(array))


def verify_array(array,binding):
    assert metadata(array)==binding


def prepare(dataset,method):
    started=time.monotonic();r=record(dataset,method);vf,vr=check()
    sp=Path(r['original_projection_spec']);c=vf(str(sp));spec=c['spec'];fit=c['fit_receipt'];fs=c['fit_spec']
    assert fit['training_size']==4000000 and fit['parameters']['dimension'] in [2,3]
    assert spec['projection_batch_size']==128 and spec['projection_threads']==4
    assert set(spec['projections'])==set(ROLES)
    identity=dict(ids_path=str(Path(fs['roles']['train']['ids']).resolve()),ids_sha256=sha(fs['roles']['train']['ids']))
    roles={};runtime={}
    for role,rs in spec['projections'].items():
        x=vr(role,rs,fs['roles'],fs['role_manifest_id'],identity,int(fit['parameters']['negative_sample_rate']),42)
        assert x['epochs']==100 and x['negative_sample_rate'] in [5,60] and x['seed']==42
        ids=np.load(fs['roles'][role]['ids'],mmap_mode='r');assert len(ids)==len(x['nearest'])==r['target_rows'][role]
        p=[(v['first'],v['rows']) for v in r['pieces'] if v['role']==role];validate_pieces(len(ids),p)
        slices=[]
        for first,count in p:
            end=first+count;slices.append(dict(first=first,rows=count,
                nearest=metadata(x['nearest'][first:end]),cosine=metadata(x['cosine'][first:end]),ids=metadata(ids[first:end])))
        roles[role]=dict(rows=len(ids),nearest=bind(rs['nearest_indices']),cosine=bind(rs['cosine_similarities']),
            query_ids=bind(fs['roles'][role]['ids']),search_receipt=bind(rs['search_receipt_path']),
            epochs=x['epochs'],negative_sample_rate=x['negative_sample_rate'],seed=x['seed'],slices=slices)
        runtime[role]=x
    reference=c['train_coords'];x=runtime['dev_queries'];insert=pilot.insert_function()
    def place(rows):
        result,receipt=insert(reference,np.ascontiguousarray(x['nearest'][rows]),np.ascontiguousarray(x['cosine'][rows]),
            epochs=100,negative_sample_rate=x['negative_sample_rate'],seed=42,check=lambda:None,query_parallel=True)
        assert receipt['fixed_reference_unchanged'];return result
    old=np.concatenate([place(np.arange(i,i+128)) for i in range(0,1024,128)])
    new=place(np.arange(1024));np.testing.assert_array_equal(new,old)
    np.testing.assert_array_equal(place(np.arange(1023,-1,-1))[::-1],new)
    for i in [0,511,1023]:np.testing.assert_array_equal(place(np.array([i]))[0],new[i])
    assert digest(reference)==c['saved_digest']
    actual,audit=batch_paths(sp);immutable(actual,dict(spec,projection_batch_size=1024))
    immutable(audit,dict(status='passed',original_projection_spec=bind(sp),actual_projection_spec=bind(actual),
        generic_qualification=bind(ROOT/'reports/public-projection-batch1024-qualification-v1.json'),
        fit=bind(c['fit_receipt_path']),source_search=roles['dev_queries']['search_receipt'],
        first1024_queries_old_new_reversed_and_single_bitwise=True,output_sha256=digest(new),
        full_reference_checks_remain_before_and_after_every_insert_call=True,epochs=100,
        negative_sample_rate=x['negative_sample_rate'],seed=42,old_batch=128,new_batch=1024,
        preflight_wall_seconds=time.monotonic()-started,source=bind(Path(__file__)),completed_utc=now()))
    immutable(r['preflight'],dict(status='passed',registration=bind(REG),qualification=bind(QUAL),
        original_projection_spec=bind(sp),actual_projection_spec=bind(actual),batch_audit=bind(audit),
        fit=bind(c['fit_receipt_path']),fit_spec=bind(c['fit_spec_path']),reference=fit['coordinates']['train'],
        reference_content_sha256=c['saved_digest'],roles=roles,source=bind(Path(__file__)),
        original_fit_and_all_role_validations_passed=True,elapsed_seconds=time.monotonic()-started,completed_utc=now()))
    print('Projection pipeline preflight passed',dataset,method,time.monotonic()-started,flush=True)


def piece(dataset,method,role,first):
    started=time.monotonic();first=int(first);r=record(dataset,method)
    plan=next(x for x in r['pieces'] if (x['role'],x['first'])==(role,first));assert not plan.get('adopted')
    pre=read(r['preflight']);assert pre['registration']==bind(REG) and pre['qualification']==bind(QUAL)
    for key in ['original_projection_spec','actual_projection_spec','batch_audit','fit','fit_spec']:
        b=pre[key];assert bind(b['path'])==b
    b=pre['reference'];assert sha(b['path'])==b['sha256']
    reference=np.array(np.load(b['path'],mmap_mode='r'),dtype=np.float32,order='C')
    assert digest(reference)==pre['reference_content_sha256'] and list(reference.shape)==b['shape']
    p=pre['roles'][role];assert bind(p['search_receipt']['path'])==p['search_receipt']
    count=plan['rows'];s=next(x for x in p['slices'] if x['first']==first);assert s['rows']==count
    arrays={key:np.load(p[name]['path'],mmap_mode='r') for key,name in [('nearest','nearest'),('cosine','cosine'),('ids','query_ids')]}
    for key,a in arrays.items():assert len(a)==p['rows'];verify_array(a[first:first+count],s[key])
    insert=pilot.insert_function();coords=np.empty((count,reference.shape[1]),np.float32)
    def place(rows):
        value,receipt=insert(reference,np.ascontiguousarray(arrays['nearest'][rows]),np.ascontiguousarray(arrays['cosine'][rows]),
            epochs=p['epochs'],negative_sample_rate=p['negative_sample_rate'],seed=p['seed'],check=lambda:None,query_parallel=True)
        assert receipt['fixed_reference_unchanged'];return value
    insertion_start=time.monotonic()
    for lo in range(0,count,1024):
        hi=min(lo+1024,count);coords[lo:hi]=place(slice(first+lo,first+hi))
    insertion_seconds=time.monotonic()-insertion_start
    assert np.isfinite(coords).all()
    witnesses=np.unique([0,count//2,count-1])
    for row in witnesses:np.testing.assert_array_equal(place(np.array([first+row]))[0],coords[row])
    reverse=np.unique(np.r_[np.arange(min(8,count)),np.arange(max(0,count-8),count)])[::-1]
    np.testing.assert_array_equal(place(first+reverse),coords[reverse])
    for key,a in arrays.items():verify_array(a[first:first+count],s[key])
    assert digest(reference)==pre['reference_content_sha256'] and sha(b['path'])==b['sha256']
    path=Path(plan['receipt']).with_suffix('.npy');path.parent.mkdir(parents=True,exist_ok=True);assert not path.exists();np.save(path,coords)
    immutable(plan['receipt'],dict(status='complete',registration=bind(REG),preflight=bind(r['preflight']),
        role=role,first=first,rows=count,coordinates=bind(path),shape=list(coords.shape),dtype=str(coords.dtype),
        source_slice=s,reference_content_unchanged=True,every_full_reference_check_retained=True,
        single_request_witnesses=witnesses.tolist(),reversed_first_and_last_eight_bitwise=True,
        insertion_seconds=insertion_seconds,total_seconds=time.monotonic()-started,source=bind(Path(__file__)),completed_utc=now()))
    print('Projection piece complete',dataset,method,role,first,count,insertion_seconds,time.monotonic()-started,flush=True)


def assemble(dataset,method):
    started=time.monotonic();r=record(dataset,method);pre=read(r['preflight']);vf,vr=check()
    assert pre['registration']==bind(REG) and pre['source']==bind(Path(__file__))
    for key in ['original_projection_spec','actual_projection_spec','batch_audit','fit','fit_spec']:
        b=pre[key];assert bind(b['path'])==b
    runner,original=pilot.modules();captured={};work=[]
    def roles(output,reference,projections,**kwargs):
        assert kwargs['batch_size']==1024 and kwargs['query_threads']==4
        result={}
        for role,rs in projections.items():
            c=vr(role,rs,kwargs['roles'],kwargs['role_manifest_id'],kwargs['train_identity'],kwargs['fit_negative_sample_rate'],kwargs['default_seed'])
            entries=[x for x in r['pieces'] if x['role']==role];n=len(c['nearest'])
            validate_pieces(n,[(x['first'],x['rows']) for x in entries])
            ids=np.load(pre['roles'][role]['query_ids']['path'],mmap_mode='r');assert len(ids)==n
            coords=np.empty((n,reference.shape[1]),np.float32);seconds=0.;receipts=[]
            for entry in entries:
                p=read(entry['receipt']);assert p['status']=='complete' and p['role']==role
                first,count=entry['first'],entry['rows'];assert p['first']==first and p['rows']==count
                s=next(x for x in pre['roles'][role]['slices'] if x['first']==first)
                for name,a in [('nearest',c['nearest']),('cosine',c['cosine']),('ids',ids)]:verify_array(a[first:first+count],s[name])
                if entry.get('adopted'):
                    assert (dataset,method,role,first,count)==('monet-clip','U2-n60','projection',0,262144)
                    assert bind(entry['receipt'])==entry['adopted']
                    old=read(p['preflight']['path']);assert bind(p['preflight']['path'])==p['preflight']
                    assert old['fit']==pre['fit'] and old['reference_content_sha256']==pre['reference_content_sha256']
                    for key,field in [('nearest','source_neighbor_slice_sha256'),('cosine','source_cosine_slice_sha256'),('ids','query_ids_slice_sha256')]:assert s[key]['content_sha256']==p[field]
                    assert p['source']==bind(pilot.__file__)
                else:
                    assert p['registration']==bind(REG) and p['preflight']==bind(r['preflight']) and p['source_slice']==s
                    assert p['source']==bind(Path(__file__))
                assert p['reference_content_unchanged'] and p['every_full_reference_check_retained'] and p['reversed_first_and_last_eight_bitwise']
                b=p['coordinates'];assert bind(b['path'])==b;value=np.load(b['path'],mmap_mode='r')
                assert value.shape==(count,reference.shape[1]) and value.dtype==np.float32 and np.isfinite(value).all()
                coords[first:first+count]=value;seconds+=p['insertion_seconds'];receipts.append(bind(entry['receipt']))
                work.append(dict(role=role,first=first,rows=count,receipt=bind(entry['receipt']),job=entry['job'],adopted=bool(entry.get('adopted')),insertion_seconds=p['insertion_seconds']))
            artifact=runner._save_coordinate(output,role,coords)
            insertion=REPO/'experiments/hierarchy/umap_frozen_transform.py';parallel=insertion.with_name('umap_query_parallel.py')
            vendor=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/window-umap-source-v1/manifest.json')
            result[role]=dict(**artifact,projection_seconds=seconds,projection_queries_per_second=n/seconds,
                projection_seconds_scope='Sum of numerical insertion intervals across bounded pieces; excludes validation and assembly.',
                pieces=receipts,projection=dict(pipeline='hierarchy.umap_frozen_transform.insert',epochs=c['epochs'],
                    negative_sample_rate=c['negative_sample_rate'],seed=c['seed'],query_batch_size=1024,query_parallel=True,
                    query_threads=4,neighbor_ids_sha256=digest(c['nearest']),cosine_similarities_sha256=digest(c['cosine']),
                    source_search_index=rs.get('search_index') or dict(status='not_bound_by_spec'),fixed_reference_unchanged=True,
                    search_receipt_path=str(c['search_receipt_path']),search_receipt_sha256=rs['search_receipt_sha256'],
                    frozen_insert_source_sha256=sha(insertion),parallel_query_source_sha256=sha(parallel),
                    vendor_source_manifest_path=str(vendor),vendor_source_manifest_sha256=sha(vendor)))
        audit=read(pre['batch_audit']['path']);assert audit['first1024_queries_old_new_reversed_and_single_bitwise']
        return dict(roles=result,batch_permutation_qualification=dict(passed=True,witness_queries=1024,
            whole_vs_chunked_bit_exact=True,whole_vs_reversed_order_bit_exact=True,epochs=100,
            negative_sample_rate=kwargs['fit_negative_sample_rate'],seed=42,batch_audit=pre['batch_audit']))
    def capture(path,value):
        assert str(path)==r['target_projection'];captured['value']=value
    function=types.FunctionType(original.run.__code__,dict(original.run.__globals__,_project_roles=roles,_write_json=capture),
        original.run.__name__,original.run.__defaults__,original.run.__closure__)
    result=function(pre['actual_projection_spec']['path']);assert result['status']=='complete',result.get('error')
    assert captured['value'] is result
    result.update(elapsed_seconds_scope='Final assembly process only; insertion work is reported by role and pipeline jobs.',
        projection_pipeline=dict(registration=bind(REG),qualification=bind(QUAL),preflight=bind(r['preflight']),
            pieces=work,all_rows_once_in_original_order=True,all_original_fit_role_checks_rerun=True,
            same_original_projection_runner_code_object=True,source=bind(Path(__file__)),
            preflight_job=r['preflight_job'],assembly_job=r['assembly_job'],additional_pilot_validation_job=r.get('pilot_preflight_job')))
    immutable(r['target_projection'],result)
    print('Canonical projection assembled',dataset,method,sum(x['rows'] for x in work),time.monotonic()-started,flush=True)


if __name__=='__main__':
    {'prepare':prepare,'piece':piece,'assemble':assemble}[sys.argv[1]](*sys.argv[2:])
