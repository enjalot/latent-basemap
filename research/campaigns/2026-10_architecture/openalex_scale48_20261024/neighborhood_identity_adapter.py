"""Match canonical signed-int64 ID hashes without altering ID arrays or scores."""
from .common import *
from . import neighborhood_overlap_source as source
from . import neighborhood_overlap_maps as maps
from .public_source import Source
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from experiments.benchmark_20261019.truth import array_sha256
import numpy as np
import types
import sys


QUAL=ROOT/'reports/neighborhood-overlap-id-adapter-qualification-v1.json'
REG=ROOT/'registrations/neighborhood-overlap-id-adapter-v2.json'


def canonical_ids(value):
    a=np.asarray(value);assert a.dtype.kind in 'iu' and a.dtype.itemsize==8
    b=np.asarray(a,np.int64)
    # uint64 and int64 represent the identical 64-bit identity; preserve bits.
    assert a.tobytes()==b.tobytes()
    return array_sha256(b)


def qualify():
    a=np.array([0,1,2**63-1,2**63,2**64-1],np.uint64);b=a.view(np.int64)
    assert canonical_ids(a)==canonical_ids(b)==array_sha256(b)
    assert array_sha256(a)!=array_sha256(b) and canonical_ids(a[::-1])!=canonical_ids(a)
    try:canonical_ids(a.astype(np.float64))
    except AssertionError:pass
    else:raise AssertionError('Floating identity accepted')
    reg=read(source.REG);inherited=read(reg['query_selection']['path']);s=Source(reg['dataset'])
    pos=np.load(reg['query_positions']['path']);qi=s.arrays('dev_queries')[1];ri=s.arrays('ref_heldout')[1]
    selected=qi[pos];assert canonical_ids(selected)==inherited['query_ids_sha256']
    # Sorting must follow the same signed identity convention as the inherited check.
    # Fineweb IDs here do not cross the signed boundary; verify that, rather than assume.
    assert np.all(qi<=np.iinfo(np.int64).max) and np.all(ri<=np.iinfo(np.int64).max)
    assert canonical_ids(np.sort(ri))==inherited['reference_ids_set_sha256'][str(len(ri))]
    md=read(reg['metadata']['path'])['datasets'][reg['dataset']]
    assert canonical_ids(qi)==md['query_identity'];np.testing.assert_array_equal(qi,np.load(md['query_ids']['path']))
    records=[x for x in maps.score_records() if x['family']=='canonical_benchmark' and x['dataset']==reg['dataset'] and x['reference_panel']=='ref-heldout' and x['query_role']=='dev_queries']
    for r in records:
        assert r['query_ids_sha256']==canonical_ids(qi) and r['reference_ids_set_sha256']==canonical_ids(np.sort(ri))
    failed=ROOT/'jobs/fineweb-neighborhood-overlap-source-v1/receipt.json';f=read(failed)
    assert f['status']=='failed' and not source.BASE.exists()
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),original_source=bind(source.__file__),original_maps=bind(maps.__file__),
        failed_attempt=bind(failed),signed_and_unsigned_64bit_patterns_preserved=True,changed_order_and_float_rejected=True,
        actual_query_selection_matches=True,all_actual_ids_within_signed_range=True,canonical_score_bindings_checked=len(records),
        canonical_query_identity=canonical_ids(qi),canonical_sorted_reference_identity=canonical_ids(np.sort(ri)),
        selected_ids_native_dtype=str(selected.dtype),numerical_function_code_objects_unchanged=True,
        adaptation='Inject only array_sha256 for ID arrays, normalizing the hash input to int64 as canonical truth and inherited region-purity do. Native arrays and their raw-byte bindings are retained. Add adapter provenance to newly produced reports.',
        completed_utc=now()))
    s.close();print('Neighborhood ID adapter qualified against',len(records),'canonical panels')


def run(kind,*args):
    q=read(QUAL);assert q['source']==bind(Path(__file__)) and q['original_source']==bind(source.__file__) and q['original_maps']==bind(maps.__file__)
    reg=read(REG);assert reg['qualification']==bind(QUAL)
    function=source.run if kind=='source' else maps.run
    original_immutable=function.__globals__['immutable']
    def emit(path,value):
        original_immutable(path,dict(value,identity_hash_adapter=dict(registration=bind(REG),qualification=bind(QUAL),
            source=bind(Path(__file__)),canonical_id_hash_dtype='int64',native_id_arrays_and_raw_bytes_unchanged=True)))
    adapted=types.FunctionType(function.__code__,dict(function.__globals__,array_sha256=canonical_ids,immutable=emit),
        function.__name__,function.__defaults__,function.__closure__)
    adapted(*args)


def stage():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    revisions=[]
    ids=['fineweb-neighborhood-overlap-source-v1']+['neighborhood-overlap-map-'+r['condition']['key'] for r in read(maps.ADMISSION)['roster']]
    for oldid in ids:
        oldq=read(ROOT/'queue'/(oldid+'.json'));old=read(oldq['job']['path']);newid=oldid+'-id-v2'
        source_job=oldid==ids[0]
        if source_job:assert read(ROOT/'jobs'/oldid/'receipt.json')['status']=='failed'
        else:assert not (ROOT/'jobs'/oldid/'state.json').exists()
        assert not any(Path(p).exists() for p in old['expected_outputs'])
        arguments=['source'] if source_job else ['map',old['argv'][-1]]
        job(newid,[PYTHON,'-m',MODULE+'.neighborhood_identity_adapter','run',*arguments],
            gpu=old['gpu'],fit=old['is_fit'],seconds=old['seconds'],threads=old['threads'],memory=old['memory_gib'],disk=old['disk_gib'],
            outputs=old['expected_outputs'],dependencies=[*oldq['dependencies'],REG],priority=oldq['priority'],env=old['env'])
        validate(read(ROOT/'specs'/(newid+'.job.json')),read(ROOT/'campaign.json'))
        immutable(ROOT/'queue-cancelled'/(oldid+'.json'),dict(reason='Canonical int64 identity-hash adapter; native IDs and numerical code unchanged. Failed source attempt retained.',successor=newid))
        revisions.append(dict(original=oldq['job'],successor=bind(ROOT/'specs'/(newid+'.job.json'))))
    immutable(REG,dict(status='registered',qualification=bind(QUAL),source=bind(Path(__file__)),revisions=revisions,
        original_source_registration=bind(source.REG),original_map_registration=bind(maps.ADMISSION),
        no_source_vectors_neighbors_query_selection_or_metric_changes=True,registered_utc=now()))
    print('Registered signed-ID hash adapter for source and nine maps')


if __name__=='__main__':{'qualify':qualify,'stage':stage,'run':run}[sys.argv[1]](*sys.argv[2:])
