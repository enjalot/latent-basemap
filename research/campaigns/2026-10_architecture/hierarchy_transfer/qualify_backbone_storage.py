"""Qualify lossless persistence using already reviewed arrays and fake deltas."""
import copy
import importlib.util
import io
import os
from pathlib import Path
import tempfile
import time
import numpy as np
from common import H, read, sha, now, guard
from depth_backbone_math import Inputs, PANELS, columns, bytes_guard, compact_write as write
from lossless_bootstrap_storage import encode, decode, save, load, payload, digest
import followup_stats


def run():
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);a=Inputs();records=[]
    a.bind(H/'depth-backbone-storage-amendment-v1.json')
    frozen=H/'code-v137/followup_stats.py';a.bind(frozen)
    spec=importlib.util.spec_from_file_location('frozen_backbone_statistics',frozen)
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    roundtrip_cells=0
    for population,stage,width in [('main','depth-resolution-evaluation-v1',24),('wide','depth-wide-evaluation-v1',30)]:
        assert read(H/stage/'terminal.json')['status']=='complete'
        for name in PANELS:
            for dimension in [2,3]:
                guard();root=H/stage/f'{name}-{dimension}d';r=a.receipt(root)
                array=np.ascontiguousarray(a.array(root,'paired-bootstrap-delta.f64.npy',r)[:,:width])
                assert array.shape==(20000,width) and array.dtype==np.float64
                blob,storage=encode(array);restored=decode(blob,storage)
                assert payload(restored)==payload(array)
                assert encode(array)[0]==blob
                records.append(dict(population=population,case=f'{name}-{dimension}d',**storage,
                                    all_bytes_identical=True,deterministic_gzip=True))
                roundtrip_cells+=array.size
    rng=np.random.default_rng(202610193200);delta=rng.normal(0,.01,(2048,24))
    # Reuse previously reviewed replicate values; this test does not invent a
    # new statistical result for the stronger-parent maps.
    reference=H/'depth-resolution-evaluation-v1/monet-clip512-2d'
    replicated=np.ascontiguousarray(a.array(reference,'paired-bootstrap-delta.f64.npy')[:,:24])
    metadata=read(reference/'complete.json')['inference']['bootstrap']
    old.bootstrap=lambda x,seed:(replicated,copy.deepcopy(metadata))
    followup_stats.bootstrap=lambda x,seed:(replicated,copy.deepcopy(metadata))
    corruption_checks=[]
    with tempfile.TemporaryDirectory(prefix='backbone-lossless-') as directory:
        base=Path(directory);plain=base/'plain';packed=base/'packed';plain.mkdir();packed.mkdir()
        expected=old.analyze('monet-clip512','monet-clip512-2d',delta,columns('main'),202610197200,plain)
        actual=followup_stats.analyze('monet-clip512','monet-clip512-2d',delta,columns('main'),202610197200,packed,bootstrap_writer=save)
        storage=actual.pop('bootstrap_storage');assert actual==expected
        assert sha(plain/'paired-bootstrap-delta.f64.npy')==storage['raw_npy_sha256']
        receipt=dict(inference={**actual,'bootstrap_storage':storage},files={storage['filename']:storage['compressed_sha256']})
        values=load(Inputs(),packed,receipt)
        assert payload(values)==(plain/'paired-bootstrap-delta.f64.npy').read_bytes()
        blob=(packed/storage['filename']).read_bytes()
        for kind in ['compressed_checksum','raw_npy_checksum','array_checksum','shape','dtype','truncated']:
            altered=copy.deepcopy(storage);bad=blob
            if kind=='compressed_checksum':altered['compressed_sha256']='0'*64
            elif kind=='raw_npy_checksum':altered['raw_npy_sha256']='0'*64
            elif kind=='array_checksum':altered['raw_array_sha256']='0'*64
            elif kind=='shape':altered['shape']=[20000,23]
            elif kind=='dtype':altered['dtype']='<f4'
            elif kind=='truncated':bad=blob[:-1]
            try:decode(bad,altered)
            except (AssertionError,ValueError,EOFError):corruption_checks.append(kind)
            else:raise AssertionError('Accepted corrupted storage: '+kind)
    # Persist a small real loader fixture; large equivalence files were temporary.
    fixture=np.asarray([[0.,-0.,1/3,-1/15],[np.nextafter(1.,2.),1e-100,1e100,-3.14159]],np.float64)
    stored=save(out/'fixture.npy',fixture);reloaded=decode((out/stored['filename']).read_bytes(),stored)
    assert payload(fixture)==payload(reloaded)
    savings=sum(r['raw_npy_bytes']-r['compressed_bytes'] for r in records)
    assert savings>25*2**20,'Insufficient observed savings on prior representative bootstrap arrays'
    write(out/'bindings.json',a.bindings)
    write(out/'summary.json',dict(status='complete',utc=now(),seconds=time.monotonic()-tick,
        representative_roundtrips=records,bitexact_float64_cells=roundtrip_cells,
        observed_total_saved_bytes=savings,full_inference_record_identical_to_v137_except_storage_metadata=True,
        all_raw_NPY_bytes_identical=True,corruption_rejections=corruption_checks,small_loader_fixture=stored,
        large_fixture_files_temporary=True,new_map_quality_read=False,new_scientific_inference=False,
        bindings_sha256=sha(out/'bindings.json'),files={stored['filename']:sha(out/stored['filename'])},
        artifact_bytes=bytes_guard(),scope='Lossless format qualification only. All scientific settings and frozen cases unchanged.'))


if __name__=='__main__':run()
