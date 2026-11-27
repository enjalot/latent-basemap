"""Restore one retired, hash-bound vector cache from a verified nested prefix."""
from .common import *
from .negative_window_refinement import REG as EXPERIMENT
from .public_source import Source
from .stage_benchmarks import job
import numpy as np
import shutil
import sys
import time


REG=ROOT/'registrations/restore-fineweb-512k-vectors-v1.json'
OUT=ROOT/'reports/restore-fineweb-512k-vectors-v1.json'


def run():
    start=time.monotonic();r=read(REG);assert r['source']==bind(Path(__file__))
    for b in [r['small_fit'],r['large_fit']]:assert bind(b['path'])==b
    old,new=r['original_artifact'],r['prefix_source'];assert sha(new['path'])==new['sha256']
    target=Path(old['path']);assert not target.exists()
    s=Source('jina-fineweb-en')
    for index in [0,1]:np.testing.assert_array_equal(s.arrays('train_512k')[index],s.arrays('train_2m')[index][:524288])
    a=np.load(new['path'],mmap_mode='r');assert a.shape==(2000000,768) and a.dtype==np.float16
    assert shutil.disk_usage(target.parent).free>old['bytes']+20*1024**3
    temp=target.with_name('train_vectors.restore-scale48-v1.npy');assert not temp.exists()
    np.save(temp,a[:524288]);assert temp.stat().st_size==old['bytes'] and sha(temp)==old['sha256']
    # A hard link within the original filesystem publishes the verified cache
    # atomically and fails if another process has already recreated that path.
    os.link(temp,target);temp.unlink();assert sha(target)==old['sha256'];s.close()
    immutable(OUT,dict(status='complete',registration=bind(REG),restored_artifact=old,source_prefix=new,
        source_row_and_stable_id_prefixes_exact=True,full_original_npy_file_sha256_reproduced=True,
        no_existing_file_overwritten=True,original_validation_code_unchanged=True,
        newly_restored_bytes_outside_campaign_root=old['bytes'],source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Restored byte-identical Fineweb512K vector cache',old['bytes'],time.monotonic()-start,flush=True)


def stage():
    r=read(EXPERIMENT);small,large=[next(x for x in r['scales'] if x['rows']==n) for n in [524288,2000000]]
    a=read(small['fit']['path'])['input_artifacts']['train_vectors'];b=read(large['fit']['path'])['input_artifacts']['train_vectors']
    assert not Path(a['path']).exists() and Path(b['path']).exists()
    failed=ROOT/'jobs/r16-negative-window-524288-preflight/receipt.json';assert read(failed)['status']=='failed'
    restoration='restore-fineweb-512k-vectors-v1'
    job(restoration,[PYTHON,'-m',MODULE+'.restore_fineweb_small_vectors','run'],seconds=300,threads=2,memory=2,disk=.76,
        outputs=[OUT],dependencies=[REG],priority=38)
    oldid='r16-negative-window-524288-preflight';item=read(ROOT/'queue'/(oldid+'.json'));spec=read(item['job']['path']);newid=oldid+'-restored-v2'
    job(newid,spec['argv'],seconds=spec['seconds'],threads=spec['threads'],memory=spec['memory_gib'],disk=spec['disk_gib'],
        outputs=spec['expected_outputs'],dependencies=[*item['dependencies'],OUT,REG],priority=item['priority'],env=spec['env'])
    immutable(ROOT/'queue-cancelled'/(oldid+'.json'),dict(reason='Retry original unchanged validator only after byte-identical restoration of retired train-vector cache.',successor=newid))
    immutable(REG,dict(status='registered',source=bind(Path(__file__)),experiment=bind(EXPERIMENT),small_fit=small['fit'],large_fit=large['fit'],
        original_artifact=a,prefix_source=b,failed_preflight=bind(failed),
        expected_full_file_identity_required=True,original_artifact_must_be_absent=True,
        no_fit_or_numerical_recipe_change=True,extra_disk_bytes_outside_campaign_root=a['bytes'],registered_utc=now()))
    print('Exact missing-cache restoration and unchanged preflight retry queued')


if __name__=='__main__':{'stage':stage,'run':run}[sys.argv[1]]()
