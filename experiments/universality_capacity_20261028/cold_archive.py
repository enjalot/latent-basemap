"""Lossless archival of completed fixtures and fully consumed1M graph inputs."""
from .common import *
from .jobs import spec,enqueue
from . import checkpoint_archive,main_fits
import gzip,shutil,sys,time

REG=ROOT/'registrations/U0-cold-artifact-archive-v1.json'


def register():
    groups={}
    for group,folder,receipt in [('qualification-2d','training-qualification-v2','07b-training-observation-qualification-v2'),('qualification-d16','training-qualification-d16-v1','07d-training-observation-d16')]:
        paths=sorted((ROOT/'data'/folder).rglob('*.pt'))
        groups[group]=dict(files=[dict(**bind(p),bytes=p.stat().st_size) for p in paths],dependencies=[dict(path=str(ROOT/'jobs'/receipt/'receipt.json'),status='complete')])
    for ds in ['openalex','monet']:
        folder=main_fits.graph_dir(ds,1000000);g=read(folder/'graph.json');f=read(folder/'fuzzy.json');paths=[checked(v) for v in [f['edges'],g['graph_ids'],g['graph_distances']]]
        deps=[dict(path=str(ROOT/'jobs'/('10-fit-'+main_fits.cell_id(ds,1000000,w))/'receipt.json'),status='complete') for w in [1024,2048,4096]]
        deps.append(dict(path=str(ROOT/'jobs'/f'09-native-{ds}-A1M-s42/receipt.json'),status='complete'))
        groups['graph1m-'+ds]=dict(files=[dict(**bind(p),bytes=p.stat().st_size) for p in paths],dependencies=deps)
    immutable(REG,dict(status='registered',experiment_id='UC-U0-cold-artifact-archive-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),groups=groups,
        purpose='Retain every byte of finished numerical fixtures and graph inputs after ALL current consumers, including both large-width probes, have completed. Make room within the unchanged20GiB cap without deleting scientific state.',
        procedure='Deterministic gzip1 and independent full decompression SHA/length verification. Per-file immutable receipt precedes removal of uncompressed input. Inference exports for scientific fits stay directly available; fixture model exports are cold archived. A restore command recovers exact original paths.',
        forecast='2CPUthreads/2GiB RAM/1800seconds per group, disk reservation bounded by total original bytes plus.02GiB; no GPU.'))
    for group,value in groups.items():
        disk=sum(v['bytes'] for v in value['files'])/GIB+.02
        j=spec('22-cold-archive-'+group,MODULE+'.cold_archive',['run',group],threads=2,memory=2,seconds=1800,disk=disk,
            outputs=[ROOT/'archives'/('cold-'+group+'.json')],card='U0',experiment='UC-U0-cold-artifact-archive-v1',registration=REG,sources=[__file__,checkpoint_archive.__file__],category='preparation')
        j['disk_by_volume_gib']={'/data2':disk};enqueue(j,value['dependencies'])


def run(group):
    t=time.monotonic();r=read(REG);checked(r['source']);items=[];folder=ROOT/'cold-archives'/group;folder.mkdir(parents=True,exist_ok=True)
    for i,b in enumerate(r['groups'][group]['files']):
        src=checked(dict(path=b['path'],sha256=b['sha256']));assert src.is_relative_to(ROOT) or src.is_relative_to(SECONDARY)
        dest=folder/f'{i:02d}-{src.name}.gz';assert not dest.exists();tmp=dest.with_suffix('.gz.tmp')
        with src.open('rb') as a,tmp.open('wb') as raw:
            with gzip.GzipFile(filename='',mode='wb',compresslevel=1,fileobj=raw,mtime=0) as z:shutil.copyfileobj(a,z,length=8*1024**2)
        digest,size=checkpoint_archive.decompressed_sha(tmp);assert digest==b['sha256'] and size==b['bytes'] and sha(src)==digest
        os.replace(tmp,dest);item=dict(original=b,archive=dict(**bind(dest),bytes=dest.stat().st_size),lossless_verified=True)
        immutable(folder/f'{i:02d}-retirement.json',item);src.unlink();items.append(item)
    immutable(ROOT/'archives'/('cold-'+group+'.json'),dict(status='complete',registration=bind(REG),files=items,bytes_saved=sum(v['original']['bytes']-v['archive']['bytes'] for v in items),
        restore_command=f'{PYTHON} -m {MODULE}.cold_archive restore {group}',elapsed_seconds=time.monotonic()-t,completed_utc=now()))


def restore(group):
    r=read(ROOT/'archives'/('cold-'+group+'.json'));assert r['status']=='complete'
    for item in r['files']:
        dst=Path(item['original']['path']);assert dst.is_relative_to(ROOT) or dst.is_relative_to(SECONDARY)
        if dst.exists():assert sha(dst)==item['original']['sha256'];continue
        assert shutil.disk_usage(dst.parent).free-item['original']['bytes']>=60*GIB
        src=checked(dict(path=item['archive']['path'],sha256=item['archive']['sha256']));tmp=dst.with_suffix(dst.suffix+'.restore.tmp')
        with gzip.open(src,'rb') as a,tmp.open('wb') as b:shutil.copyfileobj(a,b,length=8*1024**2)
        assert sha(tmp)==item['original']['sha256'] and tmp.stat().st_size==item['original']['bytes'];os.replace(tmp,dst)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
