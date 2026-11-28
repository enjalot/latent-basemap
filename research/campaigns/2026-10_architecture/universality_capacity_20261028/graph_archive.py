"""Losslessly archive completed4M graph inputs after every admitted fit."""
from .common import *
from .jobs import spec,enqueue
from . import checkpoint_archive,main_fits
import gzip,shutil,sys,time

REG=ROOT/'registrations/U0-completed-graph-archive-v1.json'


def register():
    immutable(REG,dict(status='registered',experiment_id='UC-U0-completed-graph-archive-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),
        purpose='Keep the complete4M graph inputs bit for bit while making room for largest-reference coordinates and the prospective large-width checkpoints. Only4M graphs are eligible, after both2D fits and the16D fit plus diagnostics complete. The1M graphs remain directly available for prospective width4096 training.',
        method='The same independently verified gzip-level1 full-decompression identity check as the optimizer-checkpoint archive. Archive fuzzy NPZ and raw kNN arrays; retain every manifest/receipt. Existing binding paths are resolved through the archive ledger and restored byte-for-byte before any future reuse.',
        forecast=dict(each_cpu_threads=2,wall_bound_seconds=1200,host_gib=2,temporary_disk_gib=1.8),
        stopping='Never retire an input needed by an admitted unfinished fit. No scientific content, coordinates or model weights are discarded.'))
    for ds in ['openalex','monet']:
        deps=[dict(path=str(ROOT/'jobs'/f'10-fit-{main_fits.cell_id(ds,4000000,w)}'/'receipt.json'),status='complete') for w in [1024,2048]]
        deps += [dict(path=str(ROOT/'jobs'/f'11-fit-{ds}-A4000000-w1024-d16-s42'/'receipt.json'),status='complete'),dict(path=str(ROOT/'reports'/f'graph-locality-{ds}-v1.json'),status='complete')]
        j=spec('21-graph-archive-'+ds,MODULE+'.graph_archive',['run',ds],threads=2,memory=2,seconds=1200,disk=1.8,
            outputs=[ROOT/'archives'/f'graph-{ds}-4M.json'],card='U0',experiment='UC-U0-completed-graph-archive-v1',registration=REG,sources=[__file__,checkpoint_archive.__file__,main_fits.__file__],category='preparation')
        j['disk_by_volume_gib']={'/data':1.8};enqueue(j,deps)


def run(ds):
    t=time.monotonic();r=read(REG);checked(r['source']);folder=main_fits.graph_dir(ds,4000000);g=read(folder/'graph.json');f=read(folder/'fuzzy.json')
    output=SECONDARY/'graph-archives'/ds;output.mkdir(parents=True,exist_ok=True);records=[]
    for b in [f['edges'],g['graph_ids'],g['graph_distances']]:
        original=checked(b);dest=output/(original.name+'.gz');assert not dest.exists();temp=dest.with_suffix(dest.suffix+'.tmp');size=original.stat().st_size
        with original.open('rb') as source,temp.open('wb') as raw:
            with gzip.GzipFile(filename='',mode='wb',compresslevel=1,fileobj=raw,mtime=0) as target:shutil.copyfileobj(source,target,length=8*1024**2)
        got,n=checkpoint_archive.decompressed_sha(temp);assert got==b['sha256'] and n==size and sha(original)==got
        os.replace(temp,dest);record=dict(original=dict(**b,bytes=size),archive=dict(**bind(dest),bytes=dest.stat().st_size),lossless_verified=True)
        # An atomic per-file receipt precedes retirement, so interruption never
        # hides which original bytes are present in a compressed artifact.
        immutable(output/(original.name+'.archive.json'),record);original.unlink();records.append(record)
    immutable(ROOT/'archives'/f'graph-{ds}-4M.json',dict(status='complete',registration=bind(REG),dataset=ds,files=records,
        graph_receipt=bind(folder/'graph.json'),fuzzy_receipt=bind(folder/'fuzzy.json'),bytes_saved=sum(v['original']['bytes']-v['archive']['bytes'] for v in records),
        restore_command=f'{PYTHON} -m {MODULE}.graph_archive restore {ds}',elapsed_seconds=time.monotonic()-t,completed_utc=now()))


def restore(ds):
    r=read(ROOT/'archives'/f'graph-{ds}-4M.json');assert r['status']=='complete'
    for item in r['files']:
        original=Path(item['original']['path']);assert original.is_relative_to(main_fits.graph_dir(ds,4000000))
        if original.exists():assert sha(original)==item['original']['sha256'];continue
        assert shutil.disk_usage(original.parent).free-item['original']['bytes']>=60*GIB
        src=checked(dict(path=item['archive']['path'],sha256=item['archive']['sha256']));tmp=original.with_suffix(original.suffix+'.restore.tmp')
        with gzip.open(src,'rb') as a,tmp.open('wb') as b:shutil.copyfileobj(a,b,length=8*1024**2)
        assert sha(tmp)==item['original']['sha256'];os.replace(tmp,original)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
