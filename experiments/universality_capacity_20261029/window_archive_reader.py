"""Resolve one inherited lossless graph archive without changing fit identity."""
from .common import *
from . import fits
from .jobs import enqueue
from .scheduler_v3 import admission_lock, charged_cpu_seconds
from contextlib import contextmanager
import sys

REG = ROOT/'registrations/operations-openalex-window-archive-reader-v1.json'
SCIENCE = ROOT/'registrations/window-v1.json'
ARCHIVE = PREV/'cold-archives/graph1m-openalex/00-retirement.json'
OLD = '13-fit-openalex-A1000000-w1024-d2-s42-window500k-archive-order-v1'
NEW = OLD+'-reader-v1'
NAME = 'openalex-A1000000-w1024-d2-s42-window500k'


def register():
    from basemap.graph_validation import validate_graph_content
    failed = ROOT/'jobs'/OLD
    receipt = read(failed/'receipt.json')
    assert receipt['status']=='failed' and receipt['returncode']==1
    assert "KeyError: 'edge_archive'" in (failed/'stdout.log').read_text()
    assert not (SECONDARY/'fits'/NAME/'identity.json').exists()
    science = read(SCIENCE); cell = next(c for c in science['cells'] if c['id']==NAME)
    archive = read(ARCHIVE); assert archive['lossless_verified']
    assert archive['original']['sha256']==read(checked(cell['fuzzy']))['edges']['sha256']
    with fits.graph_bytes(dict(cell, edge_archive=bind(ARCHIVE))) as (p, fr, gr):
        assert sha(p)==fr['edges']['sha256']
        validation = validate_graph_content(str(p), read(checked(fr['manifest'])), require_manifest_sha=True)
    item = read(ROOT/'queue'/(OLD+'.json')); old = read(checked(item['spec']))
    sources = list(dict.fromkeys([str(__file__), *[b['path'] for b in old['source_bindings']]]))
    terminal=set(); cpu=gpu=0.
    for p in (ROOT/'jobs').glob('*/receipt.json'):
        j=read(p.parent/'spec.json');v=read(p);terminal.add(j['id']);cpu+=charged_cpu_seconds(v,p.parent);gpu+=v.get('gpu_stage_seconds',0)
    for p in (ROOT/'accounting').glob('*.json'):
        v=read(p)
        if 'cpu_seconds' in v:cpu+=v['cpu_seconds'];gpu+=v.get('gpu_stage_seconds',0)
    for p in (ROOT/'queue').glob('*.json'):
        j=read(checked(read(p)['spec']))
        if j['id'] not in terminal:cpu+=(j['seconds']+20)*(j['threads']+1);gpu+=j['seconds']+20 if j['gpu'] else 0
    assert (cpu+3470*5)/3600<232 and (gpu+3470)/3600<24
    with admission_lock(ROOT):
        immutable(REG, dict(status='registered', experiment_id='UC-B2-window-archive-reader-v1', created_utc=now(),
            scientific_registration=bind(SCIENCE), sources=[bind(p) for p in sources], archive=bind(ARCHIVE),
            prior_failure=bind(failed/'receipt.json'), prior_stdout=bind(failed/'stdout.log'),
            cause='The inherited OpenAlex1M graph was losslessly archived at predecessor closure, but the second-batch cell omitted its archive locator. Failure occurred before fit identity or model creation.',
            change='Supply the exact inherited archive to the unchanged graph reader through a process-local adapter. Full restored byte hash and production graph validator pass. Original scientific cell, identity, graph, RNG, successful-update horizon and all numerical sources remain unchanged.',
            qualification=dict(status='passed', restored_original_sha256=fr['edges']['sha256'], production_graph_validation=validation),
            stopping='One fresh fit after a pre-fit input-resolution failure, under the original3450second/.85GiB/24GiB-RAM bounds. No implicit repeat on later failure. All original failed cost remains charged.',
            forecast=dict(new_cpu_core_hours_bound=3470*5/3600,new_gpu_stage_hours_bound=3470/3600,
                campaign_cpu_core_hours_full_bound=(cpu+3470*5)/3600,campaign_gpu_stage_hours_full_bound=(gpu+3470)/3600)))
        os.replace(ROOT/'queue'/(OLD+'.json'), ROOT/'retired-queue'/(OLD+'.json'))
        successor=dict(old,id=NEW,registration=bind(REG),source_bindings=[bind(p) for p in sources],
            argv=[PYTHON,'-m',MODULE+'.window_archive_reader','run'])
        enqueue(successor,item['dependencies'])
        changes=[]
        for p in sorted((ROOT/'queue').glob('*.json')):
            child_item=read(p)
            if not any(d.get('path')==str(failed/'receipt.json') and d.get('status')=='complete' for d in child_item['dependencies']):continue
            child=read(checked(child_item['spec']))
            assert not (ROOT/'jobs'/child['id']).exists(), 'Do not replace any started consumer'
            os.replace(p,ROOT/'retired-queue'/p.name)
            new=dict(child,id=child['id']+'-reader-v1')
            deps=[dict(d,path=str(ROOT/'jobs'/NEW/'receipt.json')) if d.get('path')==str(failed/'receipt.json') else d for d in child_item['dependencies']]
            enqueue(new,deps); changes.append(dict(old=child['id'],new=new['id']))
        immutable(ROOT/'audits/window-archive-reader-enrollment-v1.json',dict(status='complete',registration=bind(REG),rewired=changes,created_utc=now()))
    print(json.dumps(read(REG)['forecast'],indent=2))


def run():
    r=read(REG)
    for b in r['sources']:checked(b)
    checked(r['scientific_registration']);checked(r['archive'])
    original=fits.graph_bytes
    @contextmanager
    def reader(cell):
        assert cell['id']==NAME
        with original(dict(cell,edge_archive=r['archive'])) as value:yield value
    fits.graph_bytes=reader
    try:fits.run(NAME,str(SCIENCE))
    finally:fits.graph_bytes=original


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
