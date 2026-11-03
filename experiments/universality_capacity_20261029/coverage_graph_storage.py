"""Lossless graph transport for the already registered MONET continuation."""
from .common import *
from .jobs import spec, enqueue
from . import fits, resume_fit_v2
from .scheduler_v3 import admission_lock, alive
from experiments.universality_capacity_20261028 import graph_ram_v2
from contextlib import contextmanager
import gzip
import shutil
import sys
import time

NAME = 'monet-coverage1000000-w1024-d2-s42'
OLD = '11-fit-'+NAME+'-resume-v2'
NEW = OLD+'-graph-v1'
REG = ROOT/'registrations/operations-coverage-graph-storage-v1.json'
ARCHIVE = ROOT/'archives/coverage-graph-monet-v1.json'


def inactive(job_id):
    assert not (ROOT/'jobs'/job_id/'receipt.json').exists()
    p = ROOT/'jobs'/job_id/'state.json'
    if p.exists():
        s = read(p)
        assert not (s.get('status') == 'running' and
                    (alive(s.get('controller', {})) or alive(s.get('child', {}))))


def register():
    resume_path = ROOT/'registrations'/(NAME+'-safe-resume-v2.json')
    resume = read(resume_path)
    science = read(checked(resume['scientific_registration']))
    cell = next(v for v in science['cells'] if v['id'] == NAME)
    fuzzy = read(checked(cell['fuzzy']))
    original = checked(fuzzy['edges'])
    inputs = [__file__, fits.__file__, resume_fit_v2.__file__, graph_ram_v2.__file__,
              REPO/'basemap/graph_validation.py', *[b['path'] for b in science['sources']]]
    inputs = list(dict.fromkeys(inputs))
    with admission_lock(ROOT):
        inactive(OLD)
        old_item = read(ROOT/'queue'/(OLD+'.json'))
        old = read(checked(old_item['spec']))
        immutable(REG, dict(status='registered', experiment_id='UC-B2-coverage-graph-storage-v1',
            created_utc=now(), sources=[bind(p) for p in inputs], continuation=bind(resume_path),
            scientific_registration=resume['scientific_registration'], fuzzy=cell['fuzzy'],
            original=dict(**fuzzy['edges'], bytes=original.stat().st_size),
            archive_receipt=str(ARCHIVE), predecessor_spec=old_item['spec'],
            purpose='Free disk for the independent OpenAlex native3D comparison. Preserve every graph byte and the original coverage continuation trajectory.',
            transport='Gzip1 full-file archive. Independently decompress to a kernel-sealed RAM file, verify full SHA/size and production graph content validation before retiring the disk original. The inherited qualified fits.graph_bytes reader receives only an execution-local edge_archive binding; the scientific cell/identity/recipe remain unchanged.',
            qualification='Full actual-graph byte identity, original manifest content validation, array shapes/dtypes/witness values, and write rejection on the sealed memfd. All must pass before retirement and successor execution.',
            forecast=dict(archive_seconds=300, archive_cpu_core_hours_bound=320*2/3600,
                          archive_memory_gib=3, archive_disk_gib=.32,
                          continuation_extra_memory_gib=1, continuation_seconds_unchanged=old['seconds']),
            stopping='No graph or coordinate change. Failure preserves the original graph and blocks only this transport successor. A further continuation failure needs fresh review; original failed training cost remains charged.'))
        os.replace(ROOT/'queue'/(OLD+'.json'), ROOT/'retired-queue'/(OLD+'.json'))
        archive_job = spec('08c-archive-monet-coverage-graph', MODULE+'.coverage_graph_storage', ['archive'],
                           threads=1, memory=3, seconds=300, disk=.32, outputs=[ARCHIVE],
                           card='shared', experiment='UC-B2-coverage-graph-storage-v1',
                           registration=REG, sources=inputs, category='preparation')
        enqueue(archive_job)
        successor = dict(old, id=NEW,
            argv=[PYTHON, '-m', MODULE+'.coverage_graph_storage', 'run'],
            memory_gib=old['memory_gib']+1, registration=bind(REG),
            experiment_id='UC-B2-coverage-graph-storage-v1', source_bindings=[bind(p) for p in inputs])
        enqueue(successor, [*old_item['dependencies'], dict(path=str(ARCHIVE), status='complete')])
        replaced = []
        for p in sorted((ROOT/'queue').glob('*.json')):
            item = read(p)
            if not any(v.get('path') == str(ROOT/'jobs'/OLD/'receipt.json') for v in item['dependencies']):
                continue
            child = read(checked(item['spec'])); inactive(child['id'])
            os.replace(p, ROOT/'retired-queue'/p.name)
            new = dict(child, id=child['id']+'-graph-v1')
            deps = [dict(v, path=str(ROOT/'jobs'/NEW/'receipt.json'))
                    if v.get('path') == str(ROOT/'jobs'/OLD/'receipt.json') else v for v in item['dependencies']]
            enqueue(new, deps); replaced.append(dict(old=child['id'], new=new['id']))
        immutable(ROOT/'audits/coverage-graph-storage-enrollment-v1.json',
                  dict(status='complete', created_utc=now(), registration=bind(REG),
                       retired_resume_job=OLD, successor=NEW, dependencies_replaced=replaced))
    print(json.dumps(dict(registration=str(REG), successor=NEW), indent=2))


def registry():
    r = read(REG)
    for binding in r['sources']:
        checked(binding)
    checked(r['continuation']); checked(r['scientific_registration'])
    return r


def archive():
    import numpy as np
    from basemap.graph_validation import validate_graph_content
    started = time.monotonic(); r = registry()
    b = r['original']; original = checked({k: b[k] for k in ['path', 'sha256']})
    assert original.stat().st_size == b['bytes'] and b['bytes'] < .30*GIB
    dest = ROOT/'cold-archives/monet-coverage-fuzzy-edges.npz.gz'
    dest.parent.mkdir(exist_ok=True)
    assert not dest.exists() and not ARCHIVE.exists()
    # Disk scratch is prospectively reserved; originals remain until verification.
    tmp = dest.with_suffix('.gz.tmp')
    with original.open('rb') as inp, tmp.open('wb') as raw:
        with gzip.GzipFile(filename='', mode='wb', compresslevel=1, fileobj=raw, mtime=0) as out:
            shutil.copyfileobj(inp, out, length=8*1024**2)
        raw.flush(); os.fsync(raw.fileno())
    assert tmp.stat().st_size <= .32*GIB
    archive_binding = dict(**bind(tmp), bytes=tmp.stat().st_size)
    fd, path, size = graph_ram_v2.ram_file(b, archive_binding)
    try:
        fuzzy = read(checked(r['fuzzy']))
        validator = validate_graph_content(path, read(checked(fuzzy['manifest'])), require_manifest_sha=True)
        with np.load(original) as before, np.load(path) as after:
            assert before.files == after.files
            for key in before.files:
                a, z = before[key], after[key]
                assert graph_ram_v2.array_witness_equal(a, z)
        rejected = False
        try:
            os.write(fd, b'forbidden')
        except PermissionError:
            rejected = True
        assert rejected and size == b['bytes']
    finally:
        os.close(fd)
    checked({k: b[k] for k in ['path', 'sha256']})
    os.replace(tmp, dest)
    record = dict(status='complete', registration=bind(REG), original=b,
        archive=dict(**bind(dest), bytes=dest.stat().st_size),
        files=[dict(original=b, member=None)], lossless_verified=True,
        decompressed_sha256=b['sha256'], decompressed_bytes=size,
        production_graph_validator=validator, sealed_write_rejected=True,
        bytes_saved=b['bytes']-dest.stat().st_size,
        reader='Execution-local inherited fits.graph_bytes sealed-RAM restoration; no physical graph copy required.',
        elapsed_seconds=time.monotonic()-started, completed_utc=now())
    immutable(ARCHIVE, record)
    original.unlink()


def run():
    r = registry(); record = read(ARCHIVE)
    assert record['status'] == 'complete' and record['lossless_verified']
    old_graph = fits.graph_bytes
    old_immutable = fits.immutable
    @contextmanager
    def graph(cell):
        assert cell['id'] == NAME
        fuzzy = read(checked(cell['fuzzy']))
        assert fuzzy['edges'] == {k: record['original'][k] for k in ['path', 'sha256']}
        with old_graph(dict(cell, edge_archive=bind(ARCHIVE))) as value:
            yield value
    def attributed(path, value):
        if Path(path) == SECONDARY/'fits'/NAME/'fit.json':
            value = dict(value, graph_storage_execution=dict(registration=bind(REG), archive=bind(ARCHIVE),
                         numerical_graph_bytes_unchanged=True, scientific_identity_unchanged=True))
        old_immutable(path, value)
    fits.graph_bytes = graph
    fits.immutable = attributed
    try:
        resume_fit_v2.run(str(checked(r['continuation'])))
    finally:
        fits.graph_bytes = old_graph
        fits.immutable = old_immutable


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
