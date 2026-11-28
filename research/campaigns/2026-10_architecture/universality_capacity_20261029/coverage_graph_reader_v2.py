"""Use the inherited single-file archive schema without altering graph bytes."""
from .common import *
from . import coverage_graph_storage as parent, fits
from .jobs import enqueue
from .scheduler_v3 import admission_lock
import sys

REG = ROOT/'registrations/operations-coverage-graph-reader-v2.json'
TRANSPORT = ROOT/'reports/coverage-graph-single-file-transport-v2.json'
NEW = parent.NEW+'-reader-v2'


def register():
    from basemap.graph_validation import validate_graph_content
    original = parent.registry()
    archived = read(parent.ARCHIVE)
    assert archived['status'] == 'complete' and archived['lossless_verified']
    # fits.graph_bytes distinguishes a multi-file `files` ledger from one
    # top-level archive. The storage ledger has a reporting-only `files` list;
    # pass an explicit single-file transport record to the unchanged reader.
    immutable(TRANSPORT, dict(status='complete', original=archived['original'],
        archive=archived['archive'], lossless_verified=True, storage_receipt=bind(parent.ARCHIVE)))
    science = read(checked(original['scientific_registration']))
    cell = next(c for c in science['cells'] if c['id'] == parent.NAME)
    with fits.graph_bytes(dict(cell, edge_archive=bind(TRANSPORT))) as (path, fuzzy, graph):
        assert sha(path) == fuzzy['edges']['sha256']
        validator = validate_graph_content(str(path), read(checked(fuzzy['manifest'])), require_manifest_sha=True)
    inputs = [__file__, *[b['path'] for b in original['sources']]]
    with admission_lock(ROOT):
        parent.inactive(parent.NEW)
        item = read(ROOT/'queue'/(parent.NEW+'.json'))
        old = read(checked(item['spec']))
        value = dict(original, experiment_id='UC-B2-coverage-graph-reader-v2', created_utc=now(),
            sources=[bind(p) for p in inputs], predecessor_registration=bind(parent.REG),
            transport=bind(TRANSPORT), archive_receipt=str(TRANSPORT),
            reader_qualification=dict(status='passed', original_fits_graph_bytes_full_sha_exact=True,
                                      production_graph_validator=validator),
            correction='Pre-execution review found a multi-file/single-file archive-ledger schema mismatch. The storage job and all byte/seal checks passed. Its unexecuted continuation is retired; this wrapper passes a qualified single-file transport record. No numerical recipe, identity or timeout changes.')
        immutable(REG, value)
        os.replace(ROOT/'queue'/(parent.NEW+'.json'), ROOT/'retired-queue'/(parent.NEW+'.json'))
        successor = dict(old, id=NEW, argv=[PYTHON, '-m', MODULE+'.coverage_graph_reader_v2', 'run'],
                         registration=bind(REG), experiment_id=value['experiment_id'],
                         source_bindings=[bind(p) for p in inputs])
        enqueue(successor, item['dependencies'])
        replaced = []
        for p in sorted((ROOT/'queue').glob('*.json')):
            child_item = read(p)
            if not any(v.get('path') == str(ROOT/'jobs'/parent.NEW/'receipt.json') for v in child_item['dependencies']):
                continue
            child = read(checked(child_item['spec'])); parent.inactive(child['id'])
            os.replace(p, ROOT/'retired-queue'/p.name)
            child_new = dict(child, id=child['id']+'-reader-v2')
            deps = [dict(v, path=str(ROOT/'jobs'/NEW/'receipt.json'))
                    if v.get('path') == str(ROOT/'jobs'/parent.NEW/'receipt.json') else v for v in child_item['dependencies']]
            enqueue(child_new, deps); replaced.append(dict(old=child['id'], new=child_new['id']))
        immutable(ROOT/'audits/coverage-graph-reader-v2-enrollment.json',
                  dict(status='complete', created_utc=now(), registration=bind(REG), successor=NEW,
                       dependencies_replaced=replaced, numerical_execution_of_replaced_reader=False))
    print(json.dumps(dict(registration=str(REG), successor=NEW), indent=2))


def run():
    r = read(REG)
    for b in r['sources']:
        checked(b)
    before = parent.REG, parent.ARCHIVE
    parent.REG, parent.ARCHIVE = REG, checked(r['transport'])
    try:
        parent.run()
    finally:
        parent.REG, parent.ARCHIVE = before


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
