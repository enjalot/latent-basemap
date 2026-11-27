"""Bindings and resource dependencies for the prospectively registered full3D test."""
import os
import time
from hierarchy_common import H, C, ROOT, read, write, now, sha, checked, guard

PROTOCOL = H/'openalex-full3d-replication-intent-v1.json'
PROTOCOL_SHA = '0563f087d75494823d062218a948b52aa4cf18ba73d88ca40ba43214308b3989'
GRAPHS = H/'openalex-full3d-graphs-v1'
FITS = H/'openalex-full3d-fits-v1'
SEARCH = H/'openalex-full3d-search-v2'
INSERT = H/'openalex-full3d-insert-v2'
SCORES = H/'openalex-full3d-scores-v2'
PILOT_WINDOWS = list(range(0, 128, 16))


def check(): guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def wait(folder, success=True):
    while not (folder/'terminal.json').exists(): check(); time.sleep(5)
    record = read(folder/'terminal.json')
    if success:
        assert record['status'] == 'complete', (str(folder), record)
        checked(folder/'summary.json', record['summary_sha256'])
    return record


def begin(out, stage):
    checked(PROTOCOL, PROTOCOL_SHA)
    plan = read(H/f'openalex-full3d-{stage}-intent-v2.json')
    write(out/'contract.json', plan)
    assert plan['input_sha256'][str(PROTOCOL)] == PROTOCOL_SHA
    for path, digest in plan['input_sha256'].items(): check(); checked(path, digest)
    return plan


def verified(folder):
    record = read(folder/'complete.json')
    for name, digest in record['files'].items(): check(); checked(folder/name, digest)
    return record


def reuse(old, target):
    record = verified(old); target.mkdir()
    for name in [*record['files'], 'complete.json']: os.link(old/name, target/name)
    assert sha(old/'complete.json') == sha(target/'complete.json')
    return record
