"""Fixed roles and source truth for the prospectively registered MONET followups."""
import os
import time
from pathlib import Path
import numpy as np
from hierarchy_common import H, read, write, now, sha, checked, guard
from monet_zoom_scores import bound_record
from monet_scale_scores import remap_truth
from monet_pinned_core import align

S = Path('/data/latent-basemap/sandbox')
OLD = H/'monet-scale-scores1m-v1'
FIT = H/'monet-scale-fits1m-v1'
GRAPH = H/'monet-scale-graphs1m-v1'
WINDOWS = [0, 4, 8, 12]
PANELS = ['regional1m', 'global']


def check(): guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def admitted(out, intent):
    plan = read(H/intent); write(out/'contract.json', plan)
    while not (H/'openalex-3d-audit-v2/pilot-audit.json').exists(): check(); time.sleep(5)
    assert read(H/'openalex-3d-audit-v2/pilot-audit.json')['all_gates_reproduced']
    for folder in ['monet-scale-score1m-audit-v1', 'monet-halo-score-audit-v2', 'report-figures-monet-v2']:
        terminal = read(H/folder/'terminal.json'); assert terminal['status'] == 'complete'
        checked(H/folder/'summary.json', terminal['summary_sha256'])
    for path, digest in plan['input_sha256'].items(): check(); checked(path, digest)
    from monet_fit_canary import VENDOR
    for name, digest in read(VENDOR/'manifest.json').items(): checked(VENDOR/name, digest)
    return plan


def data(d, w):
    key = f'{d}d-w{w:02d}'; graph = GRAPH/key; gr = bound_record(graph)
    fit = FIT/key; fr = bound_record(fit); old = OLD/key; sr = bound_record(old)
    assert gr['training_admitted'] and gr['graph_gate_passed']
    checked(graph/'complete.json', fr['graph_receipt_sha256'])
    roles = H/'monet-regional-roles-v1'/key; rr = read(roles/'roles.json')
    for n, digest in rr['files'].items(): checked(roles/n, digest)
    ids = {'1m': np.load(graph/'reference-fullpos.u32.npy'),
           '200k': np.load(H/'monet-scale-graphs200k-v1'/key/'reference-fullpos.u32.npy'),
           '48k': np.load(roles/'reference-fullpos.u32.npy')}
    qids = np.load(graph/'development-fullpos.u32.npy')
    np.testing.assert_array_equal(qids, np.load(roles/'development-fullpos.u32.npy'))
    name = 'monet-clip-fullcorpus-proj-4m-20260905' if d == 2 else 'monet-clip-fullcorpus-proj-4m-3d-20260905'
    from monet_roles import header
    expected = next(row for row in read(H/'monet-regional-roles-v1/summary.json')['map_headers'] if row['path'] == str(S/name/'coords.f32.npy'))
    assert header(S/name/'coords.f32.npy') == expected
    mm = np.load(S/name/'coords.f32.npy', mmap_mode='r')
    native = {pop: mm[rows].astype(np.float64) for pop, rows in ids.items()}
    nq = mm[qids].astype(np.float64); del mm
    center = native['48k'].mean(0); scale = 10/abs(native['48k']-center).max()
    np.testing.assert_array_equal(center, sr['common_canonical_center']); assert scale == sr['common_canonical_scale']
    base = ((nq-center)*scale).astype(np.float32)
    np.testing.assert_array_equal(base, np.load(old/'native1m-capped-queries.npy'))
    local = np.load(old/'global-development-local.u32.npy'); assert len(local) == 16
    globalroot = H/'monet-global-coverage-v1'; specs = read(globalroot/'query-roles.json')
    select = np.array([i for i, item in enumerate(specs) if item['dimension'] == d and item['window'] == w], int)
    np.testing.assert_array_equal(local, [specs[i]['development_local_row'] for i in select])
    np.testing.assert_array_equal(qids[local], np.load(globalroot/'query-fullpos.u32.npy')[select])
    offset = np.load(graph/'truth-indptr.u32.npy'); truth = np.load(graph/'truth-indices.u32.npy'); mass = np.load(graph/'truth-weights.f64.npy')
    ga = [np.load(globalroot/n) for n in ['truth-indices.u32.npy', 'truth-weights.f64.npy', 'truth-indptr.u32.npy']]
    source = {panel: {} for panel in PANELS}; coverage = {}
    for pop, rows in ids.items():
        source['regional1m'][pop], _ = remap_truth(rows, ids['1m'][truth], mass, offset, np.arange(128))
        source['global'][pop], coverage[pop] = remap_truth(rows, *ga, select)
        np.testing.assert_array_equal(coverage[pop], np.load(old/f'{pop}-global-source-coverage.f64.npy'))
    return dict(key=key, graph=graph, fit=fit, old=old, fr=fr, sr=sr, ids=ids, qids=qids,
                native=native, center=center, scale=scale, base=base, local=local, source=source, coverage=coverage)


def case_reference(ctx, case):
    key = ctx['key']; pop = '200k' if case in ['native200k', 'flat200k', 'whole200k'] else '48k' if case in ['native48k', 'oldflat200', 'oldwhole100'] else '1m'
    native = (ctx['native'][pop]-ctx['center'])*ctx['scale']
    if case.startswith('native'): return native, native, pop
    if case == 'oldflat200':
        p = H/'monet-parent-fits-v1'/key; r = bound_record(p); raw = np.load(p/'flat200-local.f32.npy'); a = r['alignment']['flat200']; target = p/'flat200-aligned.f64.npy'
    elif case == 'oldwhole100':
        p = H/'monet-full-context-fits-v1'/key/'whole100'; r = bound_record(p); raw = np.load(p/'local.f32.npy'); a = r['alignment']; target = p/'aligned.f64.npy'
    elif case in ['flat200k', 'whole200k']:
        p = H/'monet-scale-fits200k-v1'/key; r = bound_record(p); name = 'flat200' if case == 'flat200k' else 'whole100'; raw = np.load(p/f'{name}-local.f32.npy'); a = r['cases'][name]['alignment']; target = p/f'{name}-aligned.f64.npy'
    else:
        p = ctx['fit']; raw = np.load(p/f'{case}-local.f32.npy'); a = ctx['fr']['cases'][case]['alignment']; target = p/f'{case}-aligned.f64.npy'
    aligned = align(raw, a); np.testing.assert_array_equal(aligned, np.load(target))
    return (aligned-ctx['center'])*ctx['scale'], native, pop
