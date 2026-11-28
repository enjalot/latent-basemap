"""R27: bounded plane search and native-chart fallback, fitted on references only."""
from .common import *
from . import plane_pursuit_core as core
from . import qualify_plane_pursuit as qualification
from . import reference_voxel_refit as voxel
from . import support_reference_transfer as matched
from .adaptive_reference_core import reference_prefix, pack_cell
from .stage_benchmarks import job
import copy
import multiprocessing as mp
import numpy as np
import sys
import time


MASTER = ROOT/'registrations/round27-plane-pursuit-v1.json'
BASE = ROOT/'data/plane-pursuit'
CASES = matched.CASES
PRIMARY = 'hybrid32'
METHODS = ['micro_source10','queryfermi_source10','querygeometry_source15_r1',
           'querylines8_s1','querylines8_s2','querymultistart_ff2_s2','querymultistart_ff4_s2']


def case(support, count):
    c = matched.paths(support,count); v = voxel.paths(support,count)
    tag = c['tag']+'-plane-pursuit'; folder = BASE/tag
    return dict(support=c['support'], count=c['n'], tag=tag, folder=folder, baseline=c, voxel=v,
        panel=c['panel'], role=c['role'], names={a:tag+'-'+a for a in core.ARMS},
        registration=folder/'registration.json', assembly=folder/'assembly.json',
        source_report=ROOT/'reports/plane-pursuit'/(tag+'-source.json'))


def validate():
    q = read(qualification.QUAL)
    assert q['status'] == 'passed' and q['core'] == bind(core.__file__)
    assert q['source'] == bind(qualification.__file__)
    for b in q['bound_sources']: assert bind(b['path']) == b
    voxel.validate()
    if MASTER.exists():
        r = read(MASTER)
        assert r['source'] == bind(Path(__file__)) and r['qualification'] == bind(qualification.QUAL)
        for b in r['bound_sources']: assert bind(b['path']) == b


def prepare(support,count):
    validate(); c = case(support,count); b = c['baseline']; v = c['voxel']
    fits = dict(native=ROOT/'fits'/b['cold']/'fit.json',
        voxel=ROOT/'fits'/v['names']['voxel3d']/'fit.json', pca=ROOT/'fits'/v['names']['pca2d']/'fit.json')
    f = {k:read(p) for k,p in fits.items()}
    assert all(x['reference_count'] == c['count'] and not x['query_interactions'] for x in f.values())
    for key in ['voxel','pca']:
        assert f[key]['baseline_2d_fit'] == bind(fits['native'])
        np.testing.assert_array_equal(np.load(f[key]['query_source15']['path']),np.load(f['native']['query_source15']['path']))
    p = read(b['partition']); g = read(b['graph'])
    assert g['partition'] == bind(b['partition']) and len(g['files']) == 512
    assert f['native']['partition'] == bind(b['partition'])
    assert read(f['native']['registration']['path'])['graph'] == bind(b['graph'])
    for fit in f.values():
        for key in ['coordinates','local','query_source15','partition']:
            assert bind(fit[key]['path']) == fit[key]
    immutable(c['registration'],dict(status='registered',master=bind(MASTER),qualification=bind(qualification.QUAL),
        fits={k:bind(v) for k,v in fits.items()}, partition=bind(b['partition']), graph=bind(b['graph']),
        names=c['names'], query_methods=METHODS, source_support_rows=c['support']*1000000,
        reference_count=c['count'], reference_panel=c['panel'], source=bind(Path(__file__)), registered_utc=now()))


def worker(args):
    rp, owner = args; reg = read(rp); start = time.monotonic()
    f = {k:read(b['path']) for k,b in reg['fits'].items()}
    p = read(reg['partition']['path']); g = read(reg['graph']['path']); b = g['files'][owner]
    assert bind(b['path']) == b
    with np.load(b['path']) as data:
        rows, indices = reference_prefix(data['rows'],data['indices'],reg['reference_count'])
    def values(fit, key): return np.asarray(np.load(fit[key]['path'],mmap_mode='r')[rows])
    points = values(f['voxel'],'local'); local = values(f['native'],'local'); world = values(f['native'],'coordinates')
    lower,upper = [np.load(p[k]['path'])[owner] for k in ['lower','upper']]
    pca,_ = core.pca_plane(points)
    np.testing.assert_array_equal(pca, values(f['pca'],'local'))
    np.testing.assert_array_equal(pack_cell(pca,lower,upper),values(f['pca'],'coordinates'))
    selected, detail = core.search(points,local,world,indices[:,1:16],lower,upper)
    detail.update(owner=owner,elapsed_seconds=time.monotonic()-start)
    return rows, {a:selected[a]['local'] for a in core.ARMS}, detail


def chunk(support,count,index):
    validate(); c = case(support,count); index = int(index); assert 0 <= index < 64
    start = time.monotonic(); tasks = [(str(c['registration']),k) for k in range(index*8,(index+1)*8)]
    with mp.get_context('spawn').Pool(4) as pool: results = list(pool.imap(worker,tasks,chunksize=1))
    arrays = dict(rows=np.concatenate([v[0] for v in results]))
    arrays.update({a:np.concatenate([v[1][a] for v in results]) for a in core.ARMS})
    folder = c['folder']/'chunks'; folder.mkdir(exist_ok=True)
    out = folder/f'{index:03d}.npz'; np.savez(out,**arrays)
    immutable(out.with_suffix('.json'),dict(status='complete',index=index,registration=bind(c['registration']),
        arrays=bind(out),records=[v[2] for v in results],worker_seconds=sum(v[2]['elapsed_seconds'] for v in results),
        elapsed_seconds=time.monotonic()-start,source=bind(Path(__file__)),completed_utc=now()))
    print('R27 plane chunk',c['tag'],index,time.monotonic()-start,flush=True)


def assemble(support,count):
    from experiments.openalex_windows_20261024.train import pack
    from experiments.openalex_windows_20261024.scale_geometry import Rectangles
    validate(); start = time.monotonic(); c = case(support,count); reg = read(c['registration']); n = c['count']
    p = read(reg['partition']['path']); baseline = read(reg['fits']['native']['path'])
    owner = np.load(p['owner']['path']); locals = {a:np.empty((n,2),np.float32) for a in core.ARMS}
    seen = np.zeros(n,bool); records = []; receipts = []; worker_seconds = 0.
    for index in range(64):
        rp = c['folder']/'chunks'/f'{index:03d}.json'; r = read(rp)
        assert r['status'] == 'complete' and r['index'] == index and r['registration'] == bind(c['registration'])
        assert bind(r['arrays']['path']) == r['arrays']
        with np.load(r['arrays']['path']) as data:
            rows = data['rows']; assert not seen[rows].any() and len(np.unique(rows)) == len(rows)
            for a in core.ARMS: locals[a][rows] = data[a]
            seen[rows] = True
        records += r['records']; receipts.append(bind(rp)); worker_seconds += r['worker_seconds']
    assert seen.all() and sorted(r['owner'] for r in records) == list(range(512))
    prior_source = read(c['voxel']['source_report']); prior = {r['owner']:r for r in prior_source['records']}
    for r in records:
        assert abs(r['native_score_sum']-prior[r['owner']]['source_recall_sums']['baseline']) < 1e-10
        assert abs(r['candidate_score_sums'][0]-prior[r['owner']]['source_recall_sums']['pca2d']) < 1e-10
    native_sum = sum(r['native_score_sum'] for r in records)
    sums = {a:sum(r['native_score_sum'] if r['choices'][a] < 0 else r['candidate_score_sums'][r['choices'][a]] for r in records) for a in core.ARMS}
    source_arms = [dict(arm=a,mean_source_recall=sums[a]/n,full_population_gain=(sums[a]-native_sum)/n,
        source_gate_passed=(sums[a]-native_sum)/n >= read(MASTER)['source_gate'],
        owners_using_projection=sum(r['choices'][a]>=0 for r in records),
        references_using_projection=sum(r['population'] for r in records if r['choices'][a]>=0)) for a in core.ARMS]
    fits = {}; geometry = Rectangles(p)
    for arm in core.ARMS:
        name = c['names'][arm]; folder = ROOT/'fits'/name; folder.mkdir()
        local = locals[arm]; world,transforms = pack(local,p,owner[:n])
        np.testing.assert_array_equal(geometry.route(world)[0][:,1],owner[:n])
        audit = geometry.audit(np.load(baseline['coordinates']['path'],mmap_mode='r'),world)
        assert audit['finite'] and audit['ownership_violations'] == audit['outside_original_bounds'] == 0
        wp,lp = folder/'coordinates.f64.npy',folder/'local.f32.npy'; np.save(wp,world);np.save(lp,local)
        fit = copy.deepcopy(baseline)
        fit.update(name=name,arm=arm,coordinates=bind(wp),local=bind(lp),transforms=transforms,containment=audit,
            partition=reg['partition'],source_graph=reg['graph'],registration=bind(c['registration']),
            dimension=2,reference_fit_dimensions=[3] if arm=='plane32' else [2,3],
            native_reference_fit=reg['fits']['native'],three_dimensional_reference_fit=reg['fits']['voxel'],
            pca_control_fit=reg['fits']['pca'],shared_reference_fit_id=c['voxel']['tag'],
            mode='Reference-only finite projection search; native 2D fallback for hybrid arms.',
            source_objective='Full owner source15 recall after final packing; no query data in selection.',
            plane_candidates=32 if arm!='hybrid8' else 8,query_methods=METHODS,
            query_interactions=False,query_rows_in_affinities=0,query_rows_in_repulsion=0,
            worker_seconds=worker_seconds,chunk_receipts=receipts,qualification=bind(qualification.QUAL),master=bind(MASTER),
            elapsed_seconds=time.monotonic()-start,elapsed_scope='Shared assembly only; plane-search costs are in chunk receipts; upstream native and 3D fitting are reused.',
            source=bind(Path(__file__)),completed_utc=now())
        fp = folder/'fit.json';immutable(fp,fit);fits[arm]=bind(fp)
    immutable(c['assembly'],dict(status='complete',registration=bind(c['registration']),fits=fits,
        reference_count=n,source_support_rows=c['support']*1000000,completed_utc=now()))
    immutable(c['source_report'],dict(status='complete',registration=bind(MASTER),case_registration=bind(c['registration']),
        source_support_rows=c['support']*1000000,reference_count=n,reference_panel=c['panel'],fits=fits,
        native_mean_source_recall=native_sum/n,arms=source_arms,records=records,
        primary_source_gate_passed=next(a['source_gate_passed'] for a in source_arms if a['arm']==PRIMARY),
        native_and_pca_full_population_source_sums_replayed=True,query_coordinates_read=False,query_truth_read=False,
        source=bind(Path(__file__)),completed_utc=now()))
    print('R27 source screen',source_arms,flush=True)


def stage_case(support,count):
    validate(); c = case(support,count); v = c['voxel']
    if (c['support'],c['count']) != CASES[0]:
        transfer = ROOT/'reports/plane-pursuit/transfer-admitted.json'
        assert read(transfer)['transfer_admitted'] and read(transfer)['source_registration'] == bind(MASTER)
    job(c['tag']+'-prepare',[PYTHON,'-m',MODULE+'.plane_pursuit','prepare',support,count],
        seconds=180,threads=1,memory=2,disk=.01,outputs=[c['registration']],
        dependencies=[MASTER,qualification.QUAL,v['assembly'],v['source_report']],priority=34)
    outputs = []
    for index in range(64):
        out = c['folder']/'chunks'/f'{index:03d}.json';outputs.append(out)
        job(c['tag']+f'-chunk-{index:03d}',[PYTHON,'-m',MODULE+'.plane_pursuit','chunk',support,count,index],
            fit=True,seconds=600 if c['count']==1000000 else 1200,threads=4,memory=3,disk=.01,
            outputs=[out],dependencies=[c['registration'],MASTER,qualification.QUAL],priority=54)
    job(c['tag']+'-assemble',[PYTHON,'-m',MODULE+'.plane_pursuit','assemble',support,count],
        seconds=300,threads=2,memory=4,disk=.4,outputs=[c['assembly'],c['source_report']],dependencies=outputs,priority=35)


def stage():
    validate()
    immutable(MASTER,dict(status='registered',round=27,source=bind(Path(__file__)),core=bind(core.__file__),
        qualification=bind(qualification.QUAL),bound_sources=[bind(Path(__file__).with_name(n+'.py')) for n in
            ['reference_voxel_refit','support_reference_transfer','adaptive_reference_core']],
        initial_case=list(CASES[0]),conditional_cases=CASES[1:],arms=core.ARMS,primary_arm=PRIMARY,
        predecessor_evidence=[bind(ROOT/'reports/reference-voxel-evaluation/transfer-admitted.json'),
            bind(ROOT/'reports/query-voxel-search/transfer-admitted.json')],
        hypothesis='PCA selects variance rather than neighbor preservation. A bounded source-only projection index may keep useful 3D structure in a 2D tile; a native-chart fallback may avoid projecting owners that do not benefit.',
        candidates='32 per owner: original PCA plane; the other two principal planes; 29 equally spaced hemisphere heights with golden-angle azimuth, in the PCA frame. Fixed order. First eight form the smaller nested budget. No direction is chosen using query results.',
        procedure='Reuse the native 2D and R25 3D fits. Score each FP32 planar projection after unchanged isotropic packing against the full original-owner reference source15 graph. plane32 always selects the best plane. hybrid8 and hybrid32 select it only for strictly higher reference recall than the native 2D map. Exact ties prefer native, then the earliest plane.',
        source_gate=.001,source_admission='Only hybrid32 reaching +0.1 pp full-population source recall versus native 2D admits all three candidate maps to query evaluation. All source outcomes and PCA/native controls remain reported.',
        query_methods=METHODS,primary_query_method=METHODS[-1],
        query_policy='Use the unchanged 2D source-residual, Fermi, centroid, two-sweep line and corrected two/four-start placement pipeline. Native/PCA controls receive the same final pipeline. Queries are excluded from all plane/fallback selection.',
        query_gates=read(voxel.MASTER)['query_gates'],
        transfer='Only hybrid32 passing all six global guards and tile B15 versus matched native2D four-start commits all three outputs and native/PCA controls to actual 2M/4M support by 1M heldout/4M projection reference cells. Reuse the frozen R25 reference-fit recipe, without reopening R25/R26 gates or selecting on a new source proxy. No 8M extension.',
        metrics='Global and owner retrieval/FFR, loading, coverage, inverse recall budgets, paired density, pool sensitivity, shape, corrected tissue, broad geometry, source-region agreement, cohorts and incremental search costs. Upstream fit costs count once.',
        scaling='Compare support only within identical reference populations and query rules. The heldout and projection populations do not form a reference-count exponent. Eight/32-plane exposure is a nested finite-search budget, not a universal compute law.',
        related_literature=dict(title='A Projection Pursuit Algorithm for Exploratory Data Analysis',authors='Friedman and Tukey',
            source='https://www.slac.stanford.edu/pubs/slacpubs/1250/slac-pub-1312.pdf',
            adaptation='Borrow choosing projection directions by an explicit data-dependent index. Here the index is reference source15 recall and the search is a fixed finite set; the original smooth index, optimizer and statistical claims are not implemented.'),
        resources=dict(chunks_per_case=64,owners_per_chunk=8,workers=4,memory_gib=3,seconds_1m=600,seconds_4m=1200,
            all_campaign_caps_and_fit_cutoff_unchanged=True),protected_roles_opened=False,registered_utc=now()))
    stage_case(2,1000000)
    print('R27 registered; initial 1M plane pursuit source screen queued.',flush=True)


if __name__ == '__main__':
    {'stage':stage,'stage_case':stage_case,'prepare':prepare,'chunk':chunk,'assemble':assemble}[sys.argv[1]](*sys.argv[2:])
