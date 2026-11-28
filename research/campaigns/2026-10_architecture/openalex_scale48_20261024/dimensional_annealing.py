"""R28: extra-dose controls and staged 3D-to-2D contraction inside fixed owners."""
from .common import *
from . import dimensional_annealing_core as core
from . import qualify_dimensional_annealing as qualification
from . import reference_voxel_refit as voxel
from . import support_reference_transfer as matched
from .adaptive_reference_core import reference_prefix, pack_cell
from .stage_benchmarks import job
import copy
import multiprocessing as mp
import numpy as np
import sys
import time


MASTER = ROOT/'registrations/round28-dimensional-annealing-v1.json'
BASE = ROOT/'data/dimensional-annealing'
CASES = matched.CASES
PRIMARY = 'anneal250'
METHODS = ['micro_source10','queryfermi_source10','querygeometry_source15_r1',
           'querylines8_s1','querylines8_s2','querymultistart_ff2_s2','querymultistart_ff4_s2']


def case(support, count):
    c = matched.paths(support,count); v = voxel.paths(support,count)
    tag = c['tag']+'-dimensional-annealing'; folder = BASE/tag
    return dict(support=c['support'], count=c['n'], tag=tag, folder=folder, baseline=c, voxel=v,
        panel=c['panel'], role=c['role'], names={a:tag+'-'+a for a in core.ARMS},
        registration=folder/'registration.json', assembly=folder/'assembly.json',
        source_report=ROOT/'reports/dimensional-annealing'/(tag+'-source.json'))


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
    from threadpoolctl import threadpool_limits
    rp, owner = args; reg = read(rp); start = time.monotonic()
    f = {k:read(b['path']) for k,b in reg['fits'].items()}
    p = read(reg['partition']['path']); g = read(reg['graph']['path']); b = g['files'][owner]
    assert bind(b['path']) == b
    with np.load(b['path']) as data:
        rows, indices = reference_prefix(data['rows'],data['indices'],reg['reference_count'])
    def values(fit, key): return np.asarray(np.load(fit[key]['path'],mmap_mode='r')[rows])
    points=values(f['voxel'],'local');native=values(f['native'],'local');world=values(f['native'],'coordinates')
    pca=values(f['pca'],'local');component=f['pca']['pca_components']
    assert bind(component['path'])==component
    metadata=read(component['path'])['components'][owner];assert metadata['owner']==owner and metadata['population']==len(rows)
    lower,upper=[np.load(p[k]['path'])[owner] for k in ['lower','upper']]
    np.testing.assert_array_equal(pack_cell(native,lower,upper),world)
    np.testing.assert_array_equal(pack_cell(pca,lower,upper),values(f['pca'],'coordinates'))
    from .adaptive_reference_core import recall
    with threadpool_limits(limits=1):
        rotated=core.frame(points,pca,metadata)
        outputs,detail=core.run(native,rotated,indices[:,:16],42+owner)
        scores={a:float(recall(pack_cell(v,lower,upper),indices[:,1:16]).sum()) for a,v in outputs.items()}
        native_sum=float(recall(world,indices[:,1:16]).sum())
        pca_sum=float(recall(pack_cell(pca,lower,upper),indices[:,1:16]).sum())
    detail.update(owner=owner,population=len(rows),native_score_sum=native_sum,initial_pca_score_sum=pca_sum,
        final_score_sums=scores,reference_only_optimization=True,elapsed_seconds=time.monotonic()-start)
    return rows,outputs,detail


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
    print('R28 annealing chunk',c['tag'],index,time.monotonic()-start,flush=True)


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
        assert abs(r['initial_pca_score_sum']-prior[r['owner']]['source_recall_sums']['pca2d']) < 1e-10
    native_sum = sum(r['native_score_sum'] for r in records)
    sums={a:sum(r['final_score_sums'][a] for r in records) for a in core.ARMS}
    threshold=read(MASTER)['source_gate'];control=max(native_sum,sums['native250'])
    source_arms=[dict(arm=a,mean_source_recall=sums[a]/n,full_population_gain=(sums[a]-native_sum)/n,
        gain_vs_extra_dose=(sums[a]-sums['native250'])/n,
        source_gate_passed=a!='native250' and (sums[a]-control)/n>=threshold) for a in core.ARMS]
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
            dimension=2,reference_fit_dimensions=[2] if arm=='native250' else [3,2],
            native_reference_fit=reg['fits']['native'],three_dimensional_reference_fit=reg['fits']['voxel'],
            pca_control_fit=reg['fits']['pca'],shared_reference_fit_id=c['voxel']['tag'],
            mode='Reference-only 250 extra updates: native 2D, abrupt PCA, or blockwise height contraction.',
            source_objective='Original full-owner source15 recall after final packing; queries excluded from optimization.',
            additional_tsne_updates=250,tsne_updates=1250,optimizer_reset_interval=50,query_methods=METHODS,
            query_interactions=False,query_rows_in_affinities=0,query_rows_in_repulsion=0,
            worker_seconds=worker_seconds,chunk_receipts=receipts,qualification=bind(qualification.QUAL),master=bind(MASTER),
            elapsed_seconds=time.monotonic()-start,elapsed_scope='Shared assembly only; extra optimization is in chunk receipts; native and 3D initial fits are reused.',
            source=bind(Path(__file__)),completed_utc=now())
        fp = folder/'fit.json';immutable(fp,fit);fits[arm]=bind(fp)
    immutable(c['assembly'],dict(status='complete',registration=bind(c['registration']),fits=fits,
        reference_count=n,source_support_rows=c['support']*1000000,completed_utc=now()))
    immutable(c['source_report'],dict(status='complete',registration=bind(MASTER),case_registration=bind(c['registration']),
        source_support_rows=c['support']*1000000,reference_count=n,reference_panel=c['panel'],fits=fits,
        native_mean_source_recall=native_sum/n,arms=source_arms,records=records,
        primary_source_gate_passed=any(a['source_gate_passed'] for a in source_arms),source_gate_compares_both_native_controls=True,
        native_and_pca_full_population_source_sums_replayed=True,query_coordinates_read=False,query_truth_read=False,
        source=bind(Path(__file__)),completed_utc=now()))
    print('R28 source screen',source_arms,flush=True)


def stage_case(support,count):
    validate(); c = case(support,count); v = c['voxel']
    if (c['support'],c['count']) != CASES[0]:
        transfer = ROOT/'reports/dimensional-annealing/transfer-admitted.json'
        assert read(transfer)['transfer_admitted'] and read(transfer)['source_registration'] == bind(MASTER)
    job(c['tag']+'-prepare',[PYTHON,'-m',MODULE+'.dimensional_annealing','prepare',support,count],
        seconds=180,threads=1,memory=2,disk=.01,outputs=[c['registration']],
        dependencies=[MASTER,qualification.QUAL,v['assembly'],v['source_report']],priority=34)
    outputs = []
    for index in range(64):
        out = c['folder']/'chunks'/f'{index:03d}.json';outputs.append(out)
        job(c['tag']+f'-chunk-{index:03d}',[voxel.TSNE_PY,'-m',MODULE+'.dimensional_annealing','chunk',support,count,index],
            fit=True,seconds=600 if c['count']==1000000 else 1200,threads=4,memory=3,disk=.01,
            outputs=[out],dependencies=[c['registration'],MASTER,qualification.QUAL],priority=54)
    job(c['tag']+'-assemble',[PYTHON,'-m',MODULE+'.dimensional_annealing','assemble',support,count],
        seconds=300,threads=2,memory=4,disk=.4,outputs=[c['assembly'],c['source_report']],dependencies=outputs,priority=35)


def stage():
    validate()
    immutable(MASTER,dict(status='registered',round=28,source=bind(Path(__file__)),core=bind(core.__file__),
        qualification=bind(qualification.QUAL),bound_sources=[bind(Path(__file__).with_name(n+'.py')) for n in
            ['reference_voxel_refit','support_reference_transfer','adaptive_reference_core']],
        initial_case=list(CASES[0]),conditional_cases=CASES[1:],arms=core.ARMS,candidate_arms=['abrupt250','anneal250'],
        predecessor_evidence=[bind(ROOT/'reports/plane-pursuit/transfer-admitted.json')],
        hypothesis='Fixed projection loses the 3D neighborhood gain. Relaxing a 3D reference chart while contracting its third axis may reach a better 2D basin than an abrupt projection or additional native-2D optimization.',
        procedure='Reuse saved native2D and voxel3D reference coordinates and the fixed saved PCA frame. All arms have five 50-update blocks, each with a fresh optimizer. Native250 stays 2D. Abrupt250 starts from saved PCA2D. Anneal250 has four 3D blocks, with centered third-axis RMS capped before and after each block at 1,.75,.5,.25 times its initial RMS, then a final 2D block after dropping the third axis. All use unchanged source15 symmetric affinities, dof .7, BH theta .5, exaggeration 1, momentum .8, and seed 42+owner. Final FP32 local coordinates use unchanged packing into original 2D tiles.',
        compute_control='Every arm receives 250 additional updates with the same optimizer resets. This matches iteration exposure, not FLOPs, time or total upstream fit cost; 3D and 2D kernels and initial fits differ.',
        source_gate=.001,
        source_admission='Either abrupt250 or anneal250 must gain at least .1 pp full-population reference source recall over both the original native map and native250. If either passes, all three new maps and native receive identical independent-query pipelines; no source-based per-owner mixture or candidate suppression.',
        query_methods=METHODS,primary_query_method=METHODS[-1],query_gates=read(voxel.MASTER)['query_gates'],
        query_policy='Score both candidates versus original native and native250 with the same four-start rule. A candidate must pass unchanged B15 mean/lower-bound, five other global-budget lower-bound and tile-B15 guards against both controls. Keep the abrupt-versus-anneal contrast, all original predictors, density and tails. Either candidate passing admits the complete three-arm roster to the other three support/reference cells; no new source filter, no 8M transfer.',
        query_uncertainty='Two prespecified candidate comparisons on reused public development queries. Pointwise identity-family intervals do not adjust for multiplicity, adaptive search or fit-seed variation.',
        transfer='A successful new method can authorize the identical R25 reference-fit recipe in the remaining matched cases without changing closed R25/R26/R27 gates. Retain all source and query outcomes and equal-dose controls.',
        metrics='All six global/tile recall and FFR budgets, loading/coverage, inverse budgets, paired density, shape, corrected tissue, broad geometry, source-region agreement, cohorts and incremental fitting/query costs.',
        scaling='Actual 2M/4M support is compared within identical reference populations and query rules. Heldout1M and projection4M are different populations. Paired support doubling effects do not establish a universal law.',
        related_literature=[dict(title='Multidimensional hyperspin machine',source='https://www.nature.com/articles/s41467-022-34847-9'),dict(title='Soft vector spins with dimensional annealing for combinatorial optimization',source='https://arxiv.org/html/2604.01003v1')],
        literature_adaptation='Borrow gradual reduction of auxiliary degrees of freedom. These papers optimize spin energies; our blockwise height constraint uses the existing map objective and does not reproduce their dynamics or inherit their guarantees.',
        resources=dict(chunks_per_case=64,owners_per_chunk=8,workers=4,memory_gib=3,seconds_1m=600,seconds_4m=1200,all_campaign_caps_and_fit_cutoff_unchanged=True),
        protected_roles_opened=False,registered_utc=now()))
    stage_case(2,1000000)
    print('R28 registered; controlled initial 1M dimensional-annealing source screen queued.',flush=True)


if __name__ == '__main__':
    {'stage':stage,'stage_case':stage_case,'prepare':prepare,'chunk':chunk,'assemble':assemble}[sys.argv[1]](*sys.argv[2:])
