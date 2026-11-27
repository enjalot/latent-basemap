"""Matched source-support transfer of the frozen reference-refitting recipe.

Preparation and bounded owner fits; all numerical fitting uses reference_core.
"""
from .common import *
from .stage_benchmarks import job
import copy
import multiprocessing as mp
import numpy as np
import sys
import subprocess
import tempfile
import time

REG = ROOT/'registrations/matched-support-reference-transfer-v1.json'
QUAL = ROOT/'reports/matched-support-reference-adapter-qualification-v1.json'
TSNE_PY = '/data/latent-basemap/sandbox/hier-relayout-20261017/env/bin/python'
METHODS = ['micro_source10', 'queryfermi_source10', 'querygeometry_source15_r1', 'querylines8_s1', 'querylines8_s2']
CASES = [(2, 1000000), (4, 1000000), (2, 4000000), (4, 4000000)]


def paths(support, count):
    support, count = int(support), int(count)
    assert (support, count) in CASES
    tag = f'support{support}m-reference{count//1000000}m-direct512'
    folder = ROOT/'data/support-reference-transfer'/tag
    teacher = f'support{support}m-N2-metis512-s42-cold1000-s42'
    role = 'ref_heldout' if count == 1000000 else 'proj_8m'
    panel = 'heldout-1000000' if count == 1000000 else 'projection-4000000'
    return dict(support=support, n=count, tag=tag, folder=folder, teacher=teacher,
                role=role, panel=panel, cold=tag+'-cold1000-s42',
                occupancy=tag+'-cold1000-fermi-u65536-s42',
                partition=folder/'partition/partition.json', graph=folder/'graph/complete.json',
                admission=folder/'cold-registration.json')


def topk(torch, scores, k):
    """Stable reference-ID order breaks exact cosine ties."""
    _, ix = scores.topk(k+1, dim=1, sorted=False)
    ix = ix.sort(dim=1, stable=True).values
    values = scores.gather(1, ix)
    ix = ix.gather(1, values.sort(dim=1, descending=True, stable=True).indices)
    values = scores.gather(1, ix)
    tied = values[:, k-1] == values[:, k]
    for row in torch.nonzero(tied).flatten().tolist():
        ix[row] = scores[row].sort(descending=True, stable=True).indices[:k+1]
    return ix[:, :k], int(tied.sum())


def leaf_graph(torch, reference_vectors, query_vectors, reference_positions, query_positions, device='cuda'):
    """Only references are endpoints or inputs to the reference-reference GEMM."""
    nr, nq = len(reference_vectors), len(query_vectors)
    assert nr > 91
    result = np.empty((nr+nq, 91), np.int32)
    result[:, 0] = np.arange(nr+nq)
    tx = torch.as_tensor(reference_vectors, device=device)
    ties = 0
    for first in range(0, nr, 512):
        last = min(first+512, nr)
        scores = tx[first:last]@tx.T
        scores[torch.arange(last-first, device=tx.device), torch.arange(first, last, device=tx.device)] = -torch.inf
        ix, count = topk(torch, scores, 90); ties += count
        result[reference_positions[first:last], 1:] = reference_positions[ix.cpu().numpy()]
    for first in range(0, nq, 512):
        last = min(first+512, nq)
        q = torch.as_tensor(query_vectors[first:last], device=tx.device)
        ix, count = topk(torch, q@tx.T, 90); ties += count
        result[query_positions[first:last], 1:] = reference_positions[ix.cpu().numpy()]
    assert np.isin(result[:, 1:], reference_positions).all()
    assert not (result[:, 1:] == np.arange(nr+nq)[:, None]).any()
    return result, ties


def qualify():
    from .reference_core import filter_references, query_anchors
    from threadpoolctl import threadpool_limits
    import torch
    # The queued qualification is CPU only; actual GPU builds repeat dense
    # stable-sort and FP64 distance witnesses on three real owners.
    assert not torch.cuda.is_initialized()
    rng = np.random.default_rng(71025)
    records = []
    with threadpool_limits(limits=1), tempfile.TemporaryDirectory(dir=ROOT/'data') as tmp:
        folder = Path(tmp); n = 256; nq = 8
        x = rng.normal(size=(n, 24)).astype(np.float32); x[:20] = x[20]
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        q = rng.normal(size=(nq, 24)).astype(np.float32); q /= np.linalg.norm(q, axis=1, keepdims=True)
        rows = rng.permutation(n+nq).astype(np.int32)
        rp, qp = np.flatnonzero(rows<n), np.flatnonzero(rows>=n)
        ix, ties = leaf_graph(torch, x, q, rp, qp, device='cpu')
        altered, _ = leaf_graph(torch, x, -q, rp, qp, device='cpu')
        np.testing.assert_array_equal(ix[rp], altered[rp])
        dense = (torch.from_numpy(x)@torch.from_numpy(x).T).numpy(); np.fill_diagonal(dense, -np.inf)
        np.testing.assert_array_equal(ix[rp, 1:], rp[np.argsort(-dense, axis=1, kind='stable')[:, :90]])
        denseq = (torch.from_numpy(q)@torch.from_numpy(x).T).numpy()
        np.testing.assert_array_equal(ix[qp, 1:], rp[np.argsort(-denseq, axis=1, kind='stable')[:, :90]])
        path = folder/'leaf0000.npz'; np.savez(path, rows=rows, indices=ix)
        kept, filtered = filter_references(rows, ix, n)
        queries, anchors = query_anchors(rows, ix, n)
        assert len(kept)==n and len(queries)==nq and (anchors<n).all()
        initial = folder/'initial.npy'; np.save(initial, rng.normal(size=(n+nq, 2)))
        subprocess.run([TSNE_PY,'-m',MODULE+'.support_reference_transfer','qualify_cold',str(folder)],check=True,cwd=REPO)
        assert read(folder/'cold-qualified.json')['status']=='passed'
        records.append(dict(reference_rows=n, query_rows=nq, ties=ties,
            altered_queries_leave_reference_graph_bitwise_unchanged=True,
            full_stable_sort_reference_and_query_rows=True,
            unchanged_task_seed_and_result_replay=True))
    immutable(QUAL, dict(status='passed', fixtures=records, source=bind(Path(__file__)),
        numerical_core=bind(Path(__file__).with_name('reference_core.py')),
        packing_core=bind(REPO/'experiments/openalex_windows_20261024/train.py'),
        excluded_query_endpoints=True, completed_utc=now()))


def qualify_cold(directory):
    from .reference_core import task
    folder=Path(directory)
    args=(str(folder/'leaf0000.npz'),str(folder/'initial.npy'),{},256,256,42,'cold1000')
    first=task(args); second=task(args)
    for a,b in zip(first[:4],second[:4]):np.testing.assert_array_equal(a,b)
    write(folder/'cold-qualified.json',dict(status='passed',unchanged_task_bitwise_replay=True))


def prepare(support, count):
    from .support_context import context
    from .public_source import Source
    c = paths(support, count); start = time.monotonic(); reg = read(REG)
    assert reg['source'] == bind(Path(__file__))
    manifest, fp, fit, p, geo, parent, base, tc, training_owner = context(c['teacher'])
    case = next(v for v in reg['cases'] if v['tag']==c['tag'])
    assert bind(fp)==case['teacher_fit'] and fit['training_rows']==c['support']*1000000
    source = Source('openalex-denseon'); roles = {}; placements = []; pieces = []
    for role, size in [(c['role'], c['n']), ('dev_queries', 4096)]:
        chunks = [(0, size)] if size<=1000000 else [(i, 1000000) for i in range(0, size, 1000000)]
        coords=[]
        for first, length in chunks:
            pp = ROOT/'placements'/c['teacher']/'micro_source10'/f'{role}.{first:08d}-{length}.json'
            pr = read(pp); assert pr['status']=='complete' and pr['fit']==bind(fp)
            assert pr['first']==first and pr['rows']==length and pr['role']==role
            assert pr['bitwise_independent_requests'] and not pr['query_interactions']
            b=pr['coordinates']; assert bind(b['path'])==b
            coords.append(np.load(b['path'], mmap_mode='r')); placements.append(bind(pp))
        values = np.concatenate(coords)
        expected = geo.route(np.load(parent['roles'][role]['path'], mmap_mode='r')[:size])[0]
        np.testing.assert_array_equal(geo.route(values)[0], expected)
        pieces.append(values)
        physical, ids, rowpath, idpath = source.arrays(role)
        roles[role] = dict(rows=bind(rowpath), ids=bind(idpath), count=size)
    initial = np.concatenate(pieces); owner = geo.route(initial)[0][:, 1].astype(np.int32)
    ids = np.r_[source.arrays(c['role'])[1][:c['n']], source.arrays('dev_queries')[1]].astype(np.int64)
    assert len(np.unique(ids))==len(ids)==c['n']+4096
    populations = np.bincount(owner[:c['n']], minlength=p['realized_leaves'])
    assert len(populations)==512 and populations.min()>128
    folder=c['partition'].parent; folder.mkdir(parents=True)
    arrays={}
    for key, value in [('owner', owner), ('initial', initial), ('ids', ids)]:
        path=folder/(key+'.npy'); np.save(path, value); arrays[key]=bind(path)
    write(c['partition'], dict(status='complete', name=c['tag'], dimension=2,
        method='reference_fixed_support_hierarchy', realized_leaves=512,
        point_count=c['n']+4096, reference_count=c['n'], source_support_rows=c['support']*1000000,
        original_partition=fit['partition'], original_teacher=bind(fp), geometry=p['geometry'],
        lower=p['lower'], upper=p['upper'], **arrays, initial_coordinates=placements,
        source_roles=roles, source_role_manifest=source.record['role_manifest'],
        panel=c['panel'], reference_role=c['role'], query_role='dev_queries', query_offset=c['n'],
        reference_selection=dict(role=c['role'], rule='ordered prefix', count=c['n']),
        occupancy_quantiles=np.quantile(populations, [0,.05,.5,.95,1]).tolist(),
        frozen_owners_replayed_bitwise=True, geometry_unchanged=True,
        mode='Reference-only fit; query rows are excluded requests.', protected_roles_opened=False,
        source=bind(Path(__file__)), registration=bind(REG),
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    source.close()
    print('MATCHED SUPPORT PARTITION', c['tag'], populations.min(), populations.max(), flush=True)


def graph(support, count):
    from experiments.openalex_windows_20261024.prepare import setup
    from .public_source import Source
    c=paths(support,count); start=time.monotonic(); p=read(c['partition']); qual=read(QUAL)
    assert qual['status']=='passed' and qual['source']==bind(Path(__file__))
    torch=setup(); source=Source('openalex-denseon'); n=c['n']
    owner=np.load(p['owner']['path']); ids=np.load(p['ids']['path'])
    for key in ['owner','ids','initial']: assert bind(p[key]['path'])==p[key]
    vectors=np.empty((n+4096,768),np.float32)
    for role,offset,size in [(c['role'],0,n),('dev_queries',n,4096)]:
        physical, sid, rowpath, idpath=source.arrays(role)
        assert p['source_roles'][role]==dict(rows=bind(rowpath),ids=bind(idpath),count=size)
        np.testing.assert_array_equal(sid[:size].astype(np.int64),ids[offset:offset+size])
        order=np.argsort(physical[:size],kind='stable')
        for a in range(0,size,32768):
            take=order[a:a+32768];vectors[offset+take]=source.vectors(role,take,normalize=True)
        witness=np.unique([0,size//2,size-1])
        np.testing.assert_array_equal(vectors[offset+witness],source.vectors(role,witness,normalize=True))
    source.close(); folder=c['graph'].parent; folder.mkdir(parents=True)
    files=[]; witnesses=[]; total=ties=0
    for cell in range(512):
        rows=np.flatnonzero(owner==cell);rows=rows[np.argsort(ids[rows],kind='stable')].astype(np.int32)
        refs=np.flatnonzero(rows<n); queries=np.flatnonzero(rows>=n)
        with torch.inference_mode():
            ix,tied=leaf_graph(torch,vectors[rows[refs]],vectors[rows[queries]],refs,queries)
            ties+=tied
            if cell in [0,256,511]:
                tx=torch.from_numpy(vectors[rows[refs]]).cuda()
                # Repeat the first full GEMM batch used above, then full sort.
                dense=tx[:min(512,len(tx))]@tx.T
                dense[torch.arange(len(dense),device='cuda'),torch.arange(len(dense),device='cuda')]=-torch.inf
                np.testing.assert_array_equal(ix[refs[:len(dense)],1:],refs[dense.sort(dim=1,descending=True,stable=True).indices[:,:90].cpu()])
                selected=rows[ix[refs[0],1:]]
                scalar=np.sum(vectors[selected].astype(np.float64)*vectors[rows[refs[0]]].astype(np.float64),axis=1)
                got=dense[0,torch.as_tensor(np.searchsorted(refs,ix[refs[0],1:]),device='cuda')].cpu().numpy()
                error=float(np.max(abs(scalar-got))); assert error<2e-6
                if len(queries):
                    q=torch.from_numpy(vectors[rows[queries[:512]]]).cuda()
                    sim=q@tx.T
                    np.testing.assert_array_equal(ix[queries[:512],1:],refs[sim.sort(dim=1,descending=True,stable=True).indices[:,:90].cpu()])
                witnesses.append(dict(owner=cell,full_stable_sort_reference_and_query=True,fp64_cosine_max_error=error))
        assert (rows[ix[refs,1:]]<n).all()
        path=folder/f'leaf{cell:04d}.npz';np.savez(path,rows=rows,indices=ix); files.append(bind(path));total+=len(rows)
        if cell%32==0:print('MATCHED SUPPORT GRAPH',c['tag'],cell,total,time.monotonic()-start,flush=True)
    assert total==n+4096
    write(c['graph'],dict(status='complete',partition=bind(c['partition']),files=files,rows=total,
        neighbors_excluding_self=90,reference_rows_have_zero_query_endpoints=True,
        query_rows_used_only_for_insertion=True,reference_gemm_excludes_all_query_vectors=True,
        metric='Exhaustive FP32 normalized cosine; TF32 off; stable canonical signed-source-ID ties; self column0 then90references.',
        tie_rows=ties,witnesses=witnesses,evaluation_truth_used=False,protected_roles_opened=False,
        source=bind(Path(__file__)),qualification=bind(QUAL),registration=bind(REG),
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def admit_cold(support,count):
    c=paths(support,count); g=read(c['graph']); assert g['status']=='complete'
    assert g['partition']==bind(c['partition'])
    immutable(c['admission'],dict(status='registered',arms=['cold1000'],partition=bind(c['partition']),
        graph=bind(c['graph']),reference_count=c['n'],source_support_rows=c['support']*1000000,
        seed=42,workers=4,names={'cold1000':c['cold']},query_methods=METHODS,
        bounded_owner_chunks=64,owners_per_chunk=8,unchanged_reference_core=True,
        qualification=bind(QUAL),parent_registration=bind(REG),source=bind(Path(__file__)),registered_utc=now()))


def cold_chunk(support,count,index):
    from .reference_core import task
    c=paths(support,count); index=int(index); assert 0<=index<64
    start=time.monotonic(); r=read(c['admission']);p=read(c['partition']);g=read(c['graph'])
    q=read(QUAL);assert q['source']==bind(Path(__file__)) and q['numerical_core']==bind(Path(__file__).with_name('reference_core.py'))
    for key in ['partition','graph']:assert bind(r[key]['path'])==r[key]
    original=read(p['original_teacher']['path']);assert bind(p['original_teacher']['path'])==p['original_teacher']
    op=read(original['partition']['path']);assert bind(original['partition']['path'])==original['partition']
    populations=np.bincount(np.load(op['owner']['path']));transforms={int(t['owner']):t for t in original['transforms']}
    tasks=[]
    for i in range(index*8,(index+1)*8):
        b=g['files'][i];assert bind(b['path'])==b and Path(b['path']).stem==f'leaf{i:04d}'
        tasks.append((b['path'],p['initial']['path'],transforms[i],int(populations[i]),c['n'],42+i,'cold1000'))
    results=[]
    with mp.get_context('spawn').Pool(4) as pool:
        for result in pool.imap(task,tasks,chunksize=1):results.append(result)
    folder=c['folder']/'cold-chunks';folder.mkdir(exist_ok=True)
    path=folder/f'{index:03d}.npz'
    arrays={k:np.concatenate([v[i] for v in results]) for k,i in [('rows',0),('local',1),('queries',2),('anchors',3)]}
    np.savez(path,**arrays)
    write(path.with_suffix('.json'),dict(status='complete',index=index,owners=list(range(index*8,(index+1)*8)),
        arrays=bind(path),registration=bind(c['admission']),worker_seconds=sum(v[4] for v in results),
        elapsed_seconds=time.monotonic()-start,source=bind(Path(__file__)),completed_utc=now()))


def assemble(support,count):
    from experiments.openalex_windows_20261024.train import pack
    from experiments.openalex_windows_20261024.scale_geometry import Rectangles
    c=paths(support,count);start=time.monotonic();p=read(c['partition']);n=c['n']
    local=np.empty((n,2),np.float32);anchors=np.empty((4096,15),np.int32)
    seen=np.zeros(n,bool);qseen=np.zeros(4096,bool);records=[];worker_seconds=0.
    for index in range(64):
        rp=c['folder']/'cold-chunks'/f'{index:03d}.json';r=read(rp)
        assert r['status']=='complete' and r['index']==index and r['registration']==bind(c['admission'])
        assert bind(r['arrays']['path'])==r['arrays']
        with np.load(r['arrays']['path']) as a:
            rows=a['rows'];queries=a['queries']-n
            assert ((rows>=0)&(rows<n)).all() and ((queries>=0)&(queries<4096)).all()
            assert len(np.unique(rows))==len(rows) and len(np.unique(queries))==len(queries)
            assert not seen[rows].any() and not qseen[queries].any()
            seen[rows]=True;qseen[queries]=True;local[rows]=a['local'];anchors[queries]=a['anchors']
        worker_seconds+=r['worker_seconds'];records.append(bind(rp))
    assert seen.all() and qseen.all()
    owner=np.load(p['owner']['path']);initial=np.load(p['initial']['path'],mmap_mode='r')
    world,transforms=pack(local,p,owner[:n]);audit=Rectangles(p).audit(initial[:n],world)
    assert audit['finite'] and audit['ownership_violations']==audit['outside_original_bounds']==0
    assert np.all(owner[anchors]==owner[n:,None])
    folder=ROOT/'fits'/c['cold'];folder.mkdir()
    bindings={}
    for key,filename,value in [('coordinates','coordinates.f64.npy',world),('local','local.f32.npy',local),('query_source15','query_source15.i32.npy',anchors)]:
        path=folder/filename;np.save(path,value);bindings[key]=bind(path)
    write(folder/'fit.json',dict(status='complete',name=c['cold'],partition=bind(c['partition']),**bindings,
        reference_count=n,reference_role=c['role'],query_count=4096,panel=c['panel'],fitted_rows=n,
        source_support_rows=c['support']*1000000,root_hierarchy_recipe='direct512METIS',
        query_interactions=False,all_evaluated_queries_fitted=False,query_rows_in_affinities=0,query_rows_in_repulsion=0,
        dimension=2,tsne_updates=1000,initialization=p['initial'],initial_query_rows_excluded=True,
        mode='Reference-only cold fit under matched actual-support hierarchy; independent queries.',
        transforms=transforms,containment=audit,worker_seconds=worker_seconds,
        elapsed_seconds=time.monotonic()-start,elapsed_scope='assembly only; owner-fit work and scheduler span are separate',
        chunk_receipts=records,qualification=bind(QUAL),registration=bind(c['admission']),
        arm='cold1000',seed=42,source=bind(Path(__file__)),core=bind(Path(__file__).with_name('reference_core.py')),completed_utc=now()))
    print('MATCHED SUPPORT COLD ASSEMBLED',c['tag'],worker_seconds,flush=True)


def stage():
    from .support_context import features
    from .scheduler_phase_v3 import validate
    cases=[]
    for support,count in CASES:
        c=paths(support,count); fp=ROOT/'fits'/c['teacher']/'fit.json'; f=read(fp)
        assert f['training_rows']==support*1000000 and not f['query_interactions']
        assert not (ROOT/'fits'/c['cold']).exists()
        cases.append(dict(tag=c['tag'],source_support_rows=support*1000000,reference_count=count,
                          reference_role=c['role'],panel=c['panel'],teacher_fit=bind(fp)))
    immutable(REG,dict(status='registered',cases=cases,source=bind(Path(__file__)),registered_utc=now(),
        type='Matched transfer of previously selected recipes; no new scientific candidate selection.',
        hierarchy='Direct512METIS on corrected N2 support at2M and4M; seed42. Existing nested256-to512 leader is contextual only.',
        initial_placement='Existing cold1000 training-support teacher and micro_source10 independent request rule at both support counts.',
        reference_graph='Source-only exhaustive within-owner90, self excluded, deterministic source-ID ties. Query vectors never enter reference-reference GEMM or fitting.',
        fitting='Unchanged reference_core.task:250exaggeration12 then750normal updates,dof.7,theta.5; seed42+owner.64bounded eight-owner tasks with four workers; unchanged global packing.',
        followups=dict(occupancy='65536updates,batch64at1M/256at4M,4.194304anchor passes,particle trust radius1',
            query_methods=METHODS,primary_query_method='querylines8_s2',adaptive_portfolio_budgets=[.0005,.001],
            adaptive_families=['metis','pagerank'],maximum_additional_depth=2),
        selection='All four support/reference cells and both adaptive budgets are committed before any new1M quality outcome. No positive1M gate for4M transfer.',
        metrics=['six global retrieval/FFR budgets','source-distance excess','zero recall andcohort tails',
            'tile-local recall,coverage andloading','source-only density atfour epsilonvalues andanchor-policy sensitivity',
            'density shape,corrected fog mass andcollapse','broad geometry,region purity','ownership,independent-request replay andcost'],
        comparison='Support2M versus4M within each fixed population,method andhierarchy policy; occupancy versuscold; portfolio versusfixedowners; querylines versusgeometry.1Mheldout and4Mprojectionare distinct populations,not a nested scaling slope.',
        resources='Canonical benchmark priorities and original campaign caps retained;4Mgrams ~9GPUminutes from the measured1M138s;four cold fits~19CPUcore-hours basedonpreviousfits. Estimates are workloads,not elapsed guarantees.',
        protected_roles_opened=False,
        inherited_sources={name:bind(Path(__file__).with_name(name+'.py')) for name in
            ['reference_core','support_microchart','support_gram','reference_occupancy','reference_queries','reference_geometry','query_lines','portfolio_probe','portfolio_materialize']},
        proposal=bind(ROOT/'delivery/next-support-transfer.md')))
    job('support-reference-adapter-qualification',[PYTHON,'-m',MODULE+'.support_reference_transfer','qualify'],
        seconds=120,threads=4,memory=4,disk=.01,outputs=[QUAL],dependencies=[REG],priority=36)
    for first in range(0,4000000,1000000):
        feature=features(4000000,'proj_8m',first,1000000)
        assert not feature.exists()
        job(f'support-reference-4m-gram-{first:08d}',[PYTHON,'-m',MODULE+'.support_gram','proj_8m',first,1000000],
            gpu=True,seconds=600,threads=4,memory=4,disk=.45,outputs=[feature],
            dependencies=[REG,ROOT/'anchors-4m/openalex-denseon/proj_8m.json'],priority=58)
        for support in [2,4]:
            c=paths(support,4000000); feature=features(support*1000000,'proj_8m',first,1000000)
            output=ROOT/'placements'/c['teacher']/'micro_source10'/f'proj_8m.{first:08d}-1000000.json'
            job(f'support-reference-{support}m-micro-{first:08d}',[PYTHON,'-m',MODULE+'.support_microchart',c['teacher'],'micro_source10','proj_8m',first,1000000],
                seconds=120,threads=4,memory=4,disk=.02,outputs=[output],dependencies=[REG,feature],priority=36)
    for support,count in CASES:
        c=paths(support,count);prefix=c['tag'];deps=[]
        for role,size in [(c['role'],count),('dev_queries',4096)]:
            for first in range(0,size,1000000):
                length=min(1000000,size-first)
                deps.append(ROOT/'placements'/c['teacher']/'micro_source10'/f'{role}.{first:08d}-{length}.json')
        job(prefix+'-prepare',[PYTHON,'-m',MODULE+'.support_reference_transfer','prepare',support,count],
            seconds=180,threads=2,memory=4,disk=.12,outputs=[c['partition']],dependencies=[REG,*deps],priority=36)
        job(prefix+'-graph',[PYTHON,'-m',MODULE+'.support_reference_transfer','graph',support,count],
            gpu=True,seconds=600,threads=4,memory=8 if count==1000000 else 20,disk=count*368/2**30+.02,
            outputs=[c['graph']],dependencies=[QUAL,c['partition']],priority=58)
        job(prefix+'-admit-cold',[PYTHON,'-m',MODULE+'.support_reference_transfer','admit_cold',support,count],
            seconds=120,threads=1,memory=2,disk=.01,outputs=[c['admission']],dependencies=[c['graph']],priority=36)
        chunks=[]
        for index in range(64):
            output=c['folder']/'cold-chunks'/f'{index:03d}.json';chunks.append(output)
            job(prefix+f'-cold-chunk-{index:03d}',[TSNE_PY,'-m',MODULE+'.support_reference_transfer','cold_chunk',support,count,index],
                fit=True,seconds=600,threads=4,memory=3,disk=.005,outputs=[output],dependencies=[c['admission']],priority=54)
        fit=ROOT/'fits'/c['cold']/'fit.json'
        job(prefix+'-cold-assemble',[PYTHON,'-m',MODULE+'.support_reference_transfer','assemble',support,count],
            seconds=300,threads=2,memory=4,disk=.15,outputs=[fit],dependencies=chunks,priority=36)
    for p in (ROOT/'specs').glob('support*reference*.job.json'):validate(read(p),read(ROOT/'campaign.json'))
    print('Matched support-reference preparation and all four cold fits registered.',flush=True)


if __name__=='__main__':
    {'qualify':qualify,'qualify_cold':qualify_cold,'prepare':prepare,'graph':graph,'admit_cold':admit_cold,
     'cold_chunk':cold_chunk,'assemble':assemble,'stage':stage}[sys.argv[1]](*sys.argv[2:])
