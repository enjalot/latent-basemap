"""Source-only seed sensitivity of existing window portfolios; no new selection."""
from .common import *
from . import adaptive_reference_core as metis_core
from . import flow_windows_core as flow_core
from .portfolio_probe import combine
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
import csv
import io
import multiprocessing as mp
import numpy as np
import time
import sys


REG=ROOT/'registrations/window-source-seed-sensitivity-v1.json'
QUAL=ROOT/'reports/window-source-seed-sensitivity-qualification-v1.json'
OUT=ROOT/'reports/window-source-seed-sensitivity-v1.json'
FAMILIES=('metis','pagerank','triangle','flow')


def compare(families,n,arms,quantum):
    assert set(families)==set(FAMILIES)
    result=[]
    base={key:families[key] for key in ('metis','pagerank')}
    for arm,budget in arms.items():
        baseline=metis_core.allocate(combine(base),n,budget,quantum)
        original=sum(r['population']**2 for r in families['metis'])/n
        baseline_loading=original-baseline['loading_reduction'];assert baseline_loading>0
        for extension in ['triangle','flow']:
            records=combine(dict(base,**{extension:families[extension]}))
            decision=metis_core.allocate(records,n,budget,quantum)
            loading=original-decision['loading_reduction']
            assert decision['loading_reduction']>=baseline['loading_reduction'] and loading>0
            selected=[r['options'][i] for r,i in zip(records,decision['choices'])]
            result.append(dict(arm=arm,budget=budget,extension=extension,
                baseline_portfolio=baseline,portfolio=decision,
                original_reference_weighted_loading=original,
                baseline_reference_weighted_loading=baseline_loading,
                portfolio_reference_weighted_loading=loading,
                additional_relative_loading_reduction=1-loading/baseline_loading,
                selected_family_counts={key:sum(v['family']==key for v in selected) for key in FAMILIES},
                leaf_count=sum(len(v['leaves']) for v in selected)))
    return result


def qualify():
    def records(benefit):
        return [dict(parent=i,population=10,options=[
            dict(loss_sum=0.,loading_benefit_sum=0,leaves=[0]),
            dict(loss_sum=1.,loading_benefit_sum=benefit,leaves=[1,2])]) for i in range(2)]
    a={k:records(v) for k,v in dict(metis=30,pagerank=20,triangle=50,flow=40).items()}
    b={k:records(v) for k,v in dict(metis=70,pagerank=20,triangle=75,flow=80).items()}
    arms=dict(zero=0.,positive=.1)
    left,right=[compare(f,20,arms,.05) for f in [a,b]]
    first=next(r for r in left if r['arm']=='positive' and r['extension']=='flow')
    second=next(r for r in right if r['arm']=='positive' and r['extension']=='flow')
    assert first['baseline_reference_weighted_loading']==7
    assert second['baseline_reference_weighted_loading']==3
    np.testing.assert_allclose(first['additional_relative_loading_reduction'],1-6/7,rtol=0,atol=1e-15)
    np.testing.assert_allclose(second['additional_relative_loading_reduction'],1-2/3,rtol=0,atol=1e-15)
    assert all(r['additional_relative_loading_reduction']==0 for r in left+right if r['arm']=='zero')
    assert first['leaf_count']==second['leaf_count']==4
    bad=dict(a,flow=[dict(r,parent=r['parent']+1) for r in a['flow']])
    try:compare(bad,20,arms,.05)
    except AssertionError:pass
    else:raise AssertionError('Mismatched owners accepted')
    immutable(QUAL,dict(status='passed',each_seed_uses_its_own_baseline=True,
        exact_known_portfolio_loading_ratios=True,zero_budget_controls=True,
        leaf_counts_replayed=True,owner_mismatch_rejected=True,
        source=bind(Path(__file__)),completed_utc=now()))


def metadata(node):
    result={k:v for k,v in node.items() if k not in ['rows','coordinates','source_recall']}
    result['lower']=result['lower'].tolist();result['upper']=result['upper'].tolist()
    return result


def worker(args):
    graph_binding,expected,contract=args
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        start=time.monotonic();reg=read(REG);fit=read(reg['parent']['path']);p=read(fit['partition']['path'])
        assert bind(graph_binding['path'])==graph_binding
        with np.load(graph_binding['path']) as a:
            rows,indices=metis_core.reference_prefix(a['rows'],a['indices'],reg['reference_count'])
        owner=np.load(p['owner']['path'],mmap_mode='r');parent=int(owner[rows[0]])
        assert (owner[rows]==parent).all()
        path=Path(reg['work'])/f'parent{parent:04d}.json'
        if path.exists():
            old=read(path);assert old['contract']==contract and old['source_graph']==graph_binding
            return old
        world=np.asarray(np.load(fit['coordinates']['path'],mmap_mode='r')[rows],np.float64)
        lo=np.load(p['lower']['path'],mmap_mode='r')[parent]
        hi=np.load(p['upper']['path'],mmap_mode='r')[parent]
        for family in FAMILIES:
            record=expected[family]
            assert record['parent']==parent and record['population']==len(rows)
            assert record['source_graph']==graph_binding and bind(record['arrays']['path'])==record['arrays']
            with np.load(record['arrays']['path']) as a:
                np.testing.assert_array_equal(a['rows'],rows)
                np.testing.assert_array_equal(a['rows_0'],np.arange(len(rows)))
                np.testing.assert_array_equal(a['coordinates_0'],world)
            assert record['nodes'][0]['lower']==lo.tolist() and record['nodes'][0]['upper']==hi.tolist()
        generated={}
        for seed in reg['seeds']:
            local={}
            for family,core in [('metis',metis_core),('flow',flow_core)]:
                nodes,options=core.proposals(world,indices,lo,hi,reg['split_rule'],seed+parent*17)
                root=nodes[0]
                assert root['population']==len(rows)
                for key in ['score_sum','prefix_width','source15_retained_fraction']:
                    assert root[key]==expected[family]['nodes'][0][key]
                with np.load(expected[family]['arrays']['path']) as a:
                    np.testing.assert_array_equal(root['source_recall'],a['source_recall_0'])
                    if seed==reg['original_seed']:
                        assert options==expected[family]['options']
                        assert [metadata(v) for v in nodes]==expected[family]['nodes']
                        for i,node in enumerate(nodes):
                            for key in ['rows','coordinates','source_recall']:
                                np.testing.assert_array_equal(node[key],a[f'{key}_{i}'])
                local[family]=dict(parent=parent,population=len(rows),options=options,
                    node_count=len(nodes),root_score_sum=root['score_sum'])
            generated[str(seed)]=local
        result=dict(status='complete',parent=parent,population=len(rows),statistics=generated,
            original_metis_and_flow_all_nodes_replayed_bitwise=True,
            all_four_family_roots_replayed=True,source_graph=graph_binding,contract=contract,
            worker_seconds=time.monotonic()-start,completed_utc=now())
        immutable(path,result);return result


def register():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    previous=ROOT/'registrations/round13-flow-window-portfolio-v1.json';reg=read(previous)
    flow_probe=ROOT/'reports/round13-flow-window-probe-v1.json'
    triangle_probe=ROOT/'reports/round10-motif-window-probe-v1.json'
    flow,triangle=read(flow_probe),read(triangle_probe)
    assert flow['status']==triangle['status']=='complete'
    stats=dict(reg['baseline_statistics'],flow=flow['statistics']['flow'],triangle=triangle['statistics']['triangle'])
    for b in stats.values():
        assert bind(b['path'])==b
        data=read(b['path']);assert data['parent_fit']==reg['parent']
        assert data['reference_only_proposals_and_selection'] and not data['query_coordinates_read_by_proposals']
    fq=ROOT/'reports/flow-windows-qualification-v1.json';f=read(fq);assert f['status']=='passed'
    aq=ROOT/'reports/adaptive-reference-qualification-v1.json';a=read(aq);assert a['status']=='passed'
    dependencies=[f['core'],f['hierarchy'],*f['vendor'],*a['core_dependencies'].values(),
        bind(Path(__file__).with_name('portfolio_probe.py'))]
    for b in dependencies:assert bind(b['path'])==b
    assert reg['seed']==20261024
    immutable(REG,dict(status='registered',purpose='Replication of existing source-window proposals, not a new algorithm round.',
        parent=reg['parent'],graph=reg['graph'],reference_count=1000000,original_seed=reg['seed'],
        seeds=[reg['seed'],43,44],layout_seed_unchanged=42,
        seed_rule='Base seed plus17*original owner plus recursive node index, exactly as the existing hierarchy.',
        split_rule=reg['split_rule'],arms=reg['arms'],loss_quantum=reg['loss_quantum'],statistics=stats,
        original_flow_probe=bind(flow_probe),original_triangle_probe=bind(triangle_probe),
        original_portfolio_probe=reg['baseline_probe'],source_registration=bind(previous),
        workers=4,work=str(ROOT/'data/window-source-seed-sensitivity-v1'),qualification=bind(QUAL),
        numerical_qualifications=[bind(fq),bind(aq)],dependencies=dependencies,
        protocol='Recompute original METIS and derived flow trees at three base seeds. Replay every original-seed node, coordinate, source score and option exactly. Keep deterministic PageRank and triangle proposal pools fixed. Compare each extension with its own seed-matched METIS/PageRank baseline using all three unchanged budgets. No union across seeds, best-seed selection, query evaluation, geometry materialization or 4M transfer is authorized by this diagnostic.',
        interpretation='Three descriptive initialization outcomes; no seed-population confidence interval or independent-query guarantee. Existing seed-specific query gates stay unchanged.',
        source=bind(Path(__file__)),protected_roles_opened=False,registered_utc=now()))
    identifier='window-source-seed-sensitivity-v1'
    job(identifier,[PYTHON,'-m',MODULE+'.window_seed_sensitivity','run'],fit=True,
        seconds=600,threads=4,memory=8,disk=.05,outputs=[OUT],dependencies=[REG,QUAL],priority=39)
    validate(read(ROOT/'specs'/(identifier+'.job.json')),read(ROOT/'campaign.json'))
    print('Registered source-only METIS/flow sensitivity at base seeds20261024,43,44')


def run():
    start=time.monotonic();reg=read(REG);assert reg['source']==bind(Path(__file__)) and reg['qualification']==bind(QUAL)
    for b in [*reg['dependencies'],*reg['numerical_qualifications'],reg['parent'],reg['graph'],
              reg['original_flow_probe'],reg['original_triangle_probe'],reg['original_portfolio_probe']]:assert bind(b['path'])==b
    fit=read(reg['parent']['path']);n=reg['reference_count']
    assert fit['fitted_rows']==fit['reference_count']==n and not fit['query_interactions']
    assert fit['query_rows_in_affinities']==fit['query_rows_in_repulsion']==0
    for key in ['coordinates','partition']:assert bind(fit[key]['path'])==fit[key]
    partition=read(fit['partition']['path'])
    for key in ['owner','lower','upper']:assert bind(partition[key]['path'])==partition[key]
    graph=read(reg['graph']['path']);assert graph['partition']==fit['partition']
    families={}
    for key,b in reg['statistics'].items():
        assert bind(b['path'])==b;families[key]=read(b['path'])['records']
        assert [r['parent'] for r in families[key]]==list(range(512))
    root=Path(reg['work']);root.mkdir(parents=True,exist_ok=True)
    cp=root/'contract.json';immutable(cp,dict(registration=bind(REG),source=bind(Path(__file__))))
    graph_by_sha={r['source_graph']['sha256']:i for i,r in enumerate(families['metis'])}
    assert len(graph_by_sha)==len(graph['files'])==512
    tasks=[(b,{f:families[f][graph_by_sha[b['sha256']]] for f in FAMILIES},bind(cp)) for b in graph['files']]
    records=[]
    with mp.get_context('spawn').Pool(reg['workers']) as pool:
        for record in pool.imap_unordered(worker,tasks,chunksize=1):
            records.append(record)
            if len(records)%32==0:print('WINDOW SEED OWNERS',len(records),512,round(time.monotonic()-start,2),flush=True)
    records.sort(key=lambda r:r['parent']);assert [r['parent'] for r in records]==list(range(512))
    outcomes=[]
    for seed in reg['seeds']:
        current={f:[r['statistics'][str(seed)][f] for r in records] for f in ['metis','flow']}
        current.update({f:families[f] for f in ['pagerank','triangle']})
        values=compare(current,n,reg['arms'],reg['loss_quantum'])
        if seed==reg['original_seed']:
            prior={f:read(reg['original_'+f+'_probe']['path'])['records'] for f in ['flow','triangle']}
            base=read(reg['original_portfolio_probe']['path'])['arms']
            for v in values:
                old=next(x for x in prior[v['extension']] if x['arm']==v['arm'])
                assert v['portfolio']==old['portfolio'] and v['baseline_portfolio']==old['baseline_portfolio']
                assert v['baseline_portfolio']==next(x for x in base if x['arm']==v['arm'])['portfolio']
                assert v['additional_relative_loading_reduction']==old['additional_relative_loading_reduction']
        outcomes.extend(dict(v,seed=seed) for v in values)
    immutable(OUT,dict(status='complete',registration=bind(REG),qualification=bind(QUAL),records=outcomes,
        original_all_512_owner_trees_and_six_allocations_replayed=True,
        fixed_pagerank_and_triangle_statistics={f:reg['statistics'][f] for f in ['pagerank','triangle']},
        query_coordinates_read=False,query_truth_read=False,selected_seed=None,
        producer_seconds=time.monotonic()-start,source=bind(Path(__file__)),completed_utc=now(),
        interpretation=reg['interpretation']))
    print(json.dumps([{k:v[k] for k in ['seed','extension','arm','additional_relative_loading_reduction','leaf_count']} for v in outcomes]))


def render():
    result=read(OUT);assert result['status']=='complete' and result['source']==bind(Path(__file__))
    rows=[{k:r[k] for k in ['seed','extension','arm','budget','baseline_reference_weighted_loading',
        'portfolio_reference_weighted_loading','additional_relative_loading_reduction','leaf_count']} for r in result['records']]
    stream=io.StringIO();w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    csv_path=ROOT/'delivery/window-source-seed-sensitivity.csv';csv_path.write_text(stream.getvalue())
    lines=['# Source-window seed sensitivity','',result['interpretation'],
        '', 'The original METIS base seed is 20261024; the parent layout seed remains42 in every condition. Only METIS initialization and its derived flow refinement vary. Each extension uses its own seed-matched baseline. All original-seed nodes and allocations replay exactly.',
        '', '| METIS base seed | Extension | Source loss budget | Baseline loading | Extended loading | Additional reduction | Leaves |',
        '| ---: | --- | ---: | ---: | ---: | ---: | ---: |']
    for r in rows:lines.append(f"| {r['seed']} | {r['extension']} | {r['budget']:.4f} | {r['baseline_reference_weighted_loading']:.3f} | {r['portfolio_reference_weighted_loading']:.3f} | {100*r['additional_relative_loading_reduction']:.4f}% | {r['leaf_count']} |")
    lines+=['','These are reference-weighted source-proxy loading reductions. They are not observed query loading or retrieval scores. No best seed is selected and the original query/4M gates remain unchanged. [CSV](window-source-seed-sensitivity.csv).','']
    path=ROOT/'delivery/window-source-seed-sensitivity.md';path.write_text('\n'.join(lines))
    immutable(ROOT/'reports/window-source-seed-sensitivity-delivery-v1.json',dict(status='complete',report=bind(OUT),
        document=bind(path),csv=bind(csv_path),source=bind(Path(__file__)),completed_utc=now()))
    print('Rendered source-only seed sensitivity')


if __name__=='__main__':
    {'qualify':qualify,'register':register,'run':run,'render':render}[sys.argv[1]]()
