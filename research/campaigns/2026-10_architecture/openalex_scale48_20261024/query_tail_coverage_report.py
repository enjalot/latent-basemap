"""Post-hoc coverage diagnosis of the control-defined difficult-query tail."""
from .common import *
import numpy as np
import csv
import io


def array(document,key):
    b=document['arrays'][key];assert bind(b['path'])==b
    return np.load(b['path'])


def table(path,rows):
    stream=io.StringIO();w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows);path.write_text(stream.getvalue());return bind(path)


def run():
    rp=read(ROOT/'reports/query-racing-delivery-latest.json')['report'];assert bind(rp['path'])==rp
    racing=read(rp['path']);inputs=[rp];rows=[];query_rows=[]
    for support in [2000000,4000000]:
        for refs in [1000000,4000000]:
            selected=[r for r in racing['metrics'] if r['support_rows']==support and r['reference_rows']==refs and r['view']=='global']
            paths={r['arm']:Path(r['score']) for r in selected};scores={k:read(p) for k,p in paths.items() if k in ['four_start','halving8to4']}
            budgets={};recalls={}
            for arm,s in scores.items():
                inputs.append(bind(paths[arm]));recalls[arm]=array(s,'recall')
                np.testing.assert_allclose(recalls[arm].mean(0),s['global_recall'],atol=2e-14,rtol=0)
                key=hashlib.sha256(str(paths[arm]).encode()).hexdigest()[:24];p=ROOT/'reports/recall-budgets'/key/'summary.json';inv=read(p)
                assert inv['input']['score']==bind(paths[arm]) and inv['status']=='complete'
                budgets[arm]=array(inv,'budgets')[:,inv['targets'].index(.5)];assert (budgets[arm]>=0).all();inputs.append(bind(p))
            base=scores['four_start'];candidate=scores['halving8to4'];n=base['query_count'];assert n==4096
            threshold=int(np.sort(budgets['four_start'])[int(np.ceil(.95*n))-1]);hard=budgets['four_start']>=threshold
            tilepath=ROOT/'tile-scores'/paths['four_start'].relative_to(ROOT/'scores');tile=read(tilepath);inputs.append(bind(tilepath))
            candidate_tilepath=ROOT/'tile-scores'/paths['halving8to4'].relative_to(ROOT/'scores');candidate_tile=read(candidate_tilepath);inputs.append(bind(candidate_tilepath))
            coverage=array(tile,'coverage');np.testing.assert_array_equal(coverage,array(candidate_tile,'coverage'))
            routepath=ROOT/'window-scores/worst-fold-windows'/f'support{support//1000000}m-ref{refs//1000000}m'/'worst195/summary.json'
            route=read(routepath);inputs.append(bind(routepath));route_coverage=array(route,'coverage');route_recall=array(route,'recall');loaded=array(route,'eligible_reference_count')
            for other in [candidate,tile,candidate_tile,route]:
                for key in ['query_ids_sha256','reference_ids_set_sha256','fit','truth']:
                    assert other['identity'][key]==base['identity'][key]
                for key in ['truth_ids','truth_offsets','truth_weights']:np.testing.assert_array_equal(array(base,key),array(other,key))
            assert route['reference_coordinates']==candidate['reference_coordinates']
            f=read(base['identity']['fit']['path']);p=read(f['partition']['path']);id_binding=p['ids'];assert bind(id_binding['path'])==id_binding
            ids=np.load(id_binding['path'],mmap_mode='r')[p['query_offset']:];assert len(ids)==n
            for group,mask in [('all',np.ones(n,bool)),('control_hardest_5pct',hard),('remaining',~hard)]:
                rows.append(dict(support_rows=support,reference_rows=refs,group=group,queries=int(mask.sum()),
                    control_tail_budget_threshold=threshold,same_owner_source_coverage=float(coverage[mask].mean()),
                    same_owner_50pct_attainable_fraction=float((coverage[mask]>=.5-1e-12).mean()),
                    four_start_B15=float(recalls['four_start'][mask,0].mean()),halving_B15=float(recalls['halving8to4'][mask,0].mean()),
                    four_start_FFR1=float(recalls['four_start'][mask,5].mean()),halving_FFR1=float(recalls['halving8to4'][mask,5].mean()),
                    four_start_budget50_median=float(np.median(budgets['four_start'][mask])),halving_budget50_median=float(np.median(budgets['halving8to4'][mask])),
                    router_source_coverage=float(route_coverage[mask].mean()),router_50pct_attainable_fraction=float((route_coverage[mask]>=.5-1e-12).mean()),
                    router_FFR1=float(route_recall[mask,5].mean()),router_mean_loaded=float(loaded[mask].mean())))
            for i in range(n):
                query_rows.append(dict(support_rows=support,reference_rows=refs,query_position=i,stable_id=str(int(ids[i])),control_hardest_5pct=bool(hard[i]),
                    control_budget50=int(budgets['four_start'][i]),halving_budget50=int(budgets['halving8to4'][i]),
                    same_owner_source_coverage=float(coverage[i]),halving_B15=float(recalls['halving8to4'][i,0]),halving_FFR1=float(recalls['halving8to4'][i,5]),
                    router_source_coverage=float(route_coverage[i]),router_FFR1=float(route_recall[i,5]),router_loaded=int(loaded[i])))
    summary=table(ROOT/'delivery/query-tail-coverage.csv',rows);detail=table(ROOT/'delivery/query-tail-coverage-per-query.csv',query_rows)
    lines=['# What limits the difficult-query tail?','',
        'This is a post-hoc diagnostic of already completed public development results. In each matched cell, define the hard group using the four-start control: queries whose exact candidate requirement for 50% recall is at or above its nearest-rank 95th percentile. Each cell contains 205 such queries. Membership is fixed before comparing the selective-search and routing results in this analysis; it was not an original preregistered cohort. No gate or method selection changes.','',
        '“Same-owner coverage” is the exact source-top15 mass contained in the query’s frozen original owner. It is an upper bound on recall if only that owner is loaded, irrespective of how its points are rearranged. “Router coverage” uses the previously evaluated worst195 loaded union. All source truth, stable IDs and fit identities replay exactly across these views.','',
        '| Support / references | Hard-group cutoff | Same-owner coverage, hard / remaining | Hard-group FFR1%, global search | Hard-group router coverage | Hard-group router FFR1% | Hard group with ≥50% source mass loaded |','|---|---:|---:|---:|---:|---:|---:|']
    for support in [2000000,4000000]:
        for refs in [1000000,4000000]:
            hard=next(r for r in rows if r['support_rows']==support and r['reference_rows']==refs and r['group']=='control_hardest_5pct')
            rest=next(r for r in rows if r['support_rows']==support and r['reference_rows']==refs and r['group']=='remaining')
            lines.append(f"| {support//1000000}M / {refs//1000000}M | {hard['control_tail_budget_threshold']:,} | {100*hard['same_owner_source_coverage']:.2f}% / {100*rest['same_owner_source_coverage']:.2f}% | {100*hard['halving_FFR1']:.2f}% | {100*hard['router_source_coverage']:.2f}% | {100*hard['router_FFR1']:.2f}% | {100*hard['router_50pct_attainable_fraction']:.2f}% |")
    lines+=['',
        'At actual 4M support and 4M references, hard queries have 23.32% same-owner source coverage versus 71.66% for the remaining queries. Selective query search gives the hard group 13.14% B15 and 24.81% FFR1%. Loading the existing adaptive union raises coverage to 74.86% and FFR1% to 73.59%, at a mean 26,670 loaded references for this group. Even then, 11.22% of hard queries cannot attain 50% recall because their loaded union omits too much true-neighbor mass. These are coverage and workload comparisons, not a density improvement.','',
        'This supports testing the coverage of optional tiles for hard queries before spending more on within-owner search. It does not prove that owner fragmentation alone causes every bad rank: some queries also have poor ordering within their owner, and the hard group is selected using an outcome. A future evaluation should freeze the cohort rule or predict it using source-only features, then retain independent query assessment and request/payload guards.','',
        'The original worst195 policy passes three of four matched cells; its 2M-support/4M-reference FFR guard failure remains a failure even though this selected group benefits. No selected-cohort result rescues that full-roster gate. The 1M reference panel is heldout and the 4M panel is a projection prefix, so the four rows do not form a nested-reference scaling curve. No new confidence intervals or population-level causal claims are introduced.','',
        '[All groups and measures](query-tail-coverage.csv) · [Every public query in every cell](query-tail-coverage-per-query.csv) · [Original worst-fold gates](worst-fold-windows.md) · [Search comparison](query-racing-broad-metrics.md) · [Campaign decisions](campaign-handoff.md)','']
    doc=ROOT/'delivery/query-tail-coverage.md';doc.write_text('\n'.join(lines))
    write(ROOT/'reports/query-tail-coverage-latest.json',dict(status='complete',posthoc=True,no_gates_changed=True,new_fitting=False,
        source=bind(__file__),inputs=inputs,groups=rows,summary=summary,per_query=detail,document=bind(doc),observed_utc=now()))
    print('Post-hoc tail coverage:',len(rows),'groups;',len(query_rows),'query/cell records',flush=True)


if __name__=='__main__':run()
