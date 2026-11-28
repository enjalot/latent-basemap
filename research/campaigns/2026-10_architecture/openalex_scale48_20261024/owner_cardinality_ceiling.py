"""Post-hoc true-neighbor coverage ceiling under a count of original owners."""
from .common import *
from .stage_benchmarks import job
from experiments.benchmark_20261019.truth import array_sha256
import numpy as np
import itertools
import csv
import io
import sys

QUAL=ROOT/'reports/owner-cardinality-ceiling-qualification-v1.json'
REG=ROOT/'registrations/owner-cardinality-ceiling-v1.json'
OUT=ROOT/'reports/owner-cardinality-ceiling-v1.json'
LIMITS=[1,2,3,4,8,16]


def choose(mass,population,mandatory,limit):
    mass=np.asarray(mass,np.float64);population=np.asarray(population,np.int64)
    assert mass.shape==population.shape and mass.ndim==1 and np.isfinite(mass).all() and (mass>=0).all()
    assert (population>=0).all() and 0<=mandatory<len(mass) and limit>=1
    options=np.flatnonzero((mass>0)&(np.arange(len(mass))!=mandatory))
    order=options[np.lexsort((options,population[options],-mass[options]))]
    return np.r_[mandatory,order[:limit-1]]


def stage():
    assert not REG.exists() and not QUAL.exists()
    rng=np.random.default_rng(2026102613);checks=0
    for size in range(2,9):
        for repeat in range(8):
            mass=rng.integers(0,8,size=size)/4;population=rng.integers(1,25,size=size);mandatory=repeat%size
            others=[i for i in range(size) if i!=mandatory]
            for limit in range(1,size+1):
                selected=choose(mass,population,mandatory,limit)
                alternatives=[(mass[[mandatory,*subset]].sum(),population[[mandatory,*subset]].sum())
                    for count in range(min(limit-1,len(others))+1) for subset in itertools.combinations(others,count)]
                maximum=max(x[0] for x in alternatives);least_payload=min(x[1] for x in alternatives if x[0]==maximum)
                assert mass[selected].sum()==maximum and population[selected].sum()==least_payload
                assert mandatory in selected and len(set(selected))==len(selected)<=limit
                checks+=1
    immutable(QUAL,dict(status='passed',source=bind(__file__),exhaustive_cardinality_decisions=checks,
        tests='All subsets at each allowed owner count; mandatory owner, zero mass, fractional ties and minimum payload among maximum-coverage ties.',completed_utc=now()))
    pointer=read(ROOT/'reports/query-racing-delivery-latest.json')['report'];assert bind(pointer['path'])==pointer
    rows=[r for r in read(pointer['path'])['metrics'] if r['arm']=='four_start' and r['view']=='global']
    assert len(rows)==4
    cases=[dict(support_rows=r['support_rows'],reference_rows=r['reference_rows'],score=bind(r['score'])) for r in rows]
    immutable(REG,dict(status='registered',source=bind(__file__),qualification=bind(QUAL),cases=cases,limits=LIMITS,
        definition='Include the original query owner, then choose at most K-1 positive-mass owners with largest exact source-top15 weight. Ties prefer smaller full-owner population, then owner ID. Sum canonical fractional weights and divide by15. This is a count-constrained coverage ceiling, not a payload-constrained optimum.',
        hard_group='Existing control-defined nearest-rank95th-percentile budget50 group, recomputed from the bound inverse-budget artifact; post-hoc outcome-defined cohort.',
        cost_scope='Count original owners and actual complete-owner reference rows. No claim of matched hierarchy requests, point caps, latency or executable prediction.',
        experimental_scope='Read-only secondary metric on public outcomes. No new fit, query placement, routing predictor, admission gate or protected numerical outcome.',registered_utc=now()))
    job('owner-cardinality-ceiling-v1',[PYTHON,'-m',MODULE+'.owner_cardinality_ceiling','run'],
        seconds=300,threads=1,memory=4,disk=.01,outputs=[OUT],dependencies=[REG,QUAL],priority=31)
    print('Coverage-ceiling audit admitted;',checks,'exhaustive qualifier decisions',flush=True)


def load(d,key):
    b=d['arrays'][key];assert bind(b['path'])==b
    return np.load(b['path'])


def run():
    reg=read(REG);assert reg['source']==bind(__file__) and reg['qualification']==bind(QUAL)
    assert read(QUAL)['status']=='passed'
    summaries=[];case_records=[]
    for case in reg['cases']:
        b=case['score'];assert bind(b['path'])==b;s=read(b['path']);n=case['reference_rows']
        f=read(s['identity']['fit']['path']);pb=f['partition'];assert bind(pb['path'])==pb;p=read(pb['path'])
        assert p['query_offset']==n and p['source_support_rows']==case['support_rows']
        for field in ['owner','ids']:assert bind(p[field]['path'])==p[field]
        owner=np.load(p['owner']['path'],mmap_mode='r');ids=np.load(p['ids']['path'],mmap_mode='r')
        assert len(owner)==len(ids)==n+4096
        order=np.argsort(ids[:n],kind='stable');sorted_ids=ids[:n][order]
        assert array_sha256(sorted_ids)==s['identity']['reference_ids_set_sha256']
        assert array_sha256(ids[n:])==s['identity']['query_ids_sha256']
        truth_ids=load(s,'truth_ids');offsets=load(s,'truth_offsets');weights=load(s,'truth_weights')
        positions=order[np.searchsorted(sorted_ids,truth_ids)];np.testing.assert_array_equal(ids[positions],truth_ids)
        truth_owners=owner[positions];population=np.bincount(owner[:n]);query_owner=owner[n:]
        tilepath=ROOT/'tile-scores'/Path(b['path']).relative_to(ROOT/'scores');tile=read(tilepath)
        assert tile['global_score']==b;same_owner=load(tile,'coverage')
        key=hashlib.sha256(b['path'].encode()).hexdigest()[:24];ip=ROOT/'reports/recall-budgets'/key/'summary.json';inv=read(ip)
        assert inv['input']['score']==b;budget=load(inv,'budgets')[:,inv['targets'].index(.5)]
        assert (budget>=0).all();threshold=int(np.sort(budget)[int(np.ceil(.95*len(budget)))-1]);hard=budget>=threshold
        coverage=np.zeros((4096,len(LIMITS)));payload=np.zeros_like(coverage,np.int64);owners=np.zeros_like(payload)
        for i in range(4096):
            a,z=offsets[i:i+2];mass=np.bincount(truth_owners[a:z],weights=weights[a:z],minlength=len(population))/15
            np.testing.assert_allclose(mass.sum(),1.,atol=1e-12,rtol=0)
            for j,limit in enumerate(LIMITS):
                selected=choose(mass,population,int(query_owner[i]),limit)
                coverage[i,j]=mass[selected].sum();payload[i,j]=population[selected].sum();owners[i,j]=len(selected)
        np.testing.assert_allclose(coverage[:,0],same_owner,atol=2e-15,rtol=0)
        assert (np.diff(coverage,axis=1)>=-1e-12).all() and (coverage<=1+1e-12).all()
        stem=f'support{case["support_rows"]//1000000}m-ref{n//1000000}m';directory=ROOT/'data/owner-cardinality-ceiling'/stem;directory.mkdir(parents=True,exist_ok=True)
        arrays={}
        for name,value in [('coverage',coverage),('loaded_references',payload),('selected_owner_count',owners),('control_hard_group',hard)]:
            path=directory/(name+'.npy');np.save(path,value);arrays[name]=bind(path)
        for group,mask in [('all',np.ones(4096,bool)),('control_hardest_5pct',hard),('remaining',~hard)]:
            for j,limit in enumerate(LIMITS):
                summaries.append(dict(support_rows=case['support_rows'],reference_rows=n,group=group,queries=int(mask.sum()),maximum_original_owners=limit,
                    mean_source_coverage=float(coverage[mask,j].mean()),fraction_50pct_attainable=float((coverage[mask,j]>=.5-1e-12).mean()),
                    fraction_90pct_attainable=float((coverage[mask,j]>=.9-1e-12).mean()),mean_loaded_references=float(payload[mask,j].mean()),
                    p95_loaded_references=float(np.quantile(payload[mask,j],.95,method='higher')),mean_selected_owners=float(owners[mask,j].mean())))
        case_records.append(dict(case=case,partition=pb,tile_endpoint=bind(tilepath),inverse_budget=bind(ip),hard_threshold=threshold,arrays=arrays))
    immutable(OUT,dict(status='complete',registration=bind(REG),qualification=bind(QUAL),source=bind(__file__),cases=case_records,
        summaries=summaries,same_owner_endpoints_replayed=True,no_protected_outcomes=True,completed_utc=now()))
    cp=ROOT/'delivery/owner-cardinality-ceiling.csv';stream=io.StringIO();w=csv.DictWriter(stream,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries);cp.write_text(stream.getvalue())
    lines=['# Coverage ceiling from choosing complete original owners','',
        'This post-hoc diagnostic uses true source neighbors to choose owners. It is an oracle ceiling for a count of original owners, not an available routing method. The query’s original owner is mandatory. Additional owners maximize source-top15 mass; ties choose lower reference population and then owner ID. No map or query coordinates change.','',
        'The hard group is the existing 205-query tail in each cell, defined by the four-start control’s exact 50%-recall candidate budget. The table keeps every matched cell. One-owner coverage exactly replays the existing tile score. Fractional source ties and original stable IDs are retained.','',
        '| Support / refs | Maximum original owners | Hard-group source coverage ceiling | Hard group able to reach50% | Mean complete-owner references loaded |','|---|---:|---:|---:|---:|']
    for r in summaries:
        if r['group']!='control_hardest_5pct' or r['maximum_original_owners'] not in [1,2,3,4,8]:continue
        lines.append(f"| {r['support_rows']//1000000}M / {r['reference_rows']//1000000}M | {r['maximum_original_owners']} | {100*r['mean_source_coverage']:.2f}% | {100*r['fraction_50pct_attainable']:.2f}% | {r['mean_loaded_references']:,.0f} |")
    lines+=['',
        'Original-owner count is not the number of coalesced hierarchy requests. The optimizer ignores the current router’s per-query payload cap and evaluated-fold request guard; its payload is measured, not claimed admissible. Fine windows can fetch only part of an owner, so they have a different feasible set. These ceilings must not be subtracted from a capped router as a budget-matched performance gap.','',
        'The audit distinguishes a pure one-owner coverage limit from the choice of several noncontiguous owners. An ancestor-only zoom has a different restriction and can load many irrelevant owners along the path to sufficient coverage. Neither oracle supplies a predictor or an independent test result. All previous routing gates and failures remain unchanged.','',
        '[Every group and owner count](owner-cardinality-ceiling.csv) · [Registration](../registrations/owner-cardinality-ceiling-v1.json) · [Independent exhaustive qualification](../reports/owner-cardinality-ceiling-qualification-v1.json) · [Bound arrays and result](../reports/owner-cardinality-ceiling-v1.json) · [Ancestor-only zoom audit](hierarchy-coverage.md) · [Observed hard-query routing](query-tail-coverage.md)','']
    doc=ROOT/'delivery/owner-cardinality-ceiling.md';doc.write_text('\n'.join(lines))
    write(ROOT/'reports/owner-cardinality-ceiling-delivery-latest.json',dict(status='complete',result=bind(OUT),document=bind(doc),csv=bind(cp),observed_utc=now()))
    print('Owner cardinality ceiling complete:',len(case_records),'cells;',len(summaries),'group/budget summaries',flush=True)


if __name__=='__main__':{'stage':stage,'run':run}[sys.argv[1]]()
