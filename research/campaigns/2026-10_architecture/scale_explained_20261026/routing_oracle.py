"""Measure routing headroom under each incumbent query's actual resource caps."""
from .common import *
from .jobs import enqueue, spec
from . import routing_oracle_core as core
from experiments.openalex_scale48_20261024 import bulk_window_core as bulk
import csv
import itertools
import numpy as np
import sys
import time

REG = ROOT / 'registrations' / 'matched-cost-routing-oracle-v1.json'
QUAL = ROOT / 'reports' / 'matched-cost-routing-oracle-qualification-v1.json'
RESULT = ROOT / 'reports' / 'matched-cost-routing-oracle-v1.json'


def load(binding):
    return np.load(checked(binding), mmap_mode='r')


def qualify():
    nodes = []
    def build(first, count):
        node = len(nodes); nodes.append({})
        if count == 1:
            nodes[node] = dict(leaf_owner=first, children=[])
        else:
            nodes[node] = dict(leaf_owner=None, children=[build(first,count//2),build(first+count//2,count//2)])
        return node
    build(0,8)
    rng = np.random.default_rng(20261026)
    checks = 0
    for repeat in range(12):
        population = rng.integers(1,12,size=8)
        mass = rng.integers(0,7,size=8).astype(float) / 3
        tree = bulk.tree_state(nodes,population)
        # Force either one leaf or a complete internal subtree.
        mandatory = int(tree['leaf_nodes'][repeat%8]) if repeat%2 else nodes[0]['children'][0]
        required = bulk.covered_leaves(tree,np.array([mandatory]))
        exhaustive = []
        for bits in itertools.product([False,True],repeat=8):
            chosen = np.flatnonzero(bits)
            if not np.isin(required,chosen).all(): continue
            cover = bulk.exact_cover(tree,chosen)
            exhaustive.append((len(cover),int(population[chosen].sum()),float(mass[chosen].sum())))
        for requests in [1,2,3,4]:
            for payload in [int(population[required].sum()),int(population.sum()//2),int(population.sum())]:
                if payload < population[required].sum(): continue
                result = core.solve(tree,mass,mandatory,payload,requests)
                candidates = [v for v in exhaustive if v[0]<=requests and v[1]<=payload]
                assert abs(result['mass']-max(v[2] for v in candidates)) < 1e-12
                selected = bulk.covered_leaves(tree,result['cover'])
                assert np.isin(required,selected).all()
                assert result['payload']==population[selected].sum()<=payload
                assert result['requests']==len(result['cover'])<=requests
                assert abs(result['mass']-mass[selected].sum()) < 1e-12
                checks += 1
    immutable(QUAL, dict(status='passed',core=bind(core.__file__),source=bind(__file__),
        exhaustive_fixture_decisions=checks, cases='Every leaf subset in8-leaf trees, fractional masses, zero masses, unequal populations, mandatory leaf/internal subtree, separate request and payload caps.'))


def register():
    qualify()
    cases=[]
    manifest = PRIOR / 'delivery/best-experiment-artifacts.json'
    for case in read(manifest)['cases']:
        key=f"support{case['support_rows']//1000000}m-ref{case['reference_rows']//1000000}m"
        route = PRIOR / 'reports/worst-fold-windows' / key / 'routes.json'
        index = PRIOR / 'reports/priced-fine-routing' / key / 'source-index.json'
        cases.append(dict(key=key,support_rows=case['support_rows'],reference_rows=case['reference_rows'],
            score=case['score'],partition=case['partition'],routes=bind(route),index=bind(index),
            route_scores={a:bind(PRIOR/'window-scores/worst-fold-windows'/key/a/'summary.json')
                          for a in ['crossfit195','worst195']}))
    immutable(REG,dict(status='registered',cases=cases,source=bind(__file__),core=bind(core.__file__),
        qualification=bind(QUAL),hard_cohorts=bind(PRIOR/'delivery/query-tail-coverage-per-query.csv'),
        primary='crossfit195 actual per-query payload and actual per-query hierarchy request count',
        secondary='worst195 with its own actual per-query caps',
        constraints='Same fixed fine-cell hierarchy, complete original query owner mandatory, disjoint tree-node requests; never exceeds either incumbent per-query cap.',
        objective='Maximum canonical fractional source-top15 weight, not map-ranking recall.',
        hypothesis='Headroom remains for source-only prediction of useful optional windows at the same cost.',
        decision='If hard-cohort coverage headroom exceeds5 percentage points and95% paired interval excludes zero, prioritize prediction. If headroom is below2 points, prioritize geometry or extra payload; intermediate results remain inconclusive.',
        inference='Mean coverage and paired query-bootstrap intervals for all queries and the frozen outcome-defined hard5% cohort. Diagnostic, not a deployable predictor or fresh confirmation.',
        numerical_confirmation_opened=False))
    enqueue(spec('matched-cost-routing-oracle-v1',MODULE+'.routing_oracle',['run'],
        threads=2,memory=8,seconds=1800,disk=.1,outputs=[RESULT]),
        dependencies=[{**bind(REG),'status':'registered'},{**bind(QUAL),'status':'passed'}])


def interval(values,seed=20261026):
    rng=np.random.default_rng(seed);means=[]
    for first in range(0,4000,200):
        draw=rng.integers(len(values),size=(200,len(values)))
        means.extend(values[draw].mean(1))
    return np.quantile(means,[.025,.975]).tolist()


def run():
    reg=read(REG);assert reg['source']==bind(__file__) and reg['core']==bind(core.__file__)
    checked(reg['qualification']);start=time.monotonic();summaries=[];outputs=[]
    with checked(reg['hard_cohorts']).open() as stream:
        hard_rows=list(csv.DictReader(stream))
    for case in reg['cases']:
        score=read(checked(case['score']));p=read(checked(case['partition']))
        route=read(checked(case['routes']));index=read(checked(case['index']))
        n=case['reference_rows'];ids=load(p['ids']);owner=load(p['owner'])
        cells=load(index['arrays']['reference_cell']);pop=load(index['arrays']['populations'])
        original_nodes=load(index['arrays']['original_owner_nodes']);cell_owner=load(index['arrays']['cell_owner'])
        assert len(cells)==n and len(ids)==n+4096
        np.testing.assert_array_equal(cell_owner[cells],owner[:n])
        tree=bulk.tree_state(index['nodes'],pop)
        order=np.argsort(ids[:n],kind='stable');ordered=ids[:n][order]
        truth_ids=load(score['arrays']['truth_ids']);offsets=load(score['arrays']['truth_offsets']);weights=load(score['arrays']['truth_weights'])
        positions=order[np.searchsorted(ordered,truth_ids)];np.testing.assert_array_equal(ids[positions],truth_ids)
        truth_cells=cells[positions]
        hard=np.zeros(4096,bool)
        for row in hard_rows:
            if int(row['support_rows'])==case['support_rows'] and int(row['reference_rows'])==n:
                i=int(row['query_position']);assert str(int(ids[n+i]))==row['stable_id']
                hard[i]=row['control_hardest_5pct']=='True'
        assert hard.sum()==205
        for arm in ['crossfit195','worst195']:
            before=read(checked(case['route_scores'][arm]))
            for key in ['query_ids_sha256','reference_ids_set_sha256','fit','truth']:
                assert before['identity'][key]==score['identity'][key]
            data={k:load(route['arms'][arm][k]) for k in ['request_count','loaded_references','loaded_leaves']}
            previous=load(before['arrays']['coverage'])
            masses=np.empty(4096);payload=np.empty(4096,np.int64);requests=payload.copy();peaks=payload.copy();covers=[]
            for i in range(4096):
                a,b=offsets[i:i+2]
                leaf_mass=np.bincount(truth_cells[a:b],weights=weights[a:b],minlength=len(pop))/15
                assert abs(leaf_mass.sum()-1)<1e-12
                assert abs(leaf_mass[data['loaded_leaves'][i]].sum()-previous[i])<1e-12
                result=core.solve(tree,leaf_mass,int(original_nodes[owner[n+i]]),int(data['loaded_references'][i]),int(data['request_count'][i]))
                selected=bulk.covered_leaves(tree,result['cover'])
                assert np.isin(np.flatnonzero(cell_owner==owner[n+i]),selected).all()
                assert result['payload']==int(pop[selected].sum())<=data['loaded_references'][i]
                assert result['requests']==len(result['cover'])<=data['request_count'][i]
                assert result['mass']>=previous[i]-1e-12
                assert abs(result['mass']-leaf_mass[selected].sum())<1e-12
                masses[i]=result['mass'];payload[i]=result['payload'];requests[i]=result['requests'];peaks[i]=result['maximum_frontier_states'];covers.append(result['cover'])
            folder=ROOT/'data/routing-oracle'/case['key']/arm;folder.mkdir(parents=True,exist_ok=True)
            arrays={}
            for name,value in dict(coverage=masses,incumbent_coverage=previous,payload=payload,requests=requests,
                    maximum_frontier_states=peaks,hard=hard,node_offsets=np.r_[0,np.cumsum([len(v) for v in covers])],node_ids=np.concatenate(covers)).items():
                path=folder/(name+'.npy');np.save(path,value);arrays[name]=bind(path)
            outputs.append(dict(case=case['key'],arm=arm,arrays=arrays))
            for group,mask in [('all',np.ones(4096,bool)),('hard5pct',hard),('remaining',~hard)]:
                delta=masses[mask]-previous[mask]
                summaries.append(dict(case=case['key'],arm=arm,group=group,queries=int(mask.sum()),
                    incumbent_coverage=float(previous[mask].mean()),oracle_coverage=float(masses[mask].mean()),
                    headroom=float(delta.mean()),headroom_ci95=interval(delta),
                    incumbent_50pct_attainable=float((previous[mask]>=.5-1e-12).mean()),
                    oracle_50pct_attainable=float((masses[mask]>=.5-1e-12).mean()),
                    mean_incumbent_payload=float(data['loaded_references'][mask].mean()),mean_oracle_payload=float(payload[mask].mean()),
                    mean_incumbent_requests=float(data['request_count'][mask].mean()),mean_oracle_requests=float(requests[mask].mean())))
            print(case['key'],arm,'headroom',float((masses-previous).mean()),flush=True)
    immutable(RESULT,dict(status='complete',registration=bind(REG),qualification=bind(QUAL),summaries=summaries,
        outputs=outputs,all_actual_per_query_caps_passed=True,all_incumbent_coverages_replayed=True,
        scope='Exact cost-matched oracle coverage; source truth is unavailable to a deployed router. All queries are reused development data.',
        seconds=time.monotonic()-start,completed_utc=now()))


if __name__=='__main__':
    globals()[sys.argv[1]]()
