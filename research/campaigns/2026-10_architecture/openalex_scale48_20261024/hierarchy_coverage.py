"""Public descriptive audit of fixed-tree zoom-out coverage and loading."""
from .common import *
from . import hierarchy_coverage_core as core
from . import qualify_hierarchy_coverage as qualification
from .stage_benchmarks import job
from experiments.benchmark_20261019.truth import array_sha256
import numpy as np
import sys
import time


REG=ROOT/'registrations/hierarchy-coverage-v1.json'
BASE=ROOT/'reports/hierarchy-coverage'


def validate():
    q=read(qualification.QUAL);r=read(REG)
    assert q['status']=='passed' and q['core']==bind(core.__file__) and q['source']==bind(qualification.__file__)
    assert q['exact_scorer']==bind(core.metrics.__file__)
    assert r['source']==bind(Path(__file__)) and r['qualification']==bind(qualification.QUAL)


def sweep():
    validate();pointer=read(ROOT/'reports/metric-inventory-v5-latest.json');inventory=read(pointer['inventory']['path'])
    grouped={};waiting=set();added=retained=excluded=0
    for r in sorted(inventory['scores'],key=lambda r:r['summary']['path']):
        if r['family']!='reference_refitted':continue
        key=hashlib.sha256((r['fit']['path']+'|'+r['fit']['sha256']).encode()).hexdigest()[:24]
        if key in grouped:continue
        tp=ROOT/'tile-scores'/r['model']/r['placement']/r['reference_panel']/'summary.json'
        if not tp.exists():waiting.add(key);continue
        fit=read(r['fit']['path']);assert bind(r['fit']['path'])==r['fit']
        partition=read(fit['partition']['path']);assert bind(fit['partition']['path'])==fit['partition']
        if 'nodes' not in partition.get('geometry',{}):excluded+=1;continue
        grouped[key]=(r,fit,tp);waiting.discard(key)
    for key,(r,fit,tp) in grouped.items():
        rp=ROOT/'registrations/hierarchy-coverage'/(key+'.json')
        if rp.exists():retained+=1;continue
        labels={k:r[k] for k in ['dataset','model','training_support_rows','reference_count','reference_panel','query_role']}
        labels.update(dimension=fit['dimension'],root_hierarchy_recipe=r.get('root_hierarchy_recipe'),
            first_checked_placement=r['placement'])
        output=BASE/key/'summary.json'
        immutable(rp,dict(status='registered',registration=bind(REG),fit=r['fit'],partition=fit['partition'],
            global_score=r['summary'],tile_score=bind(tp),labels=labels,output=str(output),
            input_selection='First lexically ordered public scored placement with an existing tile score, once per immutable fit. No quality value selects inputs.',
            metric_inventory=pointer['inventory'],registered_utc=now()))
        job('hierarchy-coverage-'+key,[PYTHON,'-m',MODULE+'.hierarchy_coverage','run',rp],
            seconds=180,threads=2,memory=4,disk=.02,outputs=[output],
            dependencies=[rp,REG,qualification.QUAL,r['summary']['path'],tp],priority=94)
        added+=1
    print('Hierarchy coverage:',added,'new,',retained,'retained,',len(waiting),'waiting for tile endpoints;',excluded,'non-tree inputs excluded.',flush=True)


def run(registration):
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.openalex_windows_20261024.scale_geometry import Rectangles
    validate();start=time.monotonic();rp=Path(registration);r=read(rp)
    assert r['registration']==bind(REG)
    for k in ['fit','partition','global_score','tile_score']:assert bind(r[k]['path'])==r[k]
    fit,p,s,t=[read(r[k]['path']) for k in ['fit','partition','global_score','tile_score']]
    assert fit['partition']==r['partition'] and s['identity']['fit']==r['fit'] and t['global_score']==r['global_score']
    n=fit['reference_count'];assert fit['fitted_rows']==n and not fit['query_interactions']
    assert fit['query_rows_in_affinities']==fit['query_rows_in_repulsion']==0
    for k in ['owner','ids']:assert bind(p[k]['path'])==p[k]
    ids=np.load(p['ids']['path'],mmap_mode='r');owner=np.load(p['owner']['path'],mmap_mode='r')
    ri=np.asarray(ids[:n],np.int64);qi=np.asarray(ids[n:],np.int64)
    assert len(qi)==4096 and len(owner)==n+4096
    assert array_sha256(qi)==s['identity']['query_ids_sha256']
    assert array_sha256(np.sort(ri))==s['identity']['reference_ids_set_sha256']
    qb=s['query_coordinates'][0];rb=s['reference_coordinates'][0]
    assert bind(qb['path'])==qb and bind(rb['path'])==rb
    geometry=Rectangles(p)
    np.testing.assert_array_equal(geometry.route(np.load(qb['path']))[0][:,1],owner[n:])
    np.testing.assert_array_equal(geometry.route(np.load(rb['path'],mmap_mode='r'))[0][:,1],owner[:n])
    truth_binding=s['identity']['truth'];assert bind(truth_binding['path'])==truth_binding
    metadata,arrays=_load_truth_panel(Path(truth_binding['path']).parent);truth={**metadata,**arrays}
    result=core.compute(p['geometry']['nodes'],owner[:n],owner[n:],ri,qi,truth)
    def array(d,key):
        b=d['arrays'][key];assert bind(b['path'])==b;return np.load(b['path'])
    np.testing.assert_allclose(result['coverage'][:,0],array(t,'coverage'),rtol=0,atol=2e-15)
    np.testing.assert_array_equal(result['loaded_references'][:,0],array(t,'eligible_reference_count'))
    np.testing.assert_allclose(result['coverage'][:,-1],array(s,'coverage'),rtol=0,atol=2e-15)
    np.testing.assert_array_equal(result['loaded_references'][:,-1],array(s,'eligible_reference_count'))
    out=Path(r['output']);out.parent.mkdir(parents=True);bindings={}
    for key,value in result.items():
        if isinstance(value,np.ndarray):
            path=out.parent/(key+'.npy');np.save(path,value);bindings[key]=bind(path)
    descriptions=[]
    for step in range(result['maximum_depth']+1):
        coverage=result['coverage'][:,step];load=result['loaded_references'][:,step]
        descriptions.append(dict(ancestor_steps=step,queries=len(qi),mean_source_coverage=float(coverage.mean()),
            source_coverage_quantiles=np.quantile(coverage,[0,.05,.5,.95,1]).tolist(),
            mean_loaded_references=float(load.mean()),loaded_reference_quantiles=np.quantile(load,[0,.05,.5,.95,1]).tolist(),
            fraction_queries_with_sufficient_coverage=[float((coverage>=target-1e-12).mean()) for target in core.TARGETS],
            at_root_fraction=float((result['ancestor_nodes'][:,step]==result['root']).mean())))
    sufficient=[]
    for j,target in enumerate(core.TARGETS):
        load=result['first_sufficient_ancestor_load'][:,j];steps=result['first_sufficient_ancestor_steps'][:,j]
        sufficient.append(dict(source_coverage_target=target,mean_loaded_references=float(load.mean()),
            loaded_reference_quantiles=np.quantile(load,[0,.05,.5,.95,1]).tolist(),
            ancestor_step_quantiles=np.quantile(steps,[0,.05,.5,.95,1]).tolist(),
            already_sufficient_in_leaf_fraction=float((steps==0).mean())))
    immutable(out,dict(status='complete',registration=bind(REG),input_registration=bind(rp),labels=r['labels'],
        fit=r['fit'],partition=r['partition'],global_score=r['global_score'],tile_score=r['tile_score'],
        arrays=bindings,maximum_depth=result['maximum_depth'],leaf_count=result['leaf_count'],
        descriptions=descriptions,first_sufficient_ancestors=sufficient,targets=core.TARGETS,
        exact_tile_and_global_endpoints_replayed=True,monotone_nested_loading_and_coverage=True,
        no_coordinates_changed=True,no_new_retrieval_scores_computed=True,
        semantics='Coverage is a ceiling, not achieved recall. First sufficient ancestors use evaluation truth after fitting and are diagnostic oracles, not a deployed query routing rule. Counts measure loading, not candidate ranking effort or latency.',
        source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Hierarchy coverage complete',r['labels']['model'],result['maximum_depth'],flush=True)


def stage():
    q=read(qualification.QUAL);assert q['status']=='passed' and q['core']==bind(core.__file__)
    immutable(REG,dict(status='registered',source=bind(Path(__file__)),qualification=bind(qualification.QUAL),
        core=bind(core.__file__),scope='All public reference-refitted tree maps with both global and leaf-restricted scored endpoints, once per immutable fit; future maps enter through the same sweep.',
        procedure='Starting at each query owner, ascend the frozen geometry tree one parent per step until root. Recount the actual fitted reference population in each subtree, exclude stable-ID self matches, and measure captured global source15 truth mass. Every step uses a nested contiguous hierarchy window. Keep irregular depth and early root arrival explicit.',
        endpoint_validation='Replay the existing leaf tile coverage and eligible count and the existing global coverage and eligible count exactly within the registered arithmetic tolerance.',
        targets=core.TARGETS,oracle='First ancestor with enough true-neighbor mass for each coverage target. This uses evaluation truth only as a post-fit diagnostic; it is not achieved retrieval, a learned window policy or deployable routing.',
        distinctions='Source coverage, full window loading, ranked candidate budgets, achieved recall and latency are separate quantities. No coordinates, owners, primary FFR denominators or advancement gates change.',
        statistical_scope='Secondary descriptive audit after earlier quality outcomes. Report distributions, not significance claims. Hold reference population fixed when comparing support sizes; do not pool heldout and projection roles for a scaling exponent.',
        protected_roles_opened=False,registered_utc=now()))
    sweep()


if __name__=='__main__':{'stage':stage,'sweep':sweep,'run':run}[sys.argv[1]](*sys.argv[2:])
