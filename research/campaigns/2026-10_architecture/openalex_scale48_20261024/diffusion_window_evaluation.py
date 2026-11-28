"""R17's admitted four-family union, using the unchanged R13 metric cores.

The novel diffusion additions fail the source gate. Both existing-family
combinations pass; only those two policies enter independent-query testing.
"""
from .common import *
from . import flow_window_evaluation as original
from . import diffusion_window_probe as probe
import ast
import inspect
import sys

SOURCE_REG=probe.REG
PROBE=probe.OUT
EVAL=ROOT/'registrations/round17-diffusion-window-evaluation-v1.json'
OUT=ROOT/'reports/round17-diffusion-window-query-gate-v1.json'
QUAL=ROOT/'reports/round17-union-evaluation-adapter-qualification-v1.json'


def aliased_read(path):
    d=read(path)
    if Path(path)==SOURCE_REG:
        gates=d['query_transfer_gate']
        d=dict(d,baseline_registration=d['original_portfolio_registration'],baseline_statistics=d['existing_statistics'],
            query_transfer_gate=dict(minimum_additional_mean_loading_reduction_vs_portfolio=gates['minimum_additional_mean_loading_reduction_vs_matching_control'],
                paired_B15_lower_vs_parent_and_portfolio_at_least=gates['paired_B15_lower_vs_parent_originalR7_and_matching_control'],
                paired_B2000_lower_vs_parent_and_portfolio_at_least=gates['paired_B2000_lower_vs_parent_originalR7_and_matching_control'],
                parent_mean_coverage_loss_at_most=gates['maximum_parent_mean_coverage_loss'],
                parent_mean_loading_reduction_at_least=gates['minimum_parent_mean_loading_reduction']))
    return d


def adapted(name):
    function=getattr(original,name);tree=ast.parse(inspect.getsource(function));changes=[];binding=0
    for node in ast.walk(tree):
        if isinstance(node,ast.Constant) and isinstance(node.value,str):
            old=node.value;new=old.replace('round13-flow','round17-union').replace('r13-flow','r17-union')
            new=new.replace('.flow_window_evaluation','.diffusion_window_evaluation')
            if new=='-flow-':new='-r17-'
            if new.startswith('R13'):new=new.replace('R13','R17 four-family',1)
            if new!=old:changes.append(dict(before=old,after=new));node.value=new
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='bindings':
            assert name=='materialize'
            assert ast.unparse(node.value)=="dict(reg['baseline_statistics'], **{selection['mode']: probe['statistics'][selection['mode']]})"
            node.value=ast.parse("dict(reg['baseline_statistics'])",mode='eval').body;binding+=1
    assert binding==(1 if name=='materialize' else 0)
    namespace=dict(original.__dict__,SOURCE_REG=SOURCE_REG,PROBE=PROBE,EVAL=EVAL,OUT=OUT,
        read=aliased_read,__file__=__file__,comparison=comparison)
    exec(compile(ast.fix_missing_locations(tree),__file__,'exec'),namespace)
    return namespace[name],dict(literal_replacements=changes,family_binding_assignments=binding)


def validate():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__)) and q['original']==bind(original.__file__)
    for b in q['numerical_cores']:assert bind(b['path'])==b
    source=read(PROBE)
    assert source['status']=='complete' and source['registration']==bind(SOURCE_REG)
    selected=[r for r in source['records'] if r['proxy_admission_passed']]
    assert [(r['mode'],r['arm']) for r in selected]==[('extended','b0005'),('extended','b0010')]
    assert not any(r['proxy_admission_passed'] for r in source['records'] if r['mode']=='diffusion')


def comparison(tag,control,candidates):return adapted('comparison')[0](tag,control,candidates)


def stage():
    p=read(PROBE);assert p['status']=='complete' and not p['query_truth_read'] and not p['query_coordinates_read']
    selected=[r for r in p['records'] if r['proxy_admission_passed']]
    assert [(r['mode'],r['arm']) for r in selected]==[('extended','b0005'),('extended','b0010')]
    bindings=read(SOURCE_REG)['existing_statistics'];assert set(bindings)=={'metis','pagerank','triangle','flow'}
    for b in bindings.values():assert bind(b['path'])==b
    for r in selected:assert {v['family'] for v in r['selected']}<=set(bindings)
    proofs={name:adapted(name)[1] for name in ['stage','comparison','materialize','readout']}
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),original=bind(original.__file__),
        source_probe=bind(PROBE),selected_existing_family_policies=[(r['mode'],r['arm']) for r in selected],
        source_qualified_family_bindings=bindings,adapter_proofs=proofs,
        numerical_cores=[bind(Path(__file__).with_name(name+'.py')) for name in ['portfolio_materialize','adaptive_reference_finish',
            'reference_queries','reference_geometry','reference_score_v2','reference_comparison','tile_retrieval']],
        arithmetic='R13 materialization,query stages,exact scores,paired bootstrap andgates remain unchanged. Only namespace/path literals,source-schema aliases andthefour-family inputcollection change.',
        new_diffusion_family_not_admitted=True,all_threshold_values_inherited=True,completed_utc=now()))
    validate();adapted('stage')[0]()


def materialize(arm):validate();adapted('materialize')[0](arm)
def readout():validate();adapted('readout')[0]()


if __name__=='__main__':{'stage':stage,'materialize':materialize,'readout':readout}[sys.argv[1]](*sys.argv[2:])
