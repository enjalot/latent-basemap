"""Qualified CPU rank backend for unchanged canonical public score production."""
from .common import *
from . import benchmark_scores as original
from experiments.benchmark_20261019 import map_rank_tree as rank_core
import ast
import inspect
import sys
import time

QUAL=ROOT/'reports/canonical-cpu-scores-qualification-v1.json'
REG=ROOT/'registrations/canonical-cpu-scores-v1.json'


def exact_map_rank(query_map,reference_map,query_ids,reference_ids,truth,*,k=15):
    start=time.monotonic();cpu=time.process_time()
    result=rank_core.exact_map_rank_tree(query_map,reference_map,query_ids,reference_ids,truth,k=k,dense_candidate_fraction=.05)
    result['execution_receipt']=dict(gpu_used=False,core=bind(rank_core.__file__),dispatch=result['dispatch'],
        distance_arithmetic=result['distance_arithmetic'],candidate_radius_policy=result['candidate_radius_policy'],tie_policy=result['tie_policy'],
        wall_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu)
    return result


def build(**extra):
    tree=ast.parse(inspect.getsource(original.run));changes=[]
    qualification_expr=ast.dump(ast.parse("WINDOW/'reports/gpu-rank-qualification-v2.json'",mode='eval').body)
    class Adapter(ast.NodeTransformer):
        def visit_ImportFrom(self,node):
            if node.module=='experiments.openalex_windows_20261024.gpu_rank_v2':
                assert [(x.name,x.asname) for x in node.names]==[('exact_map_rank',None)]
                changes.append('rank_import');node.module=MODULE+'.canonical_cpu_scores'
            return node
        def visit_BinOp(self,node):
            if ast.dump(node)==qualification_expr:
                changes.append('qualification');return ast.copy_location(ast.Name(id='QUAL',ctx=ast.Load()),node)
            return self.generic_visit(node)
        def visit_Constant(self,node):
            if node.value=='experiments/openalex_windows_20261024/gpu_rank_v2.py':
                changes.append('rank_core_binding');return ast.copy_location(ast.Constant('experiments/benchmark_20261019/map_rank_tree.py'),node)
            return node
        def visit_Subscript(self,node):
            if isinstance(node.value,ast.Name) and node.value.id=='ranks' and isinstance(node.slice,ast.Constant) and node.slice.value=='cuda_receipt':
                changes.append('execution_receipt');node.slice=ast.Constant('execution_receipt')
            return self.generic_visit(node)
    tree=Adapter().visit(tree);ast.fix_missing_locations(tree)
    assert changes==['rank_import','qualification','rank_core_binding','execution_receipt']
    def publication(path,value):
        write(path,dict(value,execution_adapter=bind(__file__),original_numerical_producer=bind(original.__file__),
            execution_qualification=bind(QUAL),gpu_used=False,rank_engine_only_changed=True))
    env={**original.__dict__,'QUAL':QUAL,'__file__':__file__,'write':publication,**extra}
    exec(compile(tree,__file__,'exec'),env)
    return env['run'],changes


def validate():
    q=read(QUAL)
    assert q['status']=='passed' and q['source']==bind(q['source']['path']) and q['adapter']==bind(__file__)
    for key in ['core','original_numerical_producer','original_gpu_core','original_gpu_qualification','scorer']:
        assert bind(q[key]['path'])==q[key]
    return q


def run(dataset,method,role,panel):
    validate();r=read(REG);assert r['source']==bind(__file__) and r['qualification']==bind(QUAL)
    entry=next(v for v in r['jobs'] if v['arguments']==[dataset,method,role,panel]);assert bind(entry['job']['path'])==entry['job']
    routine,changes=build();routine(dataset,method,role,panel)


if __name__=='__main__':run(*sys.argv[1:])
