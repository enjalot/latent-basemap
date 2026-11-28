"""Exact counts and a fast equivalent uniqueness predicate for frozen R58 scoring."""
from .common import *
from . import fixed_map_reference_view as original
from .queue_phase_v11 import injected
from types import SimpleNamespace
import ast
import inspect
import numpy as np
import sys

QUAL=ROOT/'reports/fixed-map-reference-view-counting-v3-qualification.json'
REG=ROOT/'registrations/fixed-map-reference-view-counting-v3.json'


def threshold_counts(keys,thresholds,operation):
    assert operation in ['lt','eq']
    if operation=='lt':return np.fromiter((np.count_nonzero(keys<t) for t in thresholds),dtype=np.int64,count=len(thresholds))
    return np.fromiter((np.count_nonzero(keys==t) for t in thresholds),dtype=np.int64,count=len(thresholds))


def unique_position_count(values):
    if len(values)<2 or np.all(values[1:]>values[:-1]):return len(values)
    return len(np.unique(values))


def build():
    old=original.core.old;tree=ast.parse(inspect.getsource(old.score_view));changes=[]
    patterns={ast.dump(ast.parse(expr,mode='eval').body):op for expr,op in [
        ('np.count_nonzero(key[:,None]<truth_key[None,:],axis=0)','lt'),('np.count_nonzero(key[:,None]==truth_key[None,:],axis=0)','eq')]}
    class Adapter(ast.NodeTransformer):
        def visit_Call(self,node):
            key=ast.dump(node)
            if key==ast.dump(ast.parse('len(np.unique(positions))',mode='eval').body):
                changes.append('unique_positions')
                return ast.copy_location(ast.Call(func=ast.Name(id='unique_position_count',ctx=ast.Load()),args=[ast.Name(id='positions',ctx=ast.Load())],keywords=[]),node)
            if key in patterns:
                op=patterns[key];changes.append(op)
                return ast.copy_location(ast.Call(func=ast.Name(id='threshold_counts',ctx=ast.Load()),args=[ast.Name(id='key',ctx=ast.Load()),ast.Name(id='truth_key',ctx=ast.Load()),ast.Constant(op)],keywords=[]),node)
            return self.generic_visit(node)
    tree=Adapter().visit(tree);ast.fix_missing_locations(tree);assert changes==['unique_positions','lt','eq']
    env={**old.__dict__,'threshold_counts':threshold_counts,'unique_position_count':unique_position_count};exec(compile(tree,__file__,'exec'),env)
    return env['score_view'],changes


EXACT_SCORE,CHANGES=build()


def score_one(query,coordinates,positions,reference_ids,truth_positions,weights,query_id):
    result=EXACT_SCORE(original.core.POLICY,np.asarray(query)[None,:],coordinates,positions,reference_ids,truth_positions,weights,query_id)
    return {original.core.TOP_FIELDS.get(k,k):v for k,v in result.items()}


CORE=SimpleNamespace(**{k:v for k,v in original.core.__dict__.items() if not k.startswith('__')})
CORE.score=score_one


def worker_init(config,truth_positions,offsets,weights):
    global WORK
    original.worker_init(config,truth_positions,offsets,weights);WORK=original.WORK


def score_rows(rows):return injected(original.score_rows,core=CORE,WORK=WORK)(rows)


def validate():
    original.validate();q=read(QUAL)
    assert q['status']=='passed' and q['source']==bind(q['source']['path']) and q['adapter']==bind(__file__)
    assert q['original_producer']==bind(original.__file__) and q['original_qualification']==bind(original.QUAL)
    assert q['original_core']==bind(original.core.__file__) and q['original_rank_core']==bind(original.core.old.__file__)


def score_function():
    def publish(path,value):
        immutable(path,dict(value,execution_adapter=bind(__file__),execution_qualification=bind(QUAL),counting_statement_changes=CHANGES,
            arithmetic_order_rank_values_population_and_policy_unchanged=True))
    return injected(original.score,core=CORE,worker_init=worker_init,score_rows=score_rows,immutable=publish)


def score(support,count):
    validate();f=score_function();assert f.__code__ is original.score.__code__;f(support,count)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
