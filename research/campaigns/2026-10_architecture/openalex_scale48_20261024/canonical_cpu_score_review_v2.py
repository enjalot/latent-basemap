"""Retain canonical score-review assertions while resolving CPU job receipts."""
from .common import *
from . import benchmark_score_review as original
from . import canonical_cpu_scores_v2 as scorer
import ast
import inspect
import sys

QUAL=ROOT/'reports/canonical-cpu-score-review-qualification-v2.json'


def receipt_path(jid):
    registration=read(scorer.REG)
    entry=next(v for v in registration['jobs'] if read(v['original_job']['path'])['id']==jid)
    assert bind(entry['job']['path'])==entry['job']
    spec=read(entry['job']['path'])
    assert not spec['gpu'] and spec['argv'][2] in [MODULE+'.canonical_cpu_scores',MODULE+'.canonical_cpu_scores_v2']
    assert spec['argv'][3:]==entry['arguments']
    return ROOT/'jobs'/spec['id']/'receipt.json'


def build(**extra):
    tree=ast.parse(inspect.getsource(original.run));before=sum(isinstance(n,ast.Assert) for n in ast.walk(tree))
    expected=ast.dump(ast.parse("ROOT/'jobs'/jid/'receipt.json'",mode='eval').body);changed=[]
    class ReceiptAdapter(ast.NodeTransformer):
        def visit_BinOp(self,node):
            if ast.dump(node)==expected:
                changed.append('receipt_path');return ast.copy_location(ast.Call(func=ast.Name(id='receipt_path',ctx=ast.Load()),args=[ast.Name(id='jid',ctx=ast.Load())],keywords=[]),node)
            return self.generic_visit(node)
    tree=ReceiptAdapter().visit(tree);ast.fix_missing_locations(tree)
    assert changed==['receipt_path']
    after=sum(isinstance(n,ast.Assert) for n in ast.walk(tree));assert before==after
    env={**original.__dict__,'receipt_path':receipt_path,'__file__':__file__,**extra}
    exec(compile(tree,__file__,'exec'),env)
    return env['run'],dict(replaced_statements=changed,original_assertions=before,retained_assertions=after)


def run(dataset,method):
    scorer.validate();q=read(QUAL)
    assert q['status']=='passed' and q['source']==bind(__file__) and q['original']==bind(original.__file__)
    assert dataset in ['monet-dino-full','monet-dino-pca768']
    routine,proof=build();assert proof==q['structural_proof'];routine(dataset,method)


if __name__=='__main__':run(*sys.argv[1:])
