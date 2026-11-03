"""The R48 search with batch-independent two-term line projections."""
from . import window_aware_query_core as original
from . import query_lines_core as lines
from .queue_phase_v11 import injected
import ast
import inspect

ARMS=original.ARMS
SEARCH_ARMS=original.SEARCH_ARMS
source_cosine=original.source_cosine
select_source=original.select_source
validate=original.validate
assess=original.assess
guarded=original.guarded
full_scores=original.full_scores


def proposer():
    module=ast.parse(inspect.getsource(lines.line_candidates));body=module.body[0].body;changed=[]
    replacements={
        ast.dump(ast.parse('projection=dx@direction').body[0]):'projection=dx[:,0]*direction[0]+dx[:,1]*direction[1]',
        ast.dump(ast.parse('pprojection=px@direction').body[0]):'pprojection=px[:,0]*direction[0]+px[:,1]*direction[1]'}
    before=[ast.dump(v) for v in body]
    for i,node in enumerate(body):
        key=ast.dump(node)
        if key in replacements:body[i]=ast.parse(replacements[key]).body[0];changed.append(i)
    assert len(changed)==2
    assert all(ast.dump(node)==before[i] for i,node in enumerate(body) if i not in changed)
    ast.fix_missing_locations(module);namespace=dict(lines.__dict__)
    exec(compile(module,__file__,'exec'),namespace)
    return namespace['line_candidates'],changed


line_candidates,CHANGED_STATEMENTS=proposer()
improve=injected(lines.improve,line_candidates=line_candidates)
search=injected(original.search,improve=improve)
