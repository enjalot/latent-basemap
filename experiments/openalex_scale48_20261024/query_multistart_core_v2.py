"""Honor the inclusive FP32-safe query box returned by Rectangles.route."""
from . import query_multistart_core as original
from .common import *
import ast
import inspect
import numpy as np


QUAL=ROOT/'reports/query-multistart-qualification-v2.json'


def adapted():
    tree=ast.parse(inspect.getsource(original.optimize));comparisons=0;assignments=0
    for node in ast.walk(tree):
        if (isinstance(node,ast.Compare) and len(node.ops)==1 and isinstance(node.ops[0],ast.Lt)
                and len(node.comparators)==1 and isinstance(node.comparators[0],ast.Name)
                and node.comparators[0].id=='upper'):
            node.ops[0]=ast.LtE();comparisons+=1
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='closed_upper':
            assert ast.unparse(node.value)=='np.nextafter(upper, lower)'
            node.value=ast.Name(id='upper',ctx=ast.Load());assignments+=1
    assert (comparisons,assignments)==(4,1)
    namespace=dict(original.__dict__)
    exec(compile(ast.fix_missing_locations(tree),__file__,'exec'),namespace)
    return namespace['optimize']


OPTIMIZE=adapted()


def optimize(*args):return OPTIMIZE(*args)


def qualify():
    # Reproduce the numerical box convention, including a point exactly on the
    # legal upper endpoint. These are synthetic points; no query outcome is read.
    rng=np.random.default_rng(19026)
    lower=np.array([-.6362893581390381,-15.567778587341309])
    upper=np.array([3.1723272800445557,-13.422565460205078])
    physical_upper=np.array([3.172327486574459,-13.422564522140785])
    points=lower+.1*(upper-lower)+rng.uniform(0,.8,(64,2))*(upper-lower)
    points[0]=upper;points[1]=lower
    positive=points[:15].copy();baseline=points[0].copy()
    try:original.optimize(points,positive,baseline,.04,lower,upper)
    except AssertionError:pass
    else:raise AssertionError('The old strict-endpoint rejection did not reproduce')
    first=optimize(points,positive,baseline,.04,lower,upper)
    second=optimize(points,positive,baseline,.04,lower,upper)
    for a,b in zip(first,second):np.testing.assert_array_equal(a,b)
    assert ((first[0]>=lower)&(first[0]<=upper)).all() and (first[0]<physical_upper).all()
    fixed=optimize(points,positive,baseline,0.,lower,upper)
    assert ((fixed[0]>=lower)&(fixed[0]<=upper)).all()
    # On ordinary interior synthetic fixtures, the corrected endpoint convention
    # replays all coordinates and proxy scores from the original core exactly.
    replays=0
    for seed in [7,19,42]:
        rr=np.random.default_rng(seed);x=rr.uniform(.05,.95,(96,2));p=x[rr.choice(len(x),15,replace=False)]
        args=(x,p,p[0],.04,np.zeros(2),np.ones(2))
        a=original.optimize(*args);b=optimize(*args)
        for left,right in zip(a,b):np.testing.assert_array_equal(left,right)
        replays+=1
    tree=ast.parse(inspect.getsource(original.qualify));changes=0
    for node in ast.walk(tree):
        if isinstance(node,ast.Constant) and node.value=='reports/query-multistart-qualification-v1.json':
            node.value='reports/query-multistart-qualification-v2.json';changes+=1
    assert changes==1
    def publish(path,value):
        assert Path(path)==QUAL
        value=dict(value,original_core=bind(original.__file__),
            correction='Rectangles.route returns inclusive representable query endpoints inside a physical half-open tile. Accept equality at those endpoints and pass them unchanged to the already-inclusive line optimizer.',
            four_upper_comparisons_and_one_extra_inset_assignment_changed=True,
            old_upper_endpoint_rejection_reproduced=True,legal_endpoint_and_zero_radius_checked=True,
            synthetic_original_interior_replays=replays,physical_half_open_containment_preserved=True,
            bounds_core=bind(REPO/'experiments/openalex_windows_20261024/scale_geometry.py'))
        immutable(path,value)
    namespace=dict(original.__dict__,optimize=optimize,__file__=__file__)
    # The original qualifier imports immutable locally; replace that binding by
    # removing only its import alias, keeping every numerical fixture intact.
    for node in ast.walk(tree):
        if isinstance(node,ast.ImportFrom) and node.module=='common':
            node.names=[alias for alias in node.names if alias.name!='immutable']
    namespace['immutable']=publish
    exec(compile(ast.fix_missing_locations(tree),__file__,'exec'),namespace)
    namespace['qualify']()


if __name__=='__main__':qualify()
