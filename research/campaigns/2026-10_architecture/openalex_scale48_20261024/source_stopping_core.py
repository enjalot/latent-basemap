"""Fixed request caps and optional-mass stopping on the frozen R55 pool."""
import ast
import inspect
import numpy as np
from . import request_budget_core as old

parent=old.parent
bulk=old.bulk
prepare=old.prepare
source_context=old.source_context
anchor_histograms=old.anchor_histograms
forest_request_grid=old.forest_request_grid
outcome=old.outcome
CONTROLS=old.CONTROLS
POLICIES=[dict(arm='fixed_cap5',kind='fixed_request_cap',cap=5),
          dict(arm='fixed_cap6',kind='fixed_request_cap',cap=6),
          dict(arm='optional_mass095',kind='source_satisficing',fraction=.95),
          dict(arm='optional_mass098',kind='source_satisficing',fraction=.98)]
SOURCE_ARMS=[p['arm'] for p in POLICIES]
ARMS=CONTROLS+SOURCE_ARMS
TARGETS={a:12 for a in ARMS}
SOLVER_FIELDS=['request_cap','original_payload_budget','remaining_payload','pool_feasible_states','pool_distinct_unions',
    'maximum_source_utility','mandatory_source_utility','required_optional_fraction','source_target','selected_utility',
    'optional_source_gain_defined','optional_retention_fraction','selected_requests','cumulative_shared_covers_evaluated','active_optional_owners']


def pool_adapter():
    """Reuse the unchanged numerical prefix through complete R55 pool creation."""
    tree=ast.parse(inspect.getsource(old.allocate_all));function=tree.body[0]
    stop=next(i for i,node in enumerate(function.body) if isinstance(node,ast.Assign) and ast.unparse(node.targets[0])=='results')
    assert ast.unparse(function.body[stop])=='results = {}'
    function.body=function.body[:stop]
    function.body.append(ast.parse('return dict(mandatory=mandatory,total=total,remaining=remaining,pool=pool,incumbents=incumbents,active=active)').body[0])
    function.name='candidate_pool';ast.fix_missing_locations(tree);env=dict(old.__dict__)
    exec(compile(tree,__file__,'exec'),env)
    return env['candidate_pool'],stop


CANDIDATE_POOL,POOL_PREFIX_STATEMENTS=pool_adapter()


def choose(pool,incumbents,mandatory_mass,cover_of):
    assert pool and incumbents and np.isfinite(mandatory_mass) and mandatory_mass>=0
    complete=[*incumbents,*[v for _,_,v in pool]];upper=max(v[3] for v in complete);assert upper>=mandatory_mass
    cache={v[0].tobytes():v[1] for v in incumbents};cover_calls=0
    def materialize(values):
        nonlocal cover_calls
        output=[];seen=set()
        for v in values:
            selected,cover,payload,utility=v;key=selected.tobytes()
            if key in seen:continue
            seen.add(key)
            if key not in cache:cache[key]=cover_of(selected);cover_calls+=1
            cover=cache[key];assert 1<=len(cover)<=8
            output.append((selected,cover,payload,utility))
        assert output
        return output
    def utility_key(v):return (-v[3],len(v[1]),v[2],tuple(map(int,v[0])))
    def stopping_key(v):return (len(v[1]),-v[3],v[2],tuple(map(int,v[0])))
    result={};details={}
    for policy in POLICIES:
        if policy['kind']=='fixed_request_cap':
            cap=policy['cap'];target=mandatory_mass;fraction=0.
            feasible=[v for v in incumbents if len(v[1])<=cap]+[v for _,k,v in pool if k<=cap]
            maximum=max(v[3] for v in feasible)
            final=materialize([v for v in feasible if v[3]==maximum]);best=min(final,key=utility_key)
        else:
            cap=8;fraction=policy['fraction'];target=mandatory_mass+fraction*(upper-mandatory_mass)
            final=materialize([v for v in complete if v[3]>=target]);best=min(final,key=stopping_key)
        selected,cover,payload,value=best
        assert len(cover)<=cap and value>=target and value<=upper
        result[policy['arm']]=(selected,cover)
        details[policy['arm']]=dict(request_cap=cap,maximum_source_utility=upper,mandatory_source_utility=mandatory_mass,
            required_optional_fraction=fraction,source_target=target,selected_utility=value,optional_source_gain_defined=int(upper>mandatory_mass),
            optional_retention_fraction=(value-mandatory_mass)/(upper-mandatory_mass) if upper>mandatory_mass else 1.,
            selected_requests=len(cover),cumulative_shared_covers_evaluated=cover_calls)
    assert details['fixed_cap6']['selected_utility']>=details['fixed_cap5']['selected_utility']
    assert details['optional_mass095']['selected_requests']<=details['optional_mass098']['selected_requests']
    return result,details


def allocate_all(fine,prepared,scores,query_owner,controls):
    context=CANDIDATE_POOL(fine,prepared,scores,query_owner,controls)
    mandatory_mass=old.parent.parent.budget.canonical_utility(context['mandatory'],scores)
    result,details=choose(context['pool'],context['incumbents'],mandatory_mass,lambda selected:bulk.exact_cover(fine['tree'],selected))
    distinct=len({v[0].tobytes() for _,_,v in context['pool']})
    for arm,(selected,cover) in result.items():
        assert np.isin(context['mandatory'],selected).all() and int(fine['populations'][selected].sum())<=context['total']
        details[arm].update(original_payload_budget=context['total'],remaining_payload=context['remaining'],
            pool_feasible_states=len(context['pool']),pool_distinct_unions=distinct,active_optional_owners=context['active'])
    return result,details
