"""Conditional stronger-backbone experiment; unchanged local kernels and full costs."""
from pathlib import Path
import json
import os
import numpy as np
from common import H, guard, read
from depth_resolution_math import Inputs, PANELS, N, Q, nested_route
from depth_wide_math import allocated

PREFIX = 'depth-backbone-'
UPY = '/data/latent-basemap/umap06dev-env/bin/python'
NREF = 1048576
MAIN_BUDGETS = [15, 250, 2000, 16000]
WIDE_BUDGETS = [15, 250, 2000, 16000, 64000]
PAIRS = [('new_fine64','old_fine64'), ('new_policy','old_policy64'),
         ('new_policy','flat563'), ('new_policy','flat413'),
         ('parent_restricted64','flat413'), ('new_fine64','parent_restricted64')]


def compact_write(path, value):
    """Same finite JSON values and atomic replacement; omit whitespace only."""
    path = Path(path); temporary = path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, separators=(',', ':'), allow_nan=False)+'\n')
    temporary.replace(path)


def columns(population):
    budgets = WIDE_BUDGETS if population == 'wide' else MAIN_BUDGETS
    pairs = [('new_policy',x) for x in ['retained_incumbent','old_policy64','flat563']] if population == 'retained' else PAIRS
    return [dict(candidate=c,control=k,budget=b) for c,k in pairs for b in budgets]


def bytes_guard(admission=False, qualification=False):
    guard(); roots = [p for p in H.glob(PREFIX+'*') if p.is_dir()]
    used = allocated(roots)
    assert used < .28*2**30, 'Stronger-backbone reduced combined artifact cap0.28GiB'
    subtotals = {}
    for population, cap in [('main',.145),('wide',.12),('retained',.015)]:
        subtotal = allocated([p for p in roots if p.name.startswith(PREFIX+population+'-')])
        assert subtotal < cap*2**30, (population,'artifact cap'); subtotals[population] = subtotal
    if admission:
        intent = read(H/(PREFIX+'intent-v1.json'))
        amendment = read(H/'campaign-closeout-resource-amendment-v1.json')
        for old_name in intent['admission']['required_complete_reports']:
            name = amendment['dependency_substitution'].get(old_name, old_name)
            terminal = read(H/name/'terminal.json'); assert terminal['status'] == 'complete' and terminal['returncode'] == 0
        if not qualification:
            terminal = read(H/'depth-context-zoom-report-v1/terminal.json')
            assert terminal['status'] == 'complete' and terminal['returncode'] == 0
        context = allocated([p for p in H.glob('depth-context-zoom-*') if p.is_dir()])
        total = allocated([H]); reserve = 100*2**20+max(0,.015*2**30-context)
        assert total+max(0,.28*2**30-used)+reserve < 80*2**30
        return dict(campaign_bytes=total,backbone_bytes=used,remaining_study_allowance_bytes=max(0,int(.28*2**30-used)),closure_and_context_reserve_bytes=reserve,subtotals=subtotals)
    if qualification:
        # Qualification is also deferred until old studies close. Its files
        # count in the combined allowance, before any production admission.
        return bytes_guard(admission=True, qualification=True)
    return used


def original_inputs(a, name, dimension):
    key=f'{name}-{dimension}d'; parent=H/'backbone-hierarchy-flat-v1'/key
    r=a.receipt(parent); points=a.array(parent,'flat413-long.f32.npy',r)
    assert points.shape==(N,dimension) and r['fit']['row_epochs']==413*N
    train=H/'training-panels-v1'/name; tr=a.receipt(train)
    roles=H/'evaluation-panels-v1'/name; rr=a.receipt(roles)
    source=H/'large-source-search-v1'/name; sr=a.receipt(source)
    assert sr['training_receipt_sha256']==a.bind(train/'complete.json')
    assert sr['role_receipt_sha256']==a.bind(roles/'complete.json')
    return dict(parent=points,parent_fit=r['fit'],parent_receipt_sha256=a.bind(parent/'complete.json'),
                train=a.array(train,'vectors.f32.npy',tr,mmap=True),
                references=a.array(roles,'reference-vectors.f32.npy',rr,mmap=True),
                queries=a.array(roles,'query-vectors.f32.npy',rr,mmap=True),
                global_neighbors=a.array(source,'nearest-support.i32.npy',sr,mmap=True))


def nested_routes(owner, neighbors):
    from scaled_math import route_majority
    ancestor,_=route_majority(owner//4,neighbors)
    route,votes=nested_route(owner,neighbors,ancestor)
    return route,votes


def evaluation_inputs(a,population,name,dimension):
    key=f'{name}-{dimension}d';mainroot=H/(PREFIX+'main-placement-v1')/key;main=a.receipt(mainroot)
    primary=a.array(mainroot,'route64.u8.npy',main);new=a.array(mainroot,'per-view64-raw.f32.npy',main)
    if population=='wide':
        localroot=H/(PREFIX+'wide-placement-v1')/key;local=a.receipt(localroot)
        assert local['main_receipt_sha256']==a.bind(mainroot/'complete.json')
        new=np.r_[new[:N],a.array(localroot,'extra-per-view64-raw.f32.npy',local),new[N:]]
        primary=np.r_[primary[:N],a.array(localroot,'extra-route64.u8.npy',local),primary[N:]]
        legacyroot=H/'depth-wide-evaluation-v1'/key;legacy=a.receipt(legacyroot)
        wide=H/'hierarchy-wide-extension-evaluation-v2'/key
        parent=a.array(wide,'flat413_long-projected.f32.npy')
        flat563=a.array(H/'depth-wide-flat-v1'/key,'flat563-projected.f32.npy')
        oldroot=H/'depth-wide-local-v1'/key
        oldpoints=a.array(oldroot,'per-view64-raw.f32.npy');oldroute=a.array(oldroot,'route64.u8.npy')
        truthroot=H/'wide-source-v2'/name;nref=NREF;budgets=WIDE_BUDGETS;seed=202610197300
    else:
        local=None;legacyroot=H/'depth-resolution-evaluation-v1'/key;legacy=a.receipt(legacyroot)
        parent=a.array(H/'backbone-hierarchy-evaluation-v1'/key,'flat413-long-projected.f32.npy')
        flat563=a.array(legacyroot,'flat563-projected.f32.npy',legacy)
        oldpoints=a.array(legacyroot,'per-view64-raw.f32.npy',legacy)
        oldroute=a.array(H/'depth-resolution-source-v1'/key,'route64.u8.npy')
        truthroot=H/'source-search-v1'/name;nref=N;budgets=MAIN_BUDGETS;seed=202610197200
    scores={label:a.array(legacyroot,filename,legacy) for label,filename in [
        ('old_fine64','fine64_refit-recall.f64.npy'),('old_policy64','policy64-recall.f64.npy'),
        ('flat413','flat413-recall.f64.npy'),('flat563','flat563-recall.f64.npy')]}
    retained_points=None
    if population=='retained':
        from depth_retained_math import identity,retained,NREF as COMMON
        refs,truth=identity(a);indices=np.r_[refs,N+np.arange(Q)];nref=COMMON;seed=202610197400
        new,parent,flat563,oldpoints=[x[indices] for x in [new,parent,flat563,oldpoints]]
        primary,oldroute=[x[indices] for x in [primary,oldroute]]
        retained_points=retained(a,dimension)
        old=H/'depth-retained-evaluation-v1'/key;orr=a.receipt(old)
        scores={'old_policy64':a.array(old,'policy64-recall.f64.npy',orr),
                'flat563':a.array(old,'flat563-recall.f64.npy',orr),
                'retained_incumbent':a.array(old,'retained_incumbent-recall.f64.npy',orr)}
    else:
        truth=tuple(a.array(truthroot,f) for f in ['truth-indptr.i64.npy','truth-indices.i32.npy','truth-weights.f64.npy'])
    assert new.shape==parent.shape==flat563.shape==oldpoints.shape==(nref+Q,dimension)
    return dict(new=new,parent=parent,flat563=flat563,oldpoints=oldpoints,primary=primary,oldroute=oldroute,
                truth=truth,retained=retained_points,legacy_scores=scores,nref=nref,budgets=budgets,seed=seed,
                main=main,local=local,legacy=legacy,mainroot=mainroot,legacyroot=legacyroot)


def full_costs(a,population,name,dimension,data):
    import copy
    key=f'{name}-{dimension}d';nref=data['nref'];main=data['main'];windows=read(data['mainroot']/'window-receipts.json')
    a.bind(data['mainroot']/'window-receipts.json',main['files']['window-receipts.json'])
    parent=main['parent_fit'];locals=[r['fit_and_placement']['fit'] for r in windows]
    old=data['legacy']['full_recipe_costs']
    mapping={'old_fine64':'fine64_refit','old_policy64':'policy64','flat413':'flat413','flat563':'flat563'}
    result={label:copy.deepcopy(old[source]) for label,source in mapping.items()}
    parent_placement=old['flat413']['recorded_full_panel_placement_seconds']
    local_placement=main['sum_placement_seconds']+(data['local']['sum_placement_seconds'] if data['local'] else 0)
    for label,fit_records,levels,passes,support_rows,placement in [
        ('new_fine64',[parent]+locals,1,1,393216,local_placement),
        ('new_policy',[parent]+locals,2,2,655360,parent_placement+local_placement),
        ('parent_restricted64',[parent],1,1,N,parent_placement)]:
        result[label]=dict(fit_row_epochs=sum(f['row_epochs'] for f in fit_records),fit_calls=len(fit_records),
                           fit_schedule_edge_checks=sum(f['directed_edges_after_pruning']*f['epochs'] for f in fit_records),
                           recorded_fit_call_seconds=sum(f['seconds'] for f in fit_records),original_fit_records=fit_records,
                           query_placement_passes=passes,reference_coordinate_levels=levels,route_bytes_per_reference=1,
                           support_coordinate_bytes=support_rows*dimension*4,
                           reference_coordinate_route_bytes=nref*(levels*dimension*4+1),query_coordinate_route_bytes=Q*(levels*dimension*4+1),
                           recorded_full_panel_placement_seconds=placement,isolated_source_search_seconds=None,
                           isolated_end_to_end_wall_seconds=None,source_index_embedding_metadata_bytes=None,
                           joint_new_graph_source_seconds_nonadditive=main['graph_source_seconds'] if label!='parent_restricted64' else 0,
                           joint_new_main_placement_source_seconds_nonadditive=main['placement_source_seconds'] if label!='parent_restricted64' else 0,
                           joint_new_wide_source_seconds_nonadditive=data['local']['source_seconds'] if data['local'] and label!='parent_restricted64' else 0,
                           scope='All inherited413parent and required local fits counted once. Whole-panel shared-host times are observations, not isolated deployment forecasts. Common IDs/indexes/source vectors/metadata excluded from coordinate payload.')
    assert result['new_policy']['fit_row_epochs']==563*N and result['new_policy']['fit_calls']==65
    assert result['flat563']['fit_row_epochs']==563*N and result['flat563']['fit_calls']==1
    if population=='retained':
        from depth_retained_math import NREF as COMMON
        costs=data['legacy_scores'];oldrecord=a.receipt(H/'depth-retained-evaluation-v1'/key)
        for label,source in [('old_policy64','policy64'),('retained_incumbent','retained_incumbent')]:
            result[label]=copy.deepcopy(oldrecord['full_recipe_costs'][source])
        result.pop('old_fine64');result.pop('parent_restricted64')
        for label,cost in result.items():
            if label in ['old_policy64','retained_incumbent']:continue
            cost['original_whole_panel_placement_seconds']=cost.get('recorded_full_panel_placement_seconds')
            cost['recorded_full_panel_placement_seconds']=None;cost['common_panel_only_placement_seconds']=None
            cost['reference_coordinate_route_bytes']=COMMON*(4*dimension*cost['reference_coordinate_levels']+cost['route_bytes_per_reference'])
            cost['scope']='Full inherited fit work unchanged. Payload restricted to common217782 references; timing for this panel alone unmeasured. Retained total historical work remains unknown.'
    return result
