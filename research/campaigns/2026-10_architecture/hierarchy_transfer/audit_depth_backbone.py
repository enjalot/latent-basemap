"""Independent source, fitting, projection, geometry, inference and cost audit."""
import argparse
import math
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now, array_sha
from depth_backbone_math import PREFIX, N, NREF, Q, PANELS, Inputs, columns, original_inputs, evaluation_inputs, bytes_guard
from depth_backbone_math import compact_write as write
from audit_depth_resolution import stage, complete, source_witness
from depth_wide_math import scalar_geometry
from layout import partition, similarity
from scaled_local_maps import fit_window
from projection import project
from report_metric import export
from lossless_bootstrap_storage import load as load_bootstrap


def verify_statistics(a, name, key, folder, record, scores, expected_cols, seed, budgets):
    inf = record['inference']; cols = inf['contrasts']; family_size = len(expected_cols)
    assert [{k: c[k] for k in ['candidate', 'control', 'budget']} for c in cols] == expected_cols
    delta = a.array(folder, 'query-delta.f64.npy', record)
    rep = load_bootstrap(a, folder, record)
    assert delta.shape == (Q, family_size) and rep.shape == (20000, family_size)
    assert inf['bootstrap']['seed'] == seed and inf['bootstrap']['family_size'] == family_size
    bounds = np.quantile(rep, [.025/family_size, 1-.025/family_size], axis=0).T
    rng = np.random.default_rng(seed); draws = 0
    for begin in range(0, 20000, 128):
        sample = rng.integers(Q, size=(min(128, 20000-begin), Q))
        for draw in sorted({0, 127, 128, 9999, 19999}.intersection(range(begin, begin+len(sample)))):
            expected = [math.fsum(delta[sample[draw-begin], j])/Q for j in range(family_size)]
            np.testing.assert_allclose(rep[draw], expected, atol=2e-13, rtol=0); draws += 1
    assert draws == 5; contrasts = []
    for j, c in enumerate(cols):
        b = budgets.index(c['budget'])
        np.testing.assert_array_equal(delta[:, j], scores[c['candidate']][:, b]-scores[c['control']][:, b])
        mean = math.fsum(delta[:, j])/Q; assert abs(mean-c['delta']) < 2e-13
        np.testing.assert_allclose(bounds[j], c['conditional_family_adjusted95_interval'], rtol=0, atol=2e-13)
        assert c['loss_fraction'] == sum(v < -1e-13 for v in delta[:, j])/Q
        assert c['gain_fraction'] == sum(v > 1e-13 for v in delta[:, j])/Q
        contrasts.append(dict(representation=name, dimension=record['dimension'], candidate=c['candidate'], control=c['control'], budget=c['budget'],
                              delta_pp=100*mean, CI_low_pp=100*bounds[j, 0], CI_high_pp=100*bounds[j, 1], query_loss_fraction=c['loss_fraction'], original_family_size=family_size))
    roles = H/'evaluation-panels-v1'/name; rr = complete(a, roles)
    families = a.array(roles, 'query-family.npy', rr); assert len(np.unique(families)) == Q
    assert inf['role_receipt_sha256'] == a.bind(roles/'complete.json')
    cohorts = H/'cohorts-v1'/name; cr = complete(a, cohorts)
    assert cr['role_receipt_sha256'] == a.bind(roles/'complete.json')
    axes = read(cohorts/'labels.json')
    boundary = a.array(H/'static-evaluation-v2'/key, 'query-boundary.bool.npy')
    assert inf['boundary_sha256'] == a.bind(H/'static-evaluation-v2'/key/'query-boundary.bool.npy')
    axes['boundary'] = np.where(boundary, 'boundary', 'interior'); assert set(axes) == set(inf['cohorts'])
    rows = []
    for axis, labels in axes.items():
        labels = np.asarray(labels); groups = inf['cohorts'][axis]; eligible = []
        assert set(groups['groups']) == set(np.unique(labels))
        for label, group in groups['groups'].items():
            mask = labels == label; size = int(mask.sum()); assert size == group['queries'] and group['eligible'] == (size >= 40)
            means = [math.fsum(delta[mask, j])/size for j in range(family_size)]
            np.testing.assert_allclose(group['delta_means'], means, rtol=0, atol=2e-13)
            if size >= 40: eligible.append(means)
            for j, c in enumerate(cols):
                rows.append(dict(representation=name, dimension=record['dimension'], axis=axis, group=label, queries=size, eligible=size >= 40,
                                 candidate=c['candidate'], control=c['control'], budget=c['budget'], delta_pp=100*means[j]))
        assert set(groups['unassessable_groups']) == {k for k, g in groups['groups'].items() if not g['eligible']}
        for field, values in [('eligible_macro', np.mean(eligible, axis=0) if eligible else None), ('worst_eligible', np.min(eligible, axis=0) if eligible else None)]:
            if values is None: assert groups[field] is None
            else: np.testing.assert_allclose(groups[field], values, rtol=0, atol=2e-13)
    return contrasts, rows, draws


def verify_main_placement(a,name,dimension,root,record):
    data=original_inputs(a,name,dimension);parent=data['parent'];owner,pieces=partition(parent,children=64)
    np.testing.assert_array_equal(owner,a.array(root,'owner64.i16.npy',record))
    nn=data['global_neighbors'];labels=owner[nn[:,:15]]
    counts=np.column_stack([(labels//4==w).sum(1) for w in range(16)]);ancestor=counts.argmax(1)
    child=np.column_stack([(labels==4*ancestor[:,None]+k).sum(1) for k in range(4)])
    route=(4*ancestor+child.argmax(1)).astype(np.uint8)
    np.testing.assert_array_equal(route,a.array(root,'route64.u8.npy',record))
    np.testing.assert_array_equal(child[N:],a.array(root,'query-child-votes.i16.npy',record))
    assert data['parent_fit']==record['parent_fit'] and data['parent_receipt_sha256']==record['parent_receipt_sha256']
    windows=read(root/'window-receipts.json');assert len(windows)==64
    points=a.array(root,'per-view64-raw.f32.npy',record);aligned=a.array(root,'aligned-query64.f64.npy',record)
    vectors=np.r_[data['references'],data['queries']];source_checks=[];projection_cells=0;fit_replays=0;all_fits=[]
    alignment_error=0.;aligned_coordinate_error=0.
    for window,w in enumerate(windows):
        guard();assert w['window']==window
        ids=a.array(root,f'w{window:02d}-ids.i32.npy',record);core=a.array(root,f'w{window:02d}-core.i32.npy',record)
        np.testing.assert_array_equal(ids,pieces[window]['ids']);np.testing.assert_array_equal(core,pieces[window]['core'])
        assert array_sha(ids)==w['ids_array_sha256'] and array_sha(core)==w['core_array_sha256']
        positions=np.flatnonzero(route==window).astype(np.int32);assert array_sha(positions)==w['assigned_positions_array_sha256']
        assert len(positions)==w['assigned_rows'] and len(core)==w['core_rows']==4096 and len(ids)==w['training_rows']==6144
        graph_rows=np.unique(np.linspace(0,len(ids)-1,8).astype(int));np.testing.assert_array_equal(graph_rows,w['graph_witness_local_rows'])
        graph_nn=np.asarray(w['graph_witness_nearest'],np.int32);graph_cos=np.asarray(w['graph_witness_cosine'],np.float64)
        source_checks.append(source_witness(data['train'][ids],data['train'][ids[graph_rows]],graph_nn,graph_cos,self_positions=graph_rows))
        gate=w['graph_source_qualification'];assert gate['mean_recall']>=.995 and gate['minimum_recall']>=.98 and gate['max_cosine_discrepancy']<=1e-12
        raw=a.array(root,f'w{window:02d}-raw.f32.npy',record);fr=w['fit_and_placement'];fit=fr['fit'];all_fits.append(fit)
        assert raw.shape==(6144,dimension) and np.isfinite(raw).all() and array_sha(raw)==fr['raw_fit_array_sha256']
        assert fit['rows']==6144 and fit['epochs']==100 and fit['row_epochs']==614400 and fit['negative_range']==6144
        assert fit['negative_sample_rate']==60 and fit['requested_seed']==202610182130+100*dimension+window
        _,alignment=similarity(raw,parent[ids])
        for field in ['scale','rotation','offset']:
            np.testing.assert_allclose(alignment[field],fr['alignment'][field],atol=1e-13,rtol=0)
            alignment_error=max(alignment_error,float(np.max(np.abs(np.asarray(alignment[field])-np.asarray(fr['alignment'][field])))))
        qpositions=positions[positions>=N]
        wanted=alignment['scale']*points[qpositions].astype(np.float64)@np.asarray(alignment['rotation'])+np.asarray(alignment['offset'])
        np.testing.assert_allclose(wanted,aligned[qpositions-N],atol=1e-12,rtol=0)
        if len(qpositions):aligned_coordinate_error=max(aligned_coordinate_error,float(np.max(np.abs(wanted-aligned[qpositions-N]))))
        selected=np.unique(np.linspace(0,len(positions)-1,min(8,len(positions))).astype(int)) if len(positions) else np.empty(0,np.int32)
        np.testing.assert_array_equal(selected,w['placement_witness_relative_positions']);np.testing.assert_array_equal(positions[selected],w['placement_witness_global_positions'])
        if len(positions):
            local_nn=np.asarray(w['placement_witness_nearest'],np.int32);local_cos=np.asarray(w['placement_witness_cosine'],np.float64)
            source_checks.append(source_witness(data['train'][ids],vectors[positions[selected]],local_nn,local_cos))
            gate=w['placement_source_qualification'];assert gate['mean_recall']>=.995 and gate['min_recall']>=.98 and gate['max_score_error']<=1e-12
            actual=project(raw,local_nn,local_cos,batch=3,parallel=False)
            np.testing.assert_array_equal(actual,points[positions[selected]])
            np.testing.assert_array_equal(actual,np.asarray(w['placement_witness_coordinates'],np.float32));projection_cells+=actual.size
            assert fr['placement_canary']['serial_batch3_parallel_batch4_bit_exact'] and fr['placement_canary']['public_single_query_bit_exact']
        assert fr['production_witnesses_bitexact'] and array_sha(points[positions])==fr['projected_array_sha256']
        assert w['full_graph_source_arrays_persisted']==(window==0) and not w['full_placement_source_arrays_persisted']
        if window==0:
            graph_nn=a.array(root,'w00-graph-neighbors.i32.npy',record);graph_cos=a.array(root,'w00-graph-cosine.f64.npy',record)
            assert array_sha(graph_nn)==w['graph_neighbors_array_sha256'] and array_sha(graph_cos)==w['graph_cosine_array_sha256']
            repeated,rf,_,rt=fit_window(parent,ids,graph_nn,graph_cos,dimension,window,100)
            np.testing.assert_array_equal(repeated,raw);assert rt==alignment
            for field,value in fit.items():
                if field!='seconds':assert rf[field]==value
            fit_replays+=1
    assert record['maximum_inflight_windows']==2 and record['source_graph_neighbors']==30 and record['fuzzy_graph_neighbors_including_self']==15
    assert record['local_row_epochs']==sum(f['row_epochs'] for f in all_fits)==150*N
    assert record['total_recipe_row_epochs']==563*N and record['total_recipe_fit_calls']==65 and record['new_local_fits']==64 and record['new_parent_fits']==0
    for field,values in [('sum_local_fit_seconds',[w['fit_and_placement']['fit']['seconds'] for w in windows]),
                          ('sum_placement_seconds',[w['fit_and_placement']['placement_seconds'] for w in windows]),
                          ('graph_source_seconds',[w['graph_source_seconds'] for w in windows]),
                          ('placement_source_seconds',[w['placement_source_seconds'] for w in windows])]:
        assert abs(record[field]-math.fsum(values))<1e-8
    return dict(source_witness_rows=sum(c['rows'] for c in source_checks),source_witnesses=source_checks,
                independent_projection_scalar_cells=projection_cells,full6144row_fit_replays=fit_replays,all64partitions_routes_alignments_verified=True,
                maximum_alignment_parameter_error=alignment_error,maximum_aligned_query_coordinate_error=aligned_coordinate_error)


def verify_wide_placement(a,name,dimension,root,record):
    key=f'{name}-{dimension}d';mainroot=H/(PREFIX+'main-placement-v1')/key;main=complete(a,mainroot)
    assert record['main_receipt_sha256']==a.bind(mainroot/'complete.json')
    owner=a.array(mainroot,'owner64.i16.npy',main);oldroute=a.array(mainroot,'route64.u8.npy',main)
    source=H/'wide-source-v2'/name;sr=complete(a,source);nn=a.array(source,'large-nearest.i32.npy',sr,mmap=True)
    label=owner[nn[:,:15]];ancestor=np.column_stack([(label//4==w).sum(1) for w in range(16)]).argmax(1)
    votes=np.column_stack([(label==4*ancestor[:,None]+child).sum(1) for child in range(4)])
    route=(4*ancestor+votes.argmax(1)).astype(np.uint8)
    np.testing.assert_array_equal(route[:N],oldroute[:N]);np.testing.assert_array_equal(route[NREF:],oldroute[N:])
    np.testing.assert_array_equal(route[N:NREF],a.array(root,'extra-route64.u8.npy',record))
    points=a.array(root,'extra-per-view64-raw.f32.npy',record);assert points.shape==(NREF-N,dimension) and np.isfinite(points).all()
    train=a.array(H/'training-panels-v1'/name,'vectors.f32.npy',mmap=True)
    extra=a.array(H/'wide-roles-v2'/name,'extra-vectors.f32.npy',mmap=True)
    windows=read(root/'window-receipts.json');assert len(windows)==64;checks=[];cells=0
    for window,w in enumerate(windows):
        guard();assert w['window']==window and not w['source_arrays_persisted']
        ids=a.array(mainroot,f'w{window:02d}-ids.i32.npy',main);assert w['ids_sha256']==a.bind(mainroot/f'w{window:02d}-ids.i32.npy')
        positions=np.flatnonzero(route[N:NREF]==window).astype(np.int32)+N
        assert w['extra_references']==len(positions) and array_sha(positions)==w['positions_array_sha256']
        assert array_sha(points[positions-N])==w['projected_array_sha256']
        selected=np.unique(np.linspace(0,len(positions)-1,min(8,len(positions))).astype(int)) if len(positions) else np.empty(0,np.int32)
        np.testing.assert_array_equal(selected,w['witness_relative_positions']);np.testing.assert_array_equal(positions[selected],w['witness_global_positions'])
        if len(positions):
            local_nn=np.asarray(w['witness_nearest'],np.int32);local_cos=np.asarray(w['witness_cosine'],np.float64)
            checks.append(source_witness(train[ids],extra[positions[selected]-N],local_nn,local_cos))
            gate=w['source_qualification'];assert gate['mean_recall']>=.995 and gate['min_recall']>=.98 and gate['max_score_error']<=1e-12
            raw=a.array(mainroot,f'w{window:02d}-raw.f32.npy',main);actual=project(raw,local_nn,local_cos,batch=3,parallel=False)
            np.testing.assert_array_equal(actual,points[positions[selected]-N]);np.testing.assert_array_equal(actual,np.asarray(w['witness_projected_coordinates'],np.float32));cells+=actual.size
            assert w['placement']['canary']['serial_batch3_parallel_batch4_bit_exact'] and w['placement']['canary']['public_single_query_bit_exact']
            assert w['placement']['mixed_placement']['mixed_old_new_serial_parallel_batch_bitexact']
        assert w['placement']['production_witnesses_bitexact']
    assert abs(record['source_seconds']-math.fsum(w['source_seconds'] for w in windows))<1e-8
    assert abs(record['sum_placement_seconds']-math.fsum(w['placement']['seconds'] for w in windows))<1e-8
    assert record['original_prefix_and_queries_reused_from_main'] and record['maximum_inflight_windows']==2 and record['new_fits']==0
    return dict(source_witness_rows=sum(c['rows'] for c in checks),source_witnesses=checks,
                independent_projection_scalar_cells=cells,original_query_prefix_route_identity=True)


def verify_costs(a,population,name,dimension,data,record):
    key=f'{name}-{dimension}d';costs=record['full_recipe_costs'];nref=data['nref'];checks=0
    windows=read(data['mainroot']/'window-receipts.json');nodes=[data['main']['parent_fit']]+[w['fit_and_placement']['fit'] for w in windows]
    for label,selected,levels,passes,support in [('new_fine64',nodes,1,1,393216),('new_policy',nodes,2,2,655360)]+([] if population=='retained' else [('parent_restricted64',nodes[:1],1,1,N)]):
        cost=costs[label]
        expected=dict(fit_row_epochs=sum(f['row_epochs'] for f in selected),fit_calls=len(selected),
                       fit_schedule_edge_checks=sum(f['directed_edges_after_pruning']*f['epochs'] for f in selected),
                       recorded_fit_call_seconds=math.fsum(f['seconds'] for f in selected),query_placement_passes=passes,
                       reference_coordinate_levels=levels,route_bytes_per_reference=1,support_coordinate_bytes=support*dimension*4,
                       reference_coordinate_route_bytes=nref*(4*dimension*levels+1),query_coordinate_route_bytes=Q*(4*dimension*levels+1))
        assert cost['original_fit_records']==selected
        for field,value in expected.items():assert abs(value-cost[field])<=max(1e-9,abs(value)*1e-14),(label,field);checks+=1
        for field in ['isolated_source_search_seconds','isolated_end_to_end_wall_seconds','source_index_embedding_metadata_bytes']:
            assert cost[field] is None;checks+=1
        local_seconds=math.fsum(w['fit_and_placement']['placement_seconds'] for w in windows)+(data['local']['sum_placement_seconds'] if data['local'] else 0)
        parent_seconds=data['legacy']['full_recipe_costs']['flat413']['recorded_full_panel_placement_seconds']
        expected_time=local_seconds if label=='new_fine64' else parent_seconds if label=='parent_restricted64' else parent_seconds+local_seconds
        if population=='retained':
            assert cost['recorded_full_panel_placement_seconds'] is None and cost['common_panel_only_placement_seconds'] is None
            assert abs(cost['original_whole_panel_placement_seconds']-expected_time)<1e-8
        else:assert abs(cost['recorded_full_panel_placement_seconds']-expected_time)<1e-8
        checks+=1
    old=data['legacy']['full_recipe_costs']
    mapping={'old_fine64':'fine64_refit','old_policy64':'policy64','flat413':'flat413','flat563':'flat563'}
    if population=='retained':
        oldcommon=complete(a,H/'depth-retained-evaluation-v1'/key)
        for label,source in [('old_policy64','policy64'),('retained_incumbent','retained_incumbent')]:
            assert costs[label]==oldcommon['full_recipe_costs'][source];checks+=1
        mapping={k:v for k,v in mapping.items() if k in ['flat413','flat563']}
    for label,source in mapping.items():
        for field,value in old[source].items():
            if population=='retained' and field in ['scope','recorded_full_panel_placement_seconds','reference_coordinate_route_bytes']:continue
            assert costs[label][field]==value,(label,field);checks+=1
        if population=='retained':
            assert costs[label]['recorded_full_panel_placement_seconds'] is None and costs[label]['common_panel_only_placement_seconds'] is None
            assert costs[label]['original_whole_panel_placement_seconds']==old[source]['recorded_full_panel_placement_seconds']
            assert costs[label]['reference_coordinate_route_bytes']==nref*dimension*4
    assert costs['new_policy']['fit_row_epochs']==costs['flat563']['fit_row_epochs']==563*N
    assert costs['new_policy']['fit_calls']==65 and costs['flat563']['fit_calls']==1
    return checks


def run(population):
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);a=Inputs();intent=read(H/(PREFIX+'intent-v1.json'));a.bind(H/(PREFIX+'intent-v1.json'))
    for path,digest in intent['prior_bindings'].items():a.bind(path,digest)
    a.bind(H/'campaign-closeout-resource-amendment-v1.json')
    a.bind(H/'depth-backbone-alignment-amendment-v1.json')
    a.bind(H/'depth-backbone-storage-amendment-v1.json')
    prior_names=['depth-resolution-audit-v1',PREFIX+'qualification-v3',PREFIX+'storage-qualification-v1']
    if population=='wide':prior_names.extend(['depth-wide-audit-v1',PREFIX+'main-audit-v2'])
    if population=='retained':prior_names.extend(['depth-retained-audit-v1',PREFIX+'main-audit-v2'])
    for name in prior_names:
        root,summary,_=stage(a,name);a.bind(root/'bindings.json',summary['bindings_sha256'])
        for path,digest in read(root/'bindings.json').items():a.bind(path,digest)
    placementroot,placement,pt=stage(a,PREFIX+('wide' if population=='wide' else 'main')+'-placement-v1')
    root,summary,et=stage(a,PREFIX+population+'-evaluation-v2')
    expected={(n,d) for n in (['openalex'] if population=='retained' else PANELS) for d in [2,3]}
    assert len(summary['cases'])==len(expected) and {(c['name'],c['dimension']) for c in summary['cases']}==expected
    resources=[]
    for label,terminal,cap in [('placement',pt,24),('evaluation',et,8)]:
        resource=terminal['resources'];assert resource['peak_group_RSS_bytes']<=cap*2**30 and resource['minimum_available_host_bytes']>=16*2**30
        assert min(resource['minimum_free_bytes'].values())>=150*2**30 and resource['peak_GPU_bytes']<=30e9 and resource['last_allocated_campaign_bytes']<=80*2**30
        resources.append(dict(stage=label,seconds=terminal['seconds'],resources=resource))
    for path,digest in summary['stage_bindings'].items():a.bind(path,digest)
    contrasts=[];cohorts=[];costs=[];transitions=[];coverage_rows=[];motion_rows=[];checks=[]
    for case in summary['cases']:
        guard();name=case['name'];dimension=case['dimension'];key=f'{name}-{dimension}d';folder=root/key
        a.bind(folder/'complete.json',case['receipt_sha256']);record=complete(a,folder)
        placement_case=next(c for c in placement['cases'] if c['name']==name and c['dimension']==dimension)
        a.bind(placementroot/key/'complete.json',placement_case['receipt_sha256']);pr=complete(a,placementroot/key)
        if population=='main':source_checks=verify_main_placement(a,name,dimension,placementroot/key,pr)
        elif population=='wide':source_checks=verify_wide_placement(a,name,dimension,placementroot/key,pr)
        else:source_checks=dict(inherited_main_whole_audit=True,source_witness_rows=0,independent_projection_scalar_cells=0)
        data=evaluation_inputs(a,population,name,dimension);nref=data['nref'];budgets=data['budgets'];truth=data['truth']
        scores={label:a.array(folder,label+'-recall.f64.npy',record) for label in record['full_recipe_costs']}
        direct=[('new_fine64',data['new'],data['primary']),('flat413',data['parent'],None),('flat563',data['flat563'],None)]
        direct+=([('retained_incumbent',data['retained'],None)] if population=='retained' else [('parent_restricted64',data['parent'],data['primary']),('old_fine64',data['oldpoints'],data['oldroute'])])
        geometry=[]
        for label,points,route in direct:geometry.append(dict(arm=label,**scalar_geometry(points,route,truth,scores[label],nref=nref,budgets=budgets)))
        for label,values in data['legacy_scores'].items():np.testing.assert_array_equal(values,scores[label])
        np.testing.assert_array_equal(scores['new_policy'][:,0],scores['new_fine64'][:,0]);np.testing.assert_array_equal(scores['new_policy'][:,1:],scores['flat413'][:,1:])
        ip,ids,weights=truth
        expected_coverage=np.asarray([math.fsum(float(w) for idx,w in zip(ids[ip[q]:ip[q+1]],weights[ip[q]:ip[q+1]]) if data['primary'][idx]==data['primary'][nref+q])/15 for q in range(Q)])
        for label in record['source_coverage_means']:
            actual=a.array(folder,label+'-coverage.f64.npy',record);np.testing.assert_allclose(actual,expected_coverage,atol=1e-13,rtol=0)
            assert abs(record['source_coverage_means'][label]-math.fsum(actual)/Q)<2e-13
            assert np.all(scores[label]<=actual[:,None]+1e-13)
            for j,b in enumerate(budgets):
                recall=math.fsum(scores[label][:,j])/Q;outside=1-math.fsum(actual)/Q;inside=math.fsum(actual-scores[label][:,j])/Q
                assert abs(recall+outside+inside-1)<2e-13
                coverage_rows.append(dict(representation=name,dimension=dimension,arm=label,budget=b,outside_view_loss_percent=100*outside,inside_view_miss_percent=100*inside,recall_percent=100*recall))
        for label in ['new_policy','old_policy64']:
            for j,t in enumerate(record['transitions'][label]):
                diff=scores[label][:,j+1]-scores[label][:,j]
                assert t['from_budget']==budgets[j] and t['to_budget']==budgets[j+1]
                assert abs(t['mean_delta']-math.fsum(diff)/Q)<2e-13 and t['loss_fraction']==sum(v<-1e-13 for v in diff)/Q
                np.testing.assert_allclose(t['quantiles'],np.quantile(diff,[0,.05,.5,.95,1]),atol=2e-13,rtol=0)
                transitions.append(dict(representation=name,dimension=dimension,policy=label,from_budget=budgets[j],to_budget=budgets[j+1],delta_pp=100*t['mean_delta'],query_loss_fraction=t['loss_fraction']))
        training=a.array(H/'backbone-hierarchy-flat-v1'/key,'flat413-long.f32.npy');raw=training.astype(np.float64);center=raw.mean(0)
        radius=math.sqrt(math.fsum(np.sum((raw-center)**2,axis=1))/N)
        aligned=a.array(data['mainroot'],'aligned-query64.f64.npy',data['main'])
        motion=np.sqrt(np.sum((aligned-data['parent'][nref:].astype(np.float64))**2,axis=1))/radius
        stored=a.array(folder,'query-motion.f64.npy',record);np.testing.assert_allclose(stored,motion,atol=2e-13,rtol=0)
        assert abs(record['query_motion']['parent_training_RMS_radius']-radius)<2e-13
        np.testing.assert_allclose(record['query_motion']['quantiles_0_50_90_95_100'],np.quantile(motion,[0,.5,.9,.95,1]),atol=2e-13,rtol=0)
        motion_rows.append(dict(representation=name,dimension=dimension,parent_training_RMS_radius=radius,median=float(np.median(motion)),p90=float(np.quantile(motion,.9)),p95=float(np.quantile(motion,.95)),maximum=float(motion.max())))
        cr,co,draws=verify_statistics(a,name,key,folder,record,scores,columns(population),data['seed'],budgets);contrasts.extend(cr);cohorts.extend(co)
        cost_checks=verify_costs(a,population,name,dimension,data,record)
        costs.extend(dict(representation=name,dimension=dimension,recipe=label,**cost) for label,cost in record['full_recipe_costs'].items())
        for label,values in scores.items():np.testing.assert_allclose(record['score_means'][label],[math.fsum(values[:,j])/Q for j in range(len(budgets))],atol=2e-13,rtol=0)
        assert record['legacy_scores_bitexact'] and record['new_policy_broad_scores_equal_parent413_by_construction'] and not record['fresh_query_access']
        checks.append(dict(case=key,source_and_fit_checks=source_checks,independent_geometry=geometry,independent_bootstrap_draws=draws,independent_cost_cells=cost_checks))
        write(out/'progress.json',dict(status='strong_backbone_whole_audit',utc=now(),complete=len(checks),total=len(expected)))
    assert len(contrasts)==len(expected)*len(columns(population))
    outputs={'all-contrasts.csv':contrasts,'all-cohorts.csv':cohorts,'view-loss-components.csv':coverage_rows,'all-transitions.csv':transitions,'all-query-motion.csv':motion_rows}
    for filename,values in outputs.items():export(out/filename,values)
    write(out/'all-costs.json',costs);write(out/'case-checks.json',checks);write(out/'bindings.json',a.bindings)
    write(out/'summary.json',dict(status='complete',utc=now(),seconds=time.monotonic()-tick,population=population,cases=len(expected),
                                  contrasts=len(contrasts),cohort_rows=len(cohorts),full_recipe_costs=len(costs),transition_rows=len(transitions),coverage_rows=len(coverage_rows),
                                  independent_geometry_cells=sum(g['score_cells'] for c in checks for g in c['independent_geometry']),
                                  independent_source_rows=sum(c['source_and_fit_checks']['source_witness_rows'] for c in checks),
                                  independent_projection_scalar_cells=sum(c['source_and_fit_checks']['independent_projection_scalar_cells'] for c in checks),
                                  full_fit_replays=sum(c['source_and_fit_checks'].get('full6144row_fit_replays',0) for c in checks),
                                  independent_bootstrap_draws=sum(c['independent_bootstrap_draws'] for c in checks),resources=resources,
                                  files={p.name:sha(p) for p in out.iterdir() if p.name in outputs or p.name in ['all-costs.json','case-checks.json']},
                                  bindings_sha256=sha(out/'bindings.json'),verified_bindings=len(a.bindings),artifact_bytes=bytes_guard(),
                                  scope='Whole frozen population study, including all source witnesses, costs, cohorts and comparisons. Exposed development queries; not fresh confirmation or production promotion.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--population',choices=['main','wide','retained'],required=True)
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):run(p.parse_args().population)

