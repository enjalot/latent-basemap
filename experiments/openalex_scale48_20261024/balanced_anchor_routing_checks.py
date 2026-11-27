"""Independent literal incidence, objective and gradient fixtures for R44."""
import math
import numpy as np
from . import balanced_anchor_routing_core as core
from . import bulk_window_routing as previous


def rejected(function):
    try:function()
    except (AssertionError,ValueError,IndexError):return
    raise AssertionError('invalid fixture accepted')


def literal_value(selected,p,hist,tau):
    cells=sorted(map(int,selected))
    return .25*math.fsum(float(p[c]) for c in cells)+.75*math.fsum(
        math.log1p(math.fsum(float(row[c]) for c in cells)/tau) for row in hist)/(15*math.log1p(1/tau))


def core_oracles():
    rng=np.random.default_rng(44025);incidence_rows=gradients=objectives=routes=accepted=0
    for mode in [0,1]:
        nodes=previous.qualification.fixture(4);lo=np.c_[np.arange(4),np.zeros(4)].astype(float);hi=lo+1
        refs=[];owners=[]
        for owner in range(4):
            for q in range(4):
                for f in (range(4) if mode==0 else [0,3]):
                    point=lo[owner]+[.5*(q&1)+.0625+.25*(f&1),.5*(q>>1)+.0625+.25*(f>>1)]
                    for _ in range(1+(owner+q+f)%3):refs.append(point);owners.append(owner)
        refs=np.array(refs);owners=np.array(owners,np.int32)
        coarse=core.parent.parent.refine(nodes,refs,owners,lo,hi);fine=core.parent.refine(coarse,refs)
        prepared=core.prepare(fine);prepared_coarse=core.prepare(coarse)
        pop=fine['populations'];owner=fine['cell_owner'];nf=len(pop);trainowner=np.arange(32,dtype=np.int32)%4
        anchors=np.array([rng.choice(24,15,replace=False) for _ in refs],np.int32)
        fine.update(core.parent.inverted_counts(anchors,fine['reference_cell'],32,nf))
        coarse.update(core.parent.inverted_counts(anchors,coarse['reference_cell'],32,len(coarse['populations'])))
        for trial in range(8):
            query=np.r_[rng.choice(24,14,replace=False),31].astype(np.int32)
            hist=core.anchor_histograms(fine,query,trainowner,owner,pop)
            expected=np.zeros_like(hist)
            for a,anchor in enumerate(query):
                rows=[r for r in range(len(refs)) if anchor in anchors[r]]
                if rows:
                    for r in rows:expected[a,int(fine['reference_cell'][r])]+=1/len(rows)
                else:
                    rows=[r for r in range(len(refs)) if int(owner[fine['reference_cell'][r]])==int(trainowner[anchor])]
                    for r in rows:expected[a,int(fine['reference_cell'][r])]+=1/len(rows)
            np.testing.assert_allclose(hist,expected,rtol=0,atol=2e-14);incidence_rows+=15
            p,h,_=core.source_context(fine,query,trainowner,owner,pop)
            cp,ch,_=core.source_context(coarse,query,trainowner,coarse['cell_owner'],coarse['populations'])
            np.testing.assert_allclose(hist.mean(0),h,rtol=0,atol=2e-14)
            base=np.flatnonzero(np.isin(owner,[0,1] if trial%2 else [0,2,3])).astype(np.int32)
            mandatory=np.flatnonzero(owner==0).astype(np.int32)
            for tau in [.1,1.]:
                z=rng.uniform(.1,.9,nf);coverage=hist@z
                gradient=core.coverage_gradient(p,hist,coverage,tau)
                def continuous(v):
                    return .25*float(p@v)+.75*float(np.log1p((hist@v)/tau).mean())/math.log1p(1/tau)
                for c in range(nf):
                    delta=np.zeros(nf);delta[c]=1e-5
                    numerical=(continuous(z+delta)-continuous(z-delta))/(2e-5)
                    np.testing.assert_allclose(gradient[c],numerical,rtol=1e-7,atol=2e-10);gradients+=1
                for selected in [mandatory,base,np.arange(nf,dtype=np.int32),base[::-1]]:
                    actual,_=core.coverage_value(selected,p,hist,tau)
                    np.testing.assert_allclose(actual,literal_value(selected,p,hist,tau),rtol=0,atol=2e-15);objectives+=1
                selected,stats,history=core.balanced_allocate(prepared,p,hist,pop,owner,0,base,mandatory,tau)
                again,stats2,history2=core.balanced_allocate(prepared,p,hist,pop,owner,0,base,mandatory,tau)
                np.testing.assert_array_equal(selected,again);assert stats==stats2 and history==history2
                assert all(b>a for a,b in zip(history,history[1:])) and stats['accepted_steps']==len(history)-1
                assert 1<=stats['attempted_steps']<=3 and np.isin(mandatory,selected).all()
                assert int(pop[selected].sum())<=int(pop[base].sum())
                assert len(core.bulk.exact_cover(fine['tree'],selected))<=8
                np.testing.assert_allclose(stats['proxy_after'],literal_value(selected,p,hist,tau),rtol=0,atol=2e-15)
                accepted+=stats['accepted_steps']
            controls={}
            for arm in core.ARMS[:3]:
                selected=base
                if arm=='priced_fine075_replay':
                    selected,_=core.parent.allocate(prepared,.25*p+.75*h,pop,owner,0,base,base)
                cover=core.bulk.exact_cover(fine['tree'],selected);payload=int(pop[selected].sum())
                full=[o for o in np.unique(owner[selected]) if np.isin(np.flatnonzero(owner==o),selected).all()]
                count=int(np.isin(trainowner[query],full).sum())
                controls[arm]=dict(marked_leaves=selected,loaded_leaves=selected,window_nodes=cover,
                    marked_anchor_count=count,covered_anchor_count=count,loaded_references=payload,
                    marked_reference_count=payload,extra_reference_count=0,request_count=len(cover),
                    cost_proxy=payload+len(refs)/4*len(cover),target_met=count>=12,overfetch_fallback=False,
                    selected_score_mass=.5,complete_original_owner_count=len(full),touched_original_owner_count=len(np.unique(owner[selected])))
            args=(fine,coarse,prepared,prepared_coarse,trainowner[query],0,controls,p,h,cp,ch,hist,len(refs)/4)
            result,work=core.route(*args);again,work2=core.route(*args);assert work==work2
            for arm,value in result.items():
                for k,v in value.items():np.testing.assert_array_equal(v,again[arm][k])
                assert value['loaded_references']<=int(pop[base].sum()) and value['request_count']<=8
                np.testing.assert_array_equal(core.bulk.covered_leaves(fine['tree'],value['window_nodes']),np.sort(value['loaded_leaves']))
                if arm in controls:
                    for k,v in value.items():np.testing.assert_array_equal(v,controls[arm][k])
            routes+=1
        for tau in [.1,1.]:
            selected,stats,history=core.balanced_allocate(prepared,p,hist,pop,owner,0,mandatory,mandatory,tau)
            np.testing.assert_array_equal(selected,mandatory);assert stats['grid_calls']==0 and stats['accepted_steps']==0
        rejected(lambda:core.anchor_histograms(fine,np.zeros(15,np.int32),trainowner,owner,pop))
        rejected(lambda:core.anchor_histograms(fine,query.astype(float),trainowner,owner,pop))
        rejected(lambda:core.anchor_histograms(fine,query+32,trainowner,owner,pop))
        rejected(lambda:core.anchor_histograms(fine,query,trainowner,owner,np.zeros_like(pop)))
        rejected(lambda:core.balanced_allocate(prepared,p,hist*2,pop,owner,0,base,base,.1))
        rejected(lambda:core.balanced_allocate(prepared,p*2,hist,pop,owner,0,base,base,.1))
        rejected(lambda:core.balanced_allocate(prepared,p,hist,pop,owner,0,base,base,0.))
        rejected(lambda:core.balanced_allocate(prepared,p,np.full_like(hist,np.nan),pop,owner,0,base,base,.1))
    assert accepted>0
    return dict(literal_anchor_histogram_rows=incidence_rows,zero_degree_fallback_in_every_fixture=True,
        independent_continuous_gradient_coordinates=gradients,literal_objective_unions=objectives,
        full_eight_policy_fixtures=routes,accepted_monotone_updates=accepted,mandatory_only_cases=4,
        invalid_inputs_rejected=16,deterministic_replay_and_hard_bounds_verified=True)
