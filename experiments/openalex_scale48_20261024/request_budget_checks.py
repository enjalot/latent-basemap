"""Literal tiny-forest enumeration for explicit request resource states."""
from . import request_budget_core as core
from . import qualify_exact_coalescing_core as tiny
from itertools import product
import math
import numpy as np


def fixture(populations=None):
    tree,masks=tiny.fixture(((None,None),((None,None),(None,None))),populations if populations is not None else [2,3,5,7,11,13])
    for i,node in enumerate(tree['nodes']):
        node['leaf_owner']=None
    for leaf,node in enumerate(tree['leaf_nodes']):tree['nodes'][node]['leaf_owner']=leaf
    tree.update(order=np.arange(len(tree['nodes'])),subtree_leaves=np.array([int(m).bit_count() for m in masks]))
    return dict(tree=tree,populations=tree['populations'],cell_owner=np.repeat(np.arange(3),2),original_owner_nodes=np.array([1,5,8])),masks


def run():
    rng=np.random.default_rng(55026);states_checked=0;mask_checks=0;allocation_checks=0
    for population_mode in [0,1]:
        fine,masks=fixture([1]*6 if population_mode==0 else None);tree=fine['tree'];prepared=core.prepare(fine)
        for mode in range(12):
            scores=rng.integers(0,11,6).astype(float)/32 if mode<6 else rng.random(6)
            if mode==0:scores[:]=0
            if mode==1:scores[2:4]=0
            for mandatory in range(3):
                owners=[o for o in range(3) if o!=mandatory];choices=[tiny.all_covers(tree,int(fine['original_owner_nodes'][o])) for o in owners]
                literal=[]
                for parts in product(*choices):
                    cover=sum(parts,());mask=sum(masks[n] for n in cover)
                    cells=[j for j in range(6) if mask>>j&1]
                    literal.append((len(cover),sum(int(fine['populations'][j]) for j in cells),math.fsum(float(scores[j]) for j in cells)))
                prices=np.array([0.,1/64,1/8,1.,4.])
                chosen,loads,objectives,active=core.forest_request_grid(**prepared,scores=scores,mandatory=mandatory,payload_prices=prices)
                reverse=core.forest_request_grid(**prepared,scores=scores,mandatory=mandatory,payload_prices=prices[::-1])
                for got,want in zip([chosen,loads,objectives],reverse[:3]):np.testing.assert_array_equal(got,want[::-1])
                assert active==sum(scores[fine['cell_owner']==o].sum()>0 for o in owners)
                for pi,price in enumerate(prices):
                    for requests in range(8):
                        options=[(value-price*payload,-payload) for k,payload,value in literal if k==requests]
                        if not options:
                            assert loads[pi,requests]==-1 and np.isneginf(objectives[pi,requests]);continue
                        best=max(options);np.testing.assert_allclose(objectives[pi,requests],best[0],rtol=0,atol=3e-14)
                        if mode<6:assert loads[pi,requests]==-best[1]
                        selected=[]
                        for o in range(3):
                            for bit in range(2):
                                if int(chosen[pi,requests,o])>>bit&1:selected.append(2*o+bit)
                        assert not any(fine['cell_owner'][selected]==mandatory)
                        assert loads[pi,requests]==int(fine['populations'][selected].sum())
                        value=math.fsum(float(scores[j]) for j in selected)-price*int(loads[pi,requests])
                        np.testing.assert_allclose(value,objectives[pi,requests],rtol=0,atol=3e-14)
                        states_checked+=1;mask_checks+=1
                selected=np.flatnonzero(fine['cell_owner']!=((mandatory+2)%3)).astype(np.int32)
                cover=core.bulk.exact_cover(tree,selected)
                anchors=np.resize(np.array([0,1,2]),15);control=core.outcome(fine,selected,cover,scores,anchors,mandatory,1.)
                controls={a:control for a in core.CONTROLS}
                result,detail=core.allocate_all(fine,prepared,scores,mandatory,controls)
                replay,rdetail=core.allocate_all(fine,prepared,scores,mandatory,dict(reversed(list(controls.items()))))
                assert detail==rdetail
                for arm,(selected,cover) in result.items():
                    np.testing.assert_array_equal(selected,replay[arm][0]);np.testing.assert_array_equal(cover,replay[arm][1])
                    assert len(cover)<=detail[arm]['request_cap'] and fine['populations'][selected].sum()<=control['loaded_references']
                    assert np.isin(np.flatnonzero(fine['cell_owner']==mandatory),selected).all()
                    assert detail[arm]['selected_utility']>=detail[arm]['incumbent_utility'];allocation_checks+=1
                assert detail['request_cap2_dense']['selected_utility']>=detail['request_cap2_sparse']['selected_utility']
                assert detail['request_cap8_dense']['selected_utility']>=detail['request_cap2_dense']['selected_utility']
    fine,_=fixture();prepared=core.prepare(fine);mandatory=0;scores=np.ones(6)/6;selected=np.array([0,1],np.int32)
    control=core.outcome(fine,selected,core.bulk.exact_cover(fine['tree'],selected),scores,np.zeros(15,int),0,1.)
    controls={a:control for a in core.CONTROLS};out,detail=core.allocate_all(fine,prepared,scores,0,controls)
    for arm,(selected,cover) in out.items():
        np.testing.assert_array_equal(selected,[0,1]);assert detail[arm]['remaining_payload']==0
    for bad in [np.full(6,np.nan),np.full(6,-1.),np.ones(5)]:tiny.rejects(lambda bad=bad:core.allocate_all(fine,prepared,bad,0,controls))
    tiny.rejects(lambda:core.allocate_all(fine,prepared,scores,9,controls))
    return dict(independent_exact_request_price_states=states_checked,literal_selected_payload_and_objective_checks=mask_checks,
        allocation_guard_and_incumbent_checks=allocation_checks,zero_mass_and_zero_remaining_cases=True,
        exact_binary_fraction_ties_checked=True,reversed_price_and_control_order_determinism=True,malformed_input_rejections=4)
