"""Independent exhaustive memberships and fractional-tie score witnesses."""
from .common import *
from .query_halo_core import envelope
from .query_lines_core import improve
from experiments.openalex_windows_20261024.query_geometry_core import full_scores,distance
from scipy.spatial import cKDTree
import numpy as np


def run():
    rng=np.random.default_rng(20261025);records=[]
    for seed in range(12):
        points=rng.normal(size=(240,2));points=np.vstack([points,np.full((20,2),[1.,0.])])
        if seed%3==0:points[:35]=0
        center=rng.normal(size=2)*.1;radius=[0.,.03,.3,1.][seed%4]
        scale=[1e-5,1.,1e5][seed%3];shift=np.array([1e6,-1e6]) if seed%2 else np.zeros(2)
        points=points*scale+shift;center=center*scale+shift;radius*=scale
        positive=rng.choice(len(points),15,replace=False)
        candidates,meta=envelope(points,cKDTree(points),center,radius,positive)
        angles=np.arange(128)*2*np.pi/128
        locations=np.vstack([center,center+radius*np.c_[np.cos(angles),np.sin(angles)],
                             center+.5*radius*np.c_[np.cos(angles),np.sin(angles)]])
        d=distance(points,locations);cutoff=np.partition(d,14,axis=1)[:,14]
        inside=np.zeros(len(points),bool);inside[candidates]=True
        assert not ((d<=cutoff[:,None])&~inside[None,:]).any()
        np.testing.assert_array_equal(full_scores(points,locations,points[positive]),
                                      full_scores(points[candidates],locations,points[positive]))
        records.append(dict(seed=seed,positions=len(locations),references=len(points),**meta))
    # Full cutoff ties, including more than k coincident references, stay in
    # the candidate set. The positive list is never a surrogate for the ties.
    points=np.vstack([np.zeros((40,2)),np.ones((30,2))*5])
    indices,_=envelope(points,cKDTree(points),np.zeros(2),0,np.arange(15))
    assert len(indices)==40
    np.testing.assert_array_equal(full_scores(points[indices],np.zeros((1,2)),points[:15]),[.375])
    # A query inside its immutable tile can be displaced away from ghost
    # competitors. Its owner-only objective is already saturated at one.
    owner=np.c_[np.full(15,.90),np.linspace(-.015,.015,15)]
    ghosts=np.c_[np.full(20,1.001),np.linspace(-.01,.01,20)]
    points=np.vstack([owner,ghosts,[[10.,10.],[-10.,-10.]]])
    center=np.array([.98,0.]);radius=.08;lower=np.array([0.,-.1]);upper=np.array([np.nextafter(1.,0.),.1])
    indices,meta=envelope(points,cKDTree(points),center,radius,np.arange(15))
    local,_,_=improve(owner,owner,center,center,radius,lower,upper)
    halo,_,_=improve(points[indices],owner,center,center,radius,lower,upper)
    np.testing.assert_array_equal(local[-1],center)
    before=full_scores(points,local[-1:],owner)[0];after=full_scores(points,halo[-1:],owner)[0]
    assert after>before and after==1
    np.testing.assert_array_equal(full_scores(points,halo,owner),full_scores(points[indices],halo,owner))
    # Candidate envelopes preserve an optimizer's top-k objective on ordinary
    # and duplicate fixtures; full-reference witnesses check every checkpoint.
    optimizer=[]
    for seed in range(6):
        rng=np.random.default_rng(seed);points=rng.normal(size=(200,2));points[:15]*=.1
        if seed%2:points[15:40]=points[0]
        center=np.zeros(2);radius=.2;positive=np.arange(15)
        ids,_=envelope(points,cKDTree(points),center,radius,positive)
        coords,scores,_=improve(points[ids],points[positive],center,center,radius,[-1.,-1.],[1.,1.])
        np.testing.assert_array_equal(full_scores(points,coords,points[positive]),scores)
        optimizer.append(dict(seed=seed,candidates=len(ids),global_proxy=scores.tolist()))
    path=ROOT/'reports/query-halo-qualification-v1.json'
    immutable(path,dict(status='passed',core=bind(Path(__file__).with_name('query_halo_core.py')),
        reused_line_core=bind(Path(__file__).with_name('query_lines_core.py')),
        original_line_qualification=bind(ROOT/'reports/query-lines-qualification-v1.json'),
        full_top15_membership_and_fractional_scores=records,complete_duplicate_boundary=True,
        ghost_fixture=dict(before=float(before),after=float(after),owner_coordinates_unchanged=True,
                           query_inside_original_tile=True,candidate_envelope=meta),
        full_reference_optimizer_witnesses=optimizer,
        proof='For every query withinr ofcenter,k original center-neighbors are withinD+r; all references outsideD+2r are farther. Thus the entire topk including ties is contained. Added source positives preserve the line-core input contract. No claim of full-rank equivalence outside topk.',
        source=bind(Path(__file__)),completed_utc=now()))
    print('Query halo qualification passed',len(records),len(optimizer))


if __name__=='__main__':run()
