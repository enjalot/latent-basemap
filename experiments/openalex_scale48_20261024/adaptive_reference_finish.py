"""Freeze a selected reference tree before routing any independent query."""
from .common import *
from .public_source import Source
from .anchors4m import ExactAnchors
from experiments.openalex_windows_20261024.prepare import setup
from experiments.openalex_windows_20261024.scale_atlas import vote_owner
from experiments.openalex_windows_20261024.scale_geometry import Rectangles
from types import SimpleNamespace
import numpy as np
import time
import sys
import copy


def run(registration,arm):
    start=time.monotonic();rp=Path(registration);reg=read(rp);assert arm in reg['arms']
    name=reg['names'][arm];dp=ROOT/'data/adaptive-reference-drafts'/name/'draft.json';draft=read(dp)
    assert draft['status']=='complete' and draft['registration']==bind(rp)
    for b in draft['arrays'].values():assert bind(b['path'])==b
    fp=Path(draft['parent_fit']['path']);assert bind(fp)==draft['parent_fit'];parent=read(fp)
    oldp=read(parent['partition']['path']);assert bind(parent['partition']['path'])==parent['partition']
    n=parent['reference_count'];world=np.load(draft['arrays']['coordinates']['path'],mmap_mode='r')
    owner=np.load(draft['arrays']['reference_owner']['path']);ancestors=np.load(draft['arrays']['ancestor']['path'])
    original_anchors=np.load(parent['query_source15']['path']);assert bind(parent['query_source15']['path'])==parent['query_source15']
    qo=vote_owner(owner[original_anchors]);np.testing.assert_array_equal(vote_owner(owner[original_anchors[::-1]]),qo[::-1])
    oldowners=np.load(oldp['owner']['path']);np.testing.assert_array_equal(ancestors[qo],oldowners[n:])
    source=Source('openalex-denseon');ids=np.load(oldp['ids']['path']);rid=ids[:n]
    np.testing.assert_array_equal(rid,source.arrays(parent['reference_role'])[1][:n])
    np.testing.assert_array_equal(ids[n:],source.arrays('dev_queries')[1])
    x=source.vectors(parent['reference_role'],np.arange(n),normalize=True);queries=source.vectors('dev_queries',normalize=True)
    torch=setup();chooser=SimpleNamespace(torch=torch,tie_fallback_rows=0);anchors=np.empty((4096,15),np.int32);witnesses=[]
    for cell in np.unique(qo):
        refs=np.flatnonzero(owner==cell);refs=refs[np.argsort(rid[refs],kind='stable')];take=np.flatnonzero(qo==cell)
        assert len(refs)>=16;tx=torch.from_numpy(x[refs]).cuda()
        def search(rr):
            block=queries[rr];pad=block[np.minimum(np.arange(256),len(block)-1)]
            with torch.inference_mode():
                sim=torch.from_numpy(pad).cuda()@tx.T;chosen,values=ExactAnchors.choose(chooser,sim)
                return refs[chosen[:len(rr)].cpu().numpy()],values[:len(rr)].cpu().numpy(),sim
        for begin in range(0,len(take),256):
            rows=take[begin:begin+256];chosen,values,sim=search(rows);anchors[rows]=chosen
            if len(witnesses)<4:
                full=sim[0].sort(descending=True,stable=True)
                np.testing.assert_array_equal(chosen[0],refs[full.indices[:15].cpu().numpy()])
                scalar=x[refs].astype(np.float64)@queries[rows[0]].astype(np.float64)
                pos=np.searchsorted(np.sort(refs),chosen[0])
                expected=np.sum(x[chosen[0]].astype(np.float64)*queries[rows[0]].astype(np.float64),axis=1)
                error=float(abs(expected-values[0]).max());assert error<2e-6
                assert int(np.count_nonzero(scalar>values[0,-1]+2e-6))<15
                np.testing.assert_array_equal(search(rows[::-1])[0],chosen[::-1])
                np.testing.assert_array_equal(search(rows[:1])[0][0],chosen[0])
                witnesses.append(dict(query=int(rows[0]),cell=int(cell),full_stable_sort=True,fp64_error=error,request_replay_bitwise=True))
        del tx
    assert (owner[anchors]==qo[:,None]).all();qcenter=np.asarray(world[anchors[:,0]])
    out=ROOT/'partitions'/name;out.mkdir(parents=True);p=copy.deepcopy(oldp)
    for key,value in [('owner',np.r_[owner,qo].astype(np.int32)),('initial',np.vstack([world,qcenter]))]:
        path=out/(key+'.npy');np.save(path,value);p[key]=bind(path)
    p.update(name=name,method='reference_multilevel_best_basis',lower=draft['arrays']['lower'],upper=draft['arrays']['upper'],
        parent_owner=draft['arrays']['ancestor'],geometry=draft['geometry'],realized_leaves=draft['realized_leaves'],
        parent_partition=parent['partition'],reference_only_selection=True,query_owner_rule='Majority selected-child membership of frozen original-parent source15 anchors; nearest-anchor tie break. Applied only after reference tree and coordinates freeze.',
        initial_query_coordinates_only_for_independent_insertion=True,registration=bind(rp),draft=bind(dp),created_utc=now())
    pf=out/'partition.json';write(pf,p);geo=Rectangles(p)
    np.testing.assert_array_equal(geo.route(world)[0][:,1],owner);np.testing.assert_array_equal(geo.route(qcenter)[0][:,1],qo)
    oldworld=np.load(parent['coordinates']['path'],mmap_mode='r');oldinitial=np.load(oldp['initial']['path'],mmap_mode='r')
    audit=Rectangles(oldp).audit(np.vstack([oldworld,oldinitial[n:]]),np.vstack([world,qcenter]))
    assert audit['finite'] and audit['ownership_violations']==audit['outside_original_bounds']==0
    counts=np.bincount(owner);oldcounts=np.bincount(oldowners[:n]);loading=dict(mean=float(counts[qo].mean()),parent_mean=float(oldcounts[oldowners[n:]].mean()))
    loading['ratio']=loading['mean']/loading['parent_mean']
    fitout=ROOT/'fits'/name;fitout.mkdir();np.save(fitout/'query_source15.i32.npy',anchors)
    write(fitout/'fit.json',dict(status='complete',name=name,parent=bind(fp),partition=bind(pf),coordinates=draft['arrays']['coordinates'],
        local=draft['arrays']['coordinates'],local_coordinates_are_world=True,query_source15=bind(fitout/'query_source15.i32.npy'),
        reference_count=n,fitted_rows=n,reference_role=parent['reference_role'],query_count=4096,query_offset=n,panel=parent['panel'],dimension=2,
        query_interactions=False,all_evaluated_queries_fitted=False,query_rows_in_affinities=0,query_rows_in_repulsion=0,
        query_rows_in_partition_fit=0,query_rows_in_selection=0,evaluation_truth_used=False,additional_optimizer_updates=0,
        engine='Reference-only multilevel source-coverage splits plus quantized best-basis loading allocation',
        mode='All references fitted; hierarchy selected from references only, then all4096 queries routed and inserted independently.',
        original_512_owners_preserved=True,containment=audit,query_loaded_references=loading,decision=draft['decision'],
        source_statistics=draft['source_statistics'],draft=bind(dp),source_anchor_witnesses=witnesses,
        qualification=draft['qualification'],registration=bind(rp),source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    source.close();print('REFERENCE ADAPTIVE FROZEN',name,p['realized_leaves'],loading,flush=True)


if __name__=='__main__':run(*sys.argv[1:])
