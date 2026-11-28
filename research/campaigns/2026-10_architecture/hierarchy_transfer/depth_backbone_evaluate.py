"""All frozen stronger-backbone contrasts, cohorts, transitions and full costs."""
import argparse
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from depth_backbone_math import PREFIX, N, Q, PANELS, Inputs, columns, bytes_guard, evaluation_inputs, full_costs
from depth_backbone_math import compact_write as write
from depth_wide_math import routed_scores,completed
from score_math import map_recall,audit
from followup_stats import analyze
from lossless_bootstrap_storage import save as save_bootstrap


def one(population,name,dimension,out):
    tick=time.monotonic();a=Inputs();key=f'{name}-{dimension}d';root=out/key;root.mkdir()
    data=evaluation_inputs(a,population,name,dimension);budgets=data['budgets'];nref=data['nref'];truth=data['truth']
    scores=dict(data['legacy_scores']);witnesses={};coverage={}
    scores['new_fine64'],coverage['new_fine64'],witnesses['new_fine64']=routed_scores(data['new'],data['primary'],truth,nref=nref,budgets=budgets)
    if population!='retained':
        scores['parent_restricted64'],coverage['parent_restricted64'],witnesses['parent_restricted64']=routed_scores(data['parent'],data['primary'],truth,nref=nref,budgets=budgets)
        np.testing.assert_array_equal(coverage['new_fine64'],coverage['parent_restricted64'])
        replay,_,_=routed_scores(data['oldpoints'],data['oldroute'],truth,nref=nref,budgets=budgets)
        np.testing.assert_array_equal(replay,scores['old_fine64'])
    for label,points in [('flat413',data['parent']),('flat563',data['flat563'])]+([('retained_incumbent',data['retained'])] if population=='retained' else []):
        values,ties=map_recall(points[:nref],points[nref:],*truth,workers=2,budgets=budgets)
        witnesses[label]=dict(ties=ties,geometry=audit(points[:nref],points[nref:],*truth,values,count=32,budgets=budgets))
        if label in scores:np.testing.assert_array_equal(values,scores[label])
        scores[label]=values
    scores['new_policy']=np.column_stack([scores['new_fine64'][:,0],scores['flat413'][:,1:]])
    delta=np.column_stack([scores[c['candidate']][:,budgets.index(c['budget'])]-scores[c['control']][:,budgets.index(c['budget'])] for c in columns(population)])
    np.save(root/'query-delta.f64.npy',delta)
    inference=analyze(name,key,delta,columns(population),data['seed'],root,bootstrap_writer=save_bootstrap)
    for j,c in enumerate(inference['contrasts']):
        c['loss_fraction']=float(np.mean(delta[:,j]<-1e-13));c['gain_fraction']=float(np.mean(delta[:,j]>1e-13))
    transitions={}
    for label in ['new_policy','old_policy64']:
        difference=np.diff(scores[label],axis=1)
        transitions[label]=[dict(from_budget=b,to_budget=budgets[j+1],mean_delta=float(difference[:,j].mean()),
                                 loss_fraction=float(np.mean(difference[:,j]<-1e-13)),
                                 quantiles=np.quantile(difference[:,j],[0,.05,.5,.95,1]).tolist()) for j,b in enumerate(budgets[:-1])]
    for label,values in scores.items():np.save(root/(label+'-recall.f64.npy'),values)
    for label,values in coverage.items():np.save(root/(label+'-coverage.f64.npy'),values)
    parent_train=a.array(H/'backbone-hierarchy-flat-v1'/key,'flat413-long.f32.npy')
    radius=float(np.sqrt(np.mean(np.sum((parent_train.astype(np.float64)-parent_train.mean(0,dtype=np.float64))**2,axis=1))))
    aligned=a.array(data['mainroot'],'aligned-query64.f64.npy',data['main'])
    motion=np.linalg.norm(aligned-data['parent'][nref:].astype(np.float64),axis=1)/radius
    np.save(root/'query-motion.f64.npy',motion)
    costs=full_costs(a,population,name,dimension,data);assert set(costs)==set(scores),(population,set(costs),set(scores))
    record=dict(status='complete',utc=now(),population=population,name=name,dimension=dimension,seconds=time.monotonic()-tick,
                references=nref,queries=Q,budgets=budgets,inference=inference,transitions=transitions,full_recipe_costs=costs,
                score_means={label:values.mean(0).tolist() for label,values in scores.items()},
                source_coverage_means={label:float(values.mean()) for label,values in coverage.items()},
                geometry_witnesses=witnesses,query_motion=dict(parent_training_RMS_radius=radius,quantiles_0_50_90_95_100=np.quantile(motion,[0,.5,.9,.95,1]).tolist()),
                legacy_scores_bitexact=True,new_policy_broad_scores_equal_parent413_by_construction=True,
                bindings=a.bindings,files={p.name:sha(p) for p in root.iterdir() if p.name.endswith(('.npy','.npy.gz'))},fresh_query_access=False,
                scope='All frozen contrasts on exposed queries; new partitions, routing and initialization change together. Full563N hierarchy versus563N flat;65 versus1fits and2 versus1placements. Retained historical work is unknown.')
    write(root/'complete.json',record);bytes_guard()
    return dict(name=name,dimension=dimension,seconds=record['seconds'],receipt_sha256=sha(root/'complete.json'))


def run(population):
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);a=Inputs();intent=read(H/(PREFIX+'intent-v1.json'));write(out/'intent.json',intent)
    for name in [PREFIX+'main-placement-v1',PREFIX+'storage-qualification-v1']+([PREFIX+'wide-placement-v1','depth-wide-audit-v1'] if population=='wide' else ['depth-resolution-audit-v1']):completed(a,name)
    if population=='retained':completed(a,'depth-retained-audit-v1')
    records=[];panels=['openalex'] if population=='retained' else PANELS
    for name in panels:
        for dimension in [2,3]:
            records.append(one(population,name,dimension,out));write(out/'progress.json',dict(status='strong_backbone_'+population+'_evaluation',utc=now(),complete=len(records),total=2*len(panels)))
    write(out/'summary.json',dict(status='complete',utc=now(),seconds=time.monotonic()-tick,population=population,cases=records,
                                  contrasts=len(records)*len(columns(population)),stage_bindings=a.bindings,artifact_bytes=bytes_guard(),fresh_query_access=False,
                                  scope='Complete frozen stronger-backbone comparisons; independent whole-population audit required before interpretation.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--population',choices=['main','wide','retained'],required=True)
    with threadpool_limits(limits=2):run(p.parse_args().population)
