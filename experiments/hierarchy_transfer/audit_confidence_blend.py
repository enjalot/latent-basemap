"""Independent weights, geometry, whole inference and cost audit of confidence gates."""
import csv
import math
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now, guard
from audit_validation_preparation import Audit
from confidence_blend_math import OLD, NQ, ARMS, inputs
from confidence_blend import bytes_guard
from report_metric import export


def histogram_gate(owner, nearest):
    result = np.empty(len(nearest), np.float64)
    for start in range(0, len(nearest), 32768):
        labels = np.asarray(owner)[nearest[start:start+32768, :15]]
        code = labels+16*np.arange(len(labels), dtype=np.int64)[:,None]
        counts = np.bincount(code.ravel(), minlength=16*len(labels)).reshape(-1,16)
        result[start:start+len(labels)] = np.maximum(0., counts.max(1)/15-.5)
    return result


def geometry(points, route, truth, nref, budgets, scores, components):
    witnesses = np.unique(np.linspace(0, NQ-1, 32).astype(int)); maximum = 0.
    reference = np.asarray(points[:nref], np.float64); ip, ids, mass = truth
    for q in witnesses:
        distance = np.sqrt(np.sum((reference-np.asarray(points[nref+q], np.float64))**2,axis=1))
        cuts = np.partition(distance, np.asarray(budgets)-1)[np.asarray(budgets)-1]
        lo, hi = ip[q:q+2]; chosen = ids[lo:hi]; same = route[chosen] == route[nref+q]
        for j, (budget, cutoff) in enumerate(zip(budgets,cuts)):
            epsilon = 8*np.finfo(float).eps*max(1., cutoff)
            below = np.count_nonzero(distance <= cutoff-epsilon) if cutoff >= epsilon else 0
            within = np.count_nonzero(distance <= cutoff+epsilon)
            border = (budget-below)/(within-below)
            selected = distance[chosen]
            credit = np.where(selected <= cutoff-epsilon, 1., np.where(selected <= cutoff+epsilon, border, 0.))
            own = math.fsum(float(x)*float(y) for x,y in zip(mass[lo:hi][same], credit[same]))/15
            other = math.fsum(float(x)*float(y) for x,y in zip(mass[lo:hi][~same], credit[~same]))/15
            maximum = max(maximum, abs(own+other-scores[q,j]),
                          float(np.max(np.abs(np.array([own,other])-components[q,j]))))
    assert maximum <= 1e-13
    return dict(queries=len(witnesses), score_cells=len(witnesses)*len(budgets),
                component_cells=2*len(witnesses)*len(budgets), maximum_error=maximum)


def run():
    tick=time.monotonic(); out=Path(os.environ['TRANSFER_OUT']); a=Audit()
    root, summary=a.stage('confidence-blend-evaluation-v1')
    a.bind(H/'confidence-blend-intent-v1.json', summary['intent_sha256']); intent=read(H/'confidence-blend-intent-v1.json')
    assert summary['fresh_roles_or_outcomes_read'] is False and summary['original_contrasts']==624
    expected={(kind,name,d) for kind in ['main','wide'] for name in intent[kind+'_panels'] for d in [2,3]}
    assert {(c['population'],c['name'],c['dimension']) for c in summary['cases']}==expected
    assert len(summary['cases'])==24
    contrasts, cohorts, components_rows, weights_rows, costs, checks=[],[],[],[],[],[]
    for case_record in summary['cases']:
        guard(); kind,name,d=[case_record[k] for k in ['population','name','dimension']]; case=f'{name}-{d}d'
        folder=root/kind/case; a.bind(folder/'complete.json',case_record['receipt_sha256']); record=a.receipt(folder)
        data=inputs(a,kind,name,d); nref=data['nref']; budgets=intent['budgets'][kind]
        assert record['references']==nref and record['queries']==2048 and record['budgets']==budgets
        weights=a.array(folder,'confidence-weights.f64.npy'); shuffled=a.array(folder,'shuffled-weights.f64.npy')
        np.testing.assert_array_equal(weights,histogram_gate(data['owner'],data['nearest']))
        training_mean=math.fsum(histogram_gate(data['owner'],data['train_nn']))/OLD
        assert training_mean==record['training_only_constant_fraction']
        for start,end,block in [(0,OLD,0),(OLD,nref,1),(nref,nref+NQ,2)]:
            for owner in range(16):
                selected=np.flatnonzero(data['route'][start:end]==owner)+start
                order=np.random.default_rng(intent['permutation_seed']+d*100000+block*100+owner).permutation(selected)
                np.testing.assert_array_equal(shuffled[selected],weights[order])
                np.testing.assert_array_equal(np.sort(shuffled[selected]),np.sort(weights[selected]))
        witnesses=np.unique(np.linspace(0,nref+NQ-1,128).astype(int)); geometric=[]
        scores={label:a.array(folder,label+'-recall.f64.npy') for label in ARMS+['local_fraction0.5','flat413_long']}
        for label in ['local_fraction0.5','flat413_long']:np.testing.assert_array_equal(scores[label],data['scores'][label])
        for label in ARMS:
            points=a.array(folder,label+'-projected.f32.npy')
            alpha=weights if label=='confidence_gated' else shuffled if label=='within_route_shuffled' else np.full(len(weights),training_mean)
            for i in witnesses:
                transform=data['transforms'][int(data['route'][i])]
                aligned=transform['scale']*np.asarray(data['raw'][i],np.float64)@np.asarray(transform['rotation'])+np.asarray(transform['offset'])
                expected_point=np.asarray((1-alpha[i])*np.asarray(data['parent'][i],np.float64)+alpha[i]*aligned,np.float32)
                np.testing.assert_allclose(points[i],expected_point,atol=2e-6,rtol=2e-7)
            if kind=='wide':
                old=a.array(root/'main'/case,label+'-projected.f32.npy')
                np.testing.assert_array_equal(points[:OLD],old[:OLD]);np.testing.assert_array_equal(points[nref:],old[OLD:])
            values=a.array(folder,label+'-hit-components.f64.npy')
            np.testing.assert_allclose(values.sum(2),scores[label],atol=1e-13,rtol=0)
            assert np.all(np.diff(scores[label],axis=1)>=-1e-13)
            geometric.append(geometry(points,data['route'],data['truth'],nref,budgets,scores[label],values))
            for j,budget in enumerate(budgets):
                components_rows.append(dict(population=kind,representation=name,dimension=d,arm=label,budget=budget,
                    own_source15_hit_percent=100*float(values[:,j,0].mean()),outside_source15_hit_percent=100*float(values[:,j,1].mean()),
                    recall_percent=100*float(scores[label][:,j].mean())))
        inf=record['inference']; columns=inf['contrasts']; count=len(columns)
        expected_columns=[dict(candidate=c,control=t,budget=b,space='static_global') for c,t in intent['comparisons'] for b in budgets]
        assert [{k:c[k] for k in ['candidate','control','budget','space']} for c in columns]==expected_columns
        delta=a.array(folder,'query-delta.f64.npy')
        expected_delta=np.column_stack([scores[c['candidate']][:,budgets.index(c['budget'])]-scores[c['control']][:,budgets.index(c['budget'])] for c in columns])
        np.testing.assert_array_equal(delta,expected_delta)
        replicates=a.array(folder,'paired-bootstrap-delta.f64.npy'); assert replicates.shape==(20000,count)
        bounds=np.quantile(replicates,[.025/count,1-.025/count],axis=0).T
        assert inf['bootstrap']['family_size']==count
        rng=np.random.default_rng(intent['bootstrap']['seed']); checked_draws=0
        for begin in range(0,20000,128):
            sampled=rng.integers(NQ,size=(min(128,20000-begin),NQ))
            for draw in sorted({0,127,128,9999,19999}.intersection(range(begin,begin+len(sampled)))):
                values=[math.fsum(delta[sampled[draw-begin],j])/NQ for j in range(count)]
                np.testing.assert_allclose(replicates[draw],values,atol=2e-13,rtol=0);checked_draws+=1
        assert checked_draws==5
        for j,c in enumerate(columns):
            assert abs(math.fsum(delta[:,j])/NQ-c['delta'])<2e-13
            np.testing.assert_allclose(bounds[j],c['conditional_family_adjusted95_interval'],atol=2e-13,rtol=0)
            loss=sum(float(v)<-1e-13 for v in delta[:,j])/NQ
            assert loss==record['query_loss_fractions'][j]
            contrasts.append(dict(population=kind,representation=name,dimension=d,candidate=c['candidate'],control=c['control'],budget=c['budget'],
                delta_pp=100*c['delta'],CI_low_pp=100*bounds[j,0],CI_high_pp=100*bounds[j,1],query_loss_fraction=loss,original_family_size=count))
        cr=a.receipt(H/'cohorts-v1'/name);a.bind(H/'cohorts-v1'/name/'labels.json',cr['files']['labels.json'])
        axes=read(H/'cohorts-v1'/name/'labels.json')
        boundary=a.array(H/'static-evaluation-v2'/case,'query-boundary.bool.npy')
        axes['boundary']=np.where(boundary,'boundary','interior')
        axes['gate_active']=np.where(weights[nref:]>0,'strict_majority','no_strict_majority')
        assert set(axes)==set(inf['cohorts'])
        for axis,labels in axes.items():
            labels=np.asarray(labels); grouped=inf['cohorts'][axis]; eligible=[]
            assert set(grouped['groups'])==set(np.unique(labels))
            for label,group in grouped['groups'].items():
                mask=labels==label; size=int(mask.sum());assert size==group['queries'] and group['eligible']==(size>=40)
                means=[math.fsum(delta[mask,j])/size for j in range(count)]
                np.testing.assert_allclose(group['delta_means'],means,atol=2e-13,rtol=0)
                if size>=40:eligible.append(means)
                for j,c in enumerate(columns):
                    cohorts.append(dict(population=kind,representation=name,dimension=d,axis=axis,group=label,queries=size,eligible=size>=40,
                        candidate=c['candidate'],control=c['control'],budget=c['budget'],delta_pp=100*means[j]))
            assert set(grouped['unassessable_groups'])=={label for label,g in grouped['groups'].items() if not g['eligible']}
            for field,values in [('eligible_macro',np.mean(eligible,axis=0) if eligible else None),('worst_eligible',np.min(eligible,axis=0) if eligible else None)]:
                if values is None:assert grouped[field] is None
                else:np.testing.assert_allclose(grouped[field],values,atol=2e-13,rtol=0)
        cost_path=H/('backbone-static-blend-report-v1' if kind=='main' else 'backbone-wide-blend-report-v1')/'recipe-costs.csv';a.bind(cost_path)
        with cost_path.open() as f: inherited=[row for row in csv.DictReader(f) if row['representation']==name and int(row['dimension'])==d and row['arm']=='local_fraction0.5']
        assert len(inherited)==1 and int(inherited[0]['query_placement_passes'])==2
        for arm in ARMS:
            costs.append(dict(population=kind,representation=name,dimension=d,arm=arm,
                original_half_blend_audited_cost_row=inherited[0],inherited_source=dict(path=str(cost_path),sha256=a.bind(cost_path)),
                baseline_composition_and_scoring_are_evidence_only_not_added_to_candidate=True,
                incremental_composition_seconds=record['arms'][arm]['composition_seconds'],
                incremental_scoring_seconds=record['arms'][arm]['score_seconds'],new_fit_calls=0,new_source_search_calls=0,new_query_placement_calls=0,
                isolated_gate_preparation_seconds=None,isolated_gate_preparation_scope='Not separately timed; included with input preparation in case wall time.',
                deployment_candidate=arm!='within_route_shuffled',scope=record['cost_scope']))
        weights_rows.append(dict(population=kind,representation=name,dimension=d,training_only_constant_fraction=training_mean,
            gated_reference_mean=float(weights[:nref].mean()),gated_query_mean=float(weights[nref:].mean()),
            query_gate_zero_fraction=float(np.mean(weights[nref:]==0)),reference_gate_zero_fraction=float(np.mean(weights[:nref]==0))))
        checks.append(dict(population=kind,case=case,contrasts=count,all_point_weights_independently_checked=len(weights),
            all_training_gates_independently_checked=OLD,shuffled_assignments_and_group_distributions_exact=True,
            scalar_coordinate_witness_rows=len(witnesses)*3,independent_bootstrap_draws=checked_draws,geometric_checks=geometric))
    assert len(contrasts)==624 and len(costs)==72
    for filename,rows in [('all-contrasts.csv',contrasts),('all-cohorts.csv',cohorts),('source-hit-components.csv',components_rows),('gate-weight-descriptors.csv',weights_rows)]:export(out/filename,rows)
    write(out/'full-recipe-costs.json',costs);write(out/'case-checks.json',checks);write(out/'bindings.json',a.bindings)
    files={p.name:sha(p) for p in out.iterdir() if p.name not in ['bindings.json','launch.json','worker.log','resources.json']}
    write(out/'summary.json',dict(status='complete',utc=now(),seconds=time.monotonic()-tick,cases=24,contrasts=624,cohort_rows=len(cohorts),cost_records=72,
        geometric_score_cells=sum(z['score_cells'] for c in checks for z in c['geometric_checks']),
        geometric_component_cells=sum(z['component_cells'] for c in checks for z in c['geometric_checks']),
        maximum_geometric_error=max(z['maximum_error'] for c in checks for z in c['geometric_checks']),
        verified_bindings=len(a.bindings),bindings_sha256=sha(out/'bindings.json'),files=files,
        fresh_roles_or_outcomes_read=False,final_fresh_design_changed=False,
        scope='Complete exposed-development experiment. Original per-case interval families preserved; no pooled inference, new threshold, selection or fresh confirmation. Complete inherited lifecycle rows retained; shuffled arm is a diagnostic, and isolated gate-preparation time remains unknown.'))
    bytes_guard()


if __name__=='__main__':
    with threadpool_limits(limits=2):run()
