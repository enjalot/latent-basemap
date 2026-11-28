"""Proper prediction losses and optional-tile calibration on held-out families."""
from .common import *
from .jobs import enqueue,spec
from . import learned_router_model_v3 as model,router_features_v2 as features,learned_routing
from .composition_routing import save_arrays
from experiments.openalex_scale48_20261024.global_structure_core import family_summary
import numpy as np
import sys

REG=ROOT/'registrations/router-prediction-diagnostics-v1.json'
OUT=ROOT/'reports/router-prediction-diagnostics-v1.json'
FIELDS=['global_logloss','cell_brier','optional_logloss_per_query','predicted_outside_owner_mass','predicted_incumbent_coverage']


def load(b):return np.load(checked(b),mmap_mode='r')


def register():
    immutable(REG,dict(status='registered',source=bind(__file__),model_registration=bind(model.REG),
        routing_registration=bind(learned_routing.REG),features=bind(features.OUT),model=bind(model.OUT),
        timing='Diagnostic registered after the raw development routing scores showed a coverage decline; it cannot change the prespecified primary model, gates or sensitivity status.',
        metrics='Global soft-target log loss, multiclass Brier score, conditional outside-owner log loss, predicted/actual outside-owner mass, and predicted/actual coverage of the same incumbent union.',
        optional_loss='For each query with positive source-neighbor mass outside its mandatory owner, normalize target and prediction to the outside-owner cells. Report per-query means with paired family intervals and a separate source-mass-weighted pooled mean.',
        bins='Ten equal-count bins sorted by predicted incumbent coverage, stable-ID ties. This is descriptive calibration on held-out-family probabilities; no threshold fitting.',
        scope='Development data only. No independent confirmation or model promotion from these diagnostic comparisons.',registered_utc=now()))
    enqueue(spec('router-prediction-diagnostics-v1',MODULE+'.router_prediction_diagnostics',['run'],threads=2,memory=8,
        seconds=600,disk=.01,outputs=[OUT]),dependencies=[{**bind(REG),'status':'registered'}])


def run():
    reg=read(REG);assert reg['source']==bind(__file__)
    mr=read(checked(reg['model_registration']));r=read(checked(reg['routing_registration']))
    feat=read(checked(reg['features']));fitted=read(checked(reg['model']));before=read(checked(r['incumbent_score']))
    fit=read(checked(r['fit']));p=read(checked(fit['partition']));n=fit['reference_count']
    ids=load(p['ids']);owner=load(p['owner']);index=read(checked(r['index']));cells=load(index['arrays']['reference_cell']);cell_owner=load(index['arrays']['cell_owner'])
    offsets=load(before['arrays']['truth_offsets']);truth_ids=load(before['arrays']['truth_ids']);weights=load(before['arrays']['truth_weights'])/15
    order=np.argsort(ids[:n],kind='stable');positions=order[np.searchsorted(ids[:n][order],truth_ids)]
    np.testing.assert_array_equal(ids[positions],truth_ids);labels=cells[positions]
    groups=load(r['groups']);hard=load(r['oracle_arrays']['hard']);incumbent=load(read(checked(r['incumbent_routes']))['arms'][r['incumbent_arm']]['loaded_leaves'])
    actual_coverage=load(before['arrays']['coverage']);outside=np.empty(len(groups))
    y=np.array([0.,2/3,1/3,0.]);toy=np.array([.1,.3,.2,.4]);lab=np.array([1,1,2]);w=np.full(3,1/3)
    np.testing.assert_allclose((toy*toy).sum()-2*np.dot(w,toy[lab])+(y*y).sum(),np.square(toy-y).sum(),rtol=0,atol=1e-15)
    methods={'kernel':feat['arrays']['kernel'],**{k:fitted['probabilities'][v] for k,v in learned_routing.RIDGES.items()}}
    values={};records={}
    for name,b in methods.items():
        probabilities=load(b);metrics=np.empty((len(groups),len(FIELDS)));optional_numerator=0.;optional_denominator=0.
        for row in range(len(groups)):
            prob=np.array(probabilities[row])
            if name=='kernel':prob+=1e-12;prob/=prob.sum()
            assert np.isfinite(prob).all() and (prob>0).all() and abs(prob.sum()-1)<1e-12
            a,z=offsets[row:row+2];target=weights[a:z];label=labels[a:z]
            unique,inverse=np.unique(label,return_inverse=True);mass=np.bincount(inverse,weights=target)
            other=cell_owner!=owner[n+row];target_other=other[label];outside[row]=target[target_other].sum();pred_other=prob[other].sum()
            logloss=float(-np.dot(target,np.log(prob[label])))
            brier=float(prob@prob-2*np.dot(target,prob[label])+mass@mass)
            numerator=float(-np.dot(target[target_other],np.log(prob[label[target_other]]/pred_other)))
            conditional=numerator/outside[row] if outside[row]>0 else np.nan
            optional_numerator+=numerator;optional_denominator+=outside[row]
            metrics[row]=[logloss,brier,conditional,pred_other,prob[incumbent[row]].sum()]
        values[name]=metrics
        arrays=save_arrays(ROOT/'data/router-prediction-diagnostics'/name,dict(values=metrics))
        sorted_rows=np.lexsort((ids[n:],metrics[:,4]));bins=[]
        for rows in np.array_split(sorted_rows,10):
            bins.append(dict(queries=len(rows),predicted_coverage=float(metrics[rows,4].mean()),
                actual_coverage=float(actual_coverage[rows].mean()),predicted_range=[float(metrics[rows,4].min()),float(metrics[rows,4].max())]))
        records[name]=dict(arrays=arrays,means=np.nanmean(metrics,axis=0).tolist(),
            hard205_means=np.nanmean(metrics[hard],axis=0).tolist(),
            optional_source_mass_weighted_logloss=optional_numerator/optional_denominator,incumbent_coverage_bins=bins)
    pairs={name:dict(all=family_summary(v-values['kernel'],groups,seed=20261026,draws=10000),
        hard205=family_summary((v-values['kernel'])[hard],groups[hard],seed=20261026,draws=10000))
        for name,v in values.items() if name!='kernel'}
    immutable(OUT,dict(status='complete',registration=bind(REG),fields=FIELDS,methods=records,
        paired_differences_from_kernel=pairs,actual_outside_owner_mass=float(outside.mean()),
        optional_defined_queries=int((outside>0).sum()),actual_incumbent_coverage=float(actual_coverage.mean()),
        brier_dense_target_fixture_passed=True,interpretation='Lower log loss/Brier is better; coverage calibration and optional-only loss diagnose allocation relevance. These diagnostics do not override the prespecified routing result.',
        fresh_primary_opened=False,reserve_opened=False,completed_utc=now()))
    print('Source prediction diagnostics complete',flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
