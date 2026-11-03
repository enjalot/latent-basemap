"""Saved-state M4 reporting completion and complete persistent-view collisions."""
from pathlib import Path
import gc
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_r4_profiles_v1 import unbundle
from .owner_r4_truth_v1 import bundle
from .owner_m4_truth_v1 import Rows
from .architecture_collisions_v1 import profile as collision_profile


def array(binding):return np.load(checked(binding),allow_pickle=False)


def quantiles(values):
    values=np.asarray(values,np.float64);finite=values[np.isfinite(values)]
    return dict(total=len(values),finite=len(finite),nan=int(np.isnan(values).sum()),positive_infinity=int(np.isposinf(values).sum()),negative_infinity=int(np.isneginf(values).sum()),mean=None if not len(finite) else float(finite.mean()),quantiles=None if not len(finite) else {str(p):float(np.quantile(finite,p,method='higher')) for p in (.1,.5,.9,.95,.99)},quantile_convention='NumPy higher, index ceil((Nfinite-1)*p); finite population explicitly counted')


def run(spec,out):
    source=read(checked(spec['source_result']))['result'];projection=read(spec['projection_result'])['result'];utility=read(spec['utility_result'])['result'];policy=read(spec['policy_result'])['result']
    corrected={}
    for panel,path in spec['profile_results'].items():
        profiles=read(path)['result'];corrected[panel]={}
        for name,record in profiles['profiles'].items():
            value=unbundle(record['profile']);old=read(checked(record['summary']));cohorts={}
            masks=dict(all=np.ones(len(value['query_ids']),bool),**{'training-frozen-boundary':value['boundary']})
            masks.update({'owner'+str(owner):value['owner']==owner for owner in range(16)})
            masks['W-zero-positive-mass']=value['coverage']==0
            masks['no-fit-owner']=value.get('no_fit_owner',np.zeros(len(value['coverage']),bool))
            if 'selected_default' in value:
                masks['default-selected']=value['selected_default'];masks['nondefault-selected']=~value['selected_default']
            for cohort,mask in masks.items():
                cohorts[cohort]={key:quantiles(value[key][mask]) for key in ('map_top15_source_excess','map_top15_source_mean_ratio')}
            corrected[panel][name]=dict(original_summary=record['summary'],profile=record['profile'],cohorts=cohorts)
    write(out/'retained/source-excess-registered-quantiles.json',dict(policy='Descriptive reporting repair only, using saved profile arrays; primary estimates, gates and original summaries unchanged.',panels=corrected))
    cal=array(utility['calibration_positions']);fit=array(utility['fit_positions']);owners=array(source['roles']['S']['owners']);gaps={}
    for bank in ('I','D'):
        truth=array(utility['utility'][bank]);default=np.asarray(utility['fixed'][bank]['selected'])[owners]
        for kind in ('linear','mlp'):
            key=bank+'_'+kind;selected=array(policy['policies'][key]['S']['selected']);predicted=array(policy['policies'][key]['S']['predicted']);gaps[key]={}
            for role,rows in [('fit12288',fit),('heldout_calibration4096',cal)]:
                actual=truth[rows,selected[rows]];oracle=truth[rows].max(axis=1);fixed=truth[rows,default[rows]]
                gaps[key][role]=dict(rows=len(rows),policy_utility=quantiles(actual),oracle_minus_policy=quantiles(oracle-actual),oracle_minus_fixed=quantiles(oracle-fixed),policy_minus_fixed=quantiles(actual-fixed),mean_squared_prediction_error=float(np.square(predicted[rows].astype(np.float64)-truth[rows]).mean()),switched_fraction=float((selected[rows]!=default[rows]).mean()),oracle_argmax_agreement=float((selected[rows]==truth[rows].argmax(axis=1)).mean()),scope='Same declared S split and Rs65536 utility labels; heldout calibration did not fit I/D policy. No selector or threshold selected from this report.')
    write(out/'retained/selector-fit-and-heldout-calibration.json',gaps)
    collisions={}
    for role,tier in [('G',262144),('reference',65536),('reference',262144)]:
        reader=Rows(source['roles'][role],np.arange(tier));ids=array(source['roles'][role]['ids'])[:tier];owners=array(projection['owners'][role])[:tier]
        maps={'F0':array(projection['root'][role])[:tier]}
        for bank in ('W0','W+','I','D'):
            coordinates=array(projection['maps'][bank][role])[:tier]
            for view in range(coordinates.shape[1]):maps[bank+'-view'+str(view)]=coordinates[:,view]
        try:
            for name,coordinates in maps.items():
                label=f'{name}-{role}{tier}';record=collision_profile(coordinates,reader,ids,membership=owners);folder=out/'retained'/label;folder.mkdir();reports={}
                for mode in ('raw_coordinates','display_addresses'):
                    if record[mode] is not None:
                        p=folder/(mode+'.json');write(p,bundle(p.with_suffix('.npz'),record[mode]));reports[mode]=bind(p)
                collisions[label]=dict(reports=reports,rows=tier,source_role=role,policy=record['policy'],seconds=record['elapsed_seconds'],scope='One persistent named view under fixed owner; selected-policy references are never individually reselected or merged into a fake coordinate map.')
                del record;gc.collect();write(out/'progress.json',dict(collisions_complete=list(collisions)))
        finally:reader.close()
    return dict(corrected_source_excess=bind(out/'retained/source-excess-registered-quantiles.json'),selector_calibration=bind(out/'retained/selector-fit-and-heldout-calibration.json'),collisions=collisions,scientific=spec['scientific'],scope='No retraining, new selection, primary-gate change or new reference population. Source-distinct complete collision evidence on each named view and declared finite population only. Navigation/index cost completion remains separate.')


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic();guard=threadpool_limits(1)
    try:
        result=run(spec,out);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
