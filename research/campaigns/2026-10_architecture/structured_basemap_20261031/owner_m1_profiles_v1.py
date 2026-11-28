"""All registered M1 displayed maps and routing-only diagnostics, saved outputs."""
from pathlib import Path
import sys,time,traceback,math,gc
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_m1_cohorts_v1 import array
from .owner_p1_profiles_v1 import unbundle
from .owner_r4_truth_v1 import bundle
from .owner_m4_truth_v1 import Rows
from .architecture_compact_windows_v1 import point_window_rank
from .architecture_profiles_v1 import score_from_rank
from .architecture_inverse_v1 import inverse_mass_thresholds
from .architecture_tail_profiles_v1 import source_excess

PROBS=[0,.01,.05,.1,.5,.95,.99,1]

def summary(x):
    x=np.asarray(x,np.float64);valid=x[~np.isnan(x)];finite=x[np.isfinite(x)];ordered=np.sort(valid)
    def clean(v):return 'positive_infinity' if np.isposinf(v) else float(v)
    if np.isneginf(x).any():raise ValueError('Negative infinity is invalid')
    return dict(total=len(x),defined=len(valid),undefined=int(np.isnan(x).sum()),finite=len(finite),unreachable=int(np.isposinf(x).sum()),mean=None if not len(valid) else ('positive_infinity' if np.isposinf(valid).any() else math.fsum(valid)/len(valid)),probabilities=PROBS,quantiles=[clean(ordered[max(0,math.ceil(p*len(ordered))-1)]) for p in PROBS] if len(ordered) else None,finite_conditional_quantiles=[float(np.sort(finite)[max(0,math.ceil(p*len(finite))-1)]) for p in PROBS] if len(finite) else None)

def summarize(profile,masks):
    scalar=[k for k in ('coverage','excluded_mass','eligible_reference_count','map_top15_source_excess','map_top15_source_mean_ratio') if k in profile];matrices=[k for k in ('recall','conditional_recall','eligible_but_missed','inverse_budgets') if k in profile];result={}
    for name,mask in masks.items():
        item=dict(queries=int(mask.sum()),scalar={k:summary(profile[k][mask]) for k in scalar},arrays={k:[summary(profile[k][mask,j]) for j in range(profile[k].shape[1])] for k in matrices},zero_coverage_count=int((profile['coverage'][mask]==0).sum()),low_coverage_count=int((profile['coverage'][mask]<.5).sum()))
        if 'recall' in profile:item['zero_recovery_by_budget']=(profile['recall'][mask]==0).sum(0).tolist()
        result[name]=item
    charts=[masks[f'common-E-chart{j}'] for j in range(16)];supported=all(m.any() for m in charts);result['equal_chart']=dict(defined=supported,weight_each=1/16,empty_charts=[j for j,m in enumerate(charts) if not m.any()],coverage=None if not supported else math.fsum(math.fsum(profile['coverage'][m])/m.sum() for m in charts)/16)
    if 'recall' in profile:result['equal_chart']['recall']=None if not supported else [math.fsum(math.fsum(profile['recall'][m,j])/m.sum() for m in charts)/16 for j in range(6)]
    return result

def panel_data(spec):
    source=read(spec['evaluation_source_result'])['result'];train=read(spec['training_projection_result'])['result'];evaluation=read(spec['evaluation_projection_result'])['result'];routes=read(spec['routing_result'])['result'];panel=spec['panel'];qrole,rrole,n={'clean':('dev','reference_clean',4096),'fitted':('fitted_A','train',512),'unseen_fitted':('dev','train',512)}[panel];rr=source['roles']['train_A_1000000' if rrole=='train' else rrole];qr=source['roles'][qrole];qi=array(qr['ids'])[:n];qf=array(qr['families'])[:n];ri=array(rr['ids']);rf=array(rr['families']);qt=evaluation['roles'][qrole];rt=train if rrole=='train' else evaluation['roles'][rrole]
    tr=read(spec['truth_result'])['result'];truth=unbundle(tr['unseen_fitted_truth' if panel=='unseen_fitted' else 'truth']);masks={k:array(v) for k,v in routes['panels'][panel]['masks'].items()}
    return dict(source=source,training=train,evaluation=evaluation,routes=routes,panel=panel,qrole=qrole,rrole=rrole,n=n,qi=qi,qf=qf,ri=ri,rf=rf,qr=qr,rr=rr,qt=qt,rt=rt,truth=truth,masks=masks)

def finish_profile(profile,truth,qs,rs):
    inverse=inverse_mass_thresholds(profile,np.array([.5,.9])*15);excess=source_excess(qs,rs,profile,truth)
    profile.update(**excess,inverse_budgets=inverse['inverse_budgets'],inverse_target_masses=inverse['target_masses'],zero_recovery=profile['recall']==0)
    return profile

def routing_profile(qtop,rtop,policy,truth,qi,ri,qf,rf):
    order=np.argsort(ri,kind='stable');positions=order[np.searchsorted(ri[order],truth['ids'])];coverage=np.empty(len(qi),np.float64);counts=np.empty(len(qi),np.int64);cache={};rf_order=np.argsort(rf,kind='stable');sorted_rf=rf[rf_order]
    for q in range(len(qi)):
        key=tuple(sorted(qtop[q,:2].tolist())) if policy=='top2-any-common' else (int(qtop[q,0]),)
        if key not in cache:
            mask=np.any(rtop[:,:1 if policy=='top1' else 2]==key[0],axis=1)
            if len(key)==2:mask|=np.any(rtop[:,:2]==key[1],axis=1)
            cache[key]=(mask,int(mask.sum()))
        mask,count=cache[key];lo,hi=np.searchsorted(sorted_rf,qf[q],side='left'),np.searchsorted(sorted_rf,qf[q],side='right');counts[q]=count-int(mask[rf_order[lo:hi]].sum());a,b=truth['offsets'][q:q+2];eligible=mask[positions[a:b]]
        if np.any(rf[positions[a:b]]==qf[q]) or np.any(ri[positions[a:b]]==qi[q]):raise ValueError('Illegal source targets')
        coverage[q]=np.sum(truth['weights'][a:b][eligible],dtype=np.float64)/15
    return dict(coverage=coverage,excluded_mass=1-coverage,eligible_reference_count=counts)

def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);start=time.monotonic();guard=threadpool_limits(1);qs=rs=None
    try:
        data=panel_data(spec);science=read(checked(spec['scientific']));qi,ri,qf,rf,truth=(data[k] for k in ('qi','ri','qf','rf','truth'));n=len(qi);qs=Rows(data['qr'],np.arange(n));rs=Rows(data['rr']);records={};route_records={};heads=read(spec['head_result'])['result'];qt,rt=data['qt'],data['rt'];routes=data['routes']['routes'];qrole,rrole=data['qrole'],data['rrole'];route_cache={}
        def route(metric,role):
            key=(metric,role)
            if key not in route_cache:route_cache[key]=array(routes[role][metric]['top3'])
            return route_cache[key]
        def root(role,arm,update):
            d=qt if role==qrole else rt
            if update==161551:return array(d['projection'][arm]['root'])[:n] if role==qrole else array(d['projection'][arm]['root'])
            d=d['half_projection'] if role!='train' else data['evaluation']['half_training_projection'];return array(d[arm]['root'])[:n] if role==qrole else array(d[arm]['root'])
        for definition in science['source_truth_and_scoring']['display_maps']:
            name=definition['id'];alias=definition.get('alias_of')
            if alias:records[name]=dict(alias_of=alias,**{k:records[alias][k] for k in ('profile','summary')},definition=definition);continue
            if definition['kind']=='actual_FP32_3D_global_root':qm=root(qrole,definition['producer'],definition['update']);rm=root(rrole,definition['producer'],definition['update']);qc=rc=None
            elif definition['kind']=='actual_FP32_3D_framed_chart':
                head=definition['head'].replace('-','_');qm=array(heads['displayed'][qrole][head]['display'])[:n];rm=array(heads['displayed'][rrole][head]['display']);qc=route('E-native',qrole)[:n,0];rc=route('E-native',rrole)[:,0]
            else:
                arm='E32-scale' if definition['kind']=='isolated_eligibility_with_fixed_final_E_root_coordinates' else definition['root'].rsplit('-u',1)[0];qm=root(qrole,arm,161551);rm=root(rrole,arm,161551);metric=name.split('-under-',1)[1].rsplit('-top1',1)[0];qc=route(metric,qrole)[:n,0];rc=route(metric,rrole)[:,0]
            args=dict(query_families=qf,reference_families=rf,query_charts=qc,reference_charts=rc);rank=point_window_rank(qm,rm,qi,ri,truth,**args);profile=score_from_rank(qi,ri,truth,rank,**args,budget_rounding_rule='ceil');profile=finish_profile(profile,truth,qs,rs);f=out/'retained'/name;f.mkdir();write(f/'profile.json',bundle(f/'profile.npz',profile));write(f/'summary.json',dict(definition=definition,populations=summarize(profile,data['masks']),scope='Exposed originalM1 panel; actualsavedFP32 3D display andfullreference source truth. All27cohorts. No hidden-coordinate substitution or same-point fallback.'));records[name]=dict(profile=bind(f/'profile.json'),summary=bind(f/'summary.json'),definition=definition);write(out/'progress.json',dict(displayed=list(records),elapsed_seconds=time.monotonic()-start));del qm,rm,rank,profile;gc.collect()
        for definition in science['source_truth_and_scoring']['routing_profiles']:
            name=definition['id'];metric=definition['metric'];policy='top1' if definition['policy']=='top1' else ('top2-any-common' if name.endswith('any-common') else 'top2-primary-view');profile=routing_profile(route(metric,qrole)[:n],route(metric,rrole),policy,truth,qi,ri,qf,rf);f=out/'retained'/name;f.mkdir();write(f/'profile.json',bundle(f/'profile.npz',profile));write(f/'summary.json',dict(definition=definition,populations=summarize(profile,data['masks']),scope='Routingcoverage/payload only; top2 doesnotbuyheads,coordinatepooling orseamlessdisplay.'));route_records[name]=dict(profile=bind(f/'profile.json'),summary=bind(f/'summary.json'),definition=definition)
            if policy=='top1':
                display=unbundle(records[f'E-root-under-{metric}-top1']['profile'])
                for key in ('coverage','eligible_reference_count'):
                    if not np.array_equal(profile[key],display[key]):raise AssertionError('Independent routing/display eligibility mismatch')
        if len(records)!=19 or len(route_records)!=16:raise AssertionError('Complete original profile rosters required')
        write(out/'result.json',dict(status='complete',result=dict(profiles=records,routing_profiles=route_records,panel=data['panel'],logical_display_profiles=19,unique_display_profiles=18,routing_profiles_count=16,scientific=spec['scientific'],truth=bind(spec['truth_result']),routing=bind(spec['routing_result']),projection=bind(spec['evaluation_projection_result']),heads=bind(spec['head_result']),scope='Registeredcomplete display/routing panel; uncertainty andnativehidden/features remain independent consumers.'),elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise
    finally:
        for x in (qs,rs):
            if x is not None:x.close()
if __name__=='__main__':main(sys.argv[1])
