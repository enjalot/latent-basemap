"""Original P3 paired whole-family uncertainty and complete point-estimate harms."""
from pathlib import Path
import math,sys,time,traceback
from .durable_common import bind,checked,read,write


def left_quantile(value,p,np):
    value=np.sort(np.asarray(value,np.float64));return float(value[max(0,int(math.ceil(p*len(value)))-1)]) if len(value) else float('nan')


def statistics(profile,severity,indices,np):
    out={};recall=profile['recall'][indices];coverage=profile['coverage'][indices];conditional=profile['conditional_recall'][indices];inverse=profile['inverse_budget_10_25_50_75_90'][indices]
    out['coverage_mean']=float(coverage.mean());out['excluded_mean']=float((1-coverage).mean())
    for col,name in enumerate(('B15','B250','B2000','B100','B1000','B10000')):
        r=recall[:,col];out[name+'_mean']=float(r.mean());out[name+'_zero']=float((r==0).mean());out[name+'_missed_mean']=float((coverage-r).mean());finite=conditional[:,col][np.isfinite(conditional[:,col])];out[name+'_conditional_mean']=float(finite.mean()) if len(finite) else float('nan');out[name+'_conditional_mass_ratio']=float(r.sum()/coverage.sum()) if coverage.sum()>0 else float('nan')
        for q in (.05,.5,.95):out[name+'_p'+str(int(q*100))]=left_quantile(r,q,np)
    for col,target in enumerate((10,25,50,75,90)):
        values=inverse[:,col];finite=values[np.isfinite(values)];prefix='inverse'+str(target);out[prefix+'_unreachable']=float(np.isposinf(values).mean())
        for q in (.5,.95,.99):out[prefix+'_reachable_p'+str(int(q*100))]=left_quantile(finite,q,np)
        for q in (.5,.95):out[prefix+'_population_p'+str(int(q*100))]=left_quantile(values,q,np)
    values=severity[indices];finite=values[np.isfinite(values)];out['severity_undefined_fraction']=float((~np.isfinite(values)).mean());out['severity_mean']=float(finite.mean()) if len(finite) else float('nan');out['severity_p95']=left_quantile(finite,.95,np)
    for k in ('near_pair_loss','far_pair_loss','near_far_D'):out[k+'_mean']=float(profile[k][indices].mean())
    return out


def interval(values,np,level=.95):
    values=np.asarray(values,np.float64);valid=~np.isnan(values);v=np.sort(values[valid]);a=(1-level)/2
    if not len(v):return dict(interval=None,valid_replicates=0,undefined_replicates=len(values),level=level)
    def quantile(p):
        position=p*(len(v)-1);lo=int(np.floor(position));hi=int(np.ceil(position));fraction=position-lo
        if lo==hi or v[lo]==v[hi]:return float(v[lo])
        if not np.isfinite(v[lo]) or not np.isfinite(v[hi]):return float(v[hi] if fraction else v[lo])
        return float(v[lo]+fraction*(v[hi]-v[lo]))
    return dict(interval=[quantile(a),quantile(1-a)],valid_replicates=int(valid.sum()),undefined_replicates=int((~valid).sum()),level=level,conditioning='Undefined draws not assigned a favorablevalue; interval explicitly conditional ondefineddraws when anyareundefined. Population +inf preserved.')


def evaluate(spec,out,np,torch):
    from .owner_r4_profiles_v1 import unbundle
    from .owner_r4_assets_v1 import save_array
    from .architecture_tail_profiles_v1 import distribution
    rank=read(spec['rank_result'])['result'];severity=read(spec['severity_result'])['result'];cohorts=read(spec['cohort_result'])['result'];ds=rank['dataset'];profiles={};severity_arrays={};points={};draws={};records={};start=time.monotonic()
    if severity['dataset']!=ds or cohorts['dataset']!=ds:raise ValueError('Dataset identity differs')
    for name,record in rank['profiles'].items():
        p=unbundle(record['profile']);s=severity['profiles'][name];sv=np.load(checked(s['arrays']['severity']),allow_pickle=False);si=np.load(checked(s['arrays']['query_ids']),allow_pickle=False)
        if not np.array_equal(si,p['query_ids']) or not s['full_fractional_boundary']:raise ValueError('Fractional severity query identity incomplete')
        if not np.isfinite(p['recall']).all() or not np.isfinite(sv).all():raise ValueError('Required primary/diagnostic fullprofile contains undefinedvalues')
        profiles[name]=p;severity_arrays[name]=sv;point=statistics(p,sv,np.arange(len(si)),np);points[name]=point;draws[name]=np.empty((2000,len(point)),np.float64)
    for role in ('dev','calibration'):
        names=[name for name,r in rank['profiles'].items() if r['query_role']==role];base=profiles[names[0]];families=base['query_families'];unique,inverse=np.unique(families,return_inverse=True);members=[np.flatnonzero(inverse==f) for f in range(len(unique))];rng=np.random.Generator(np.random.PCG64(271028));cohort=cohorts['panels'][role];labels={k:np.load(checked(v),allow_pickle=False) for k,v in cohort['arrays'].items()};groups={name:np.flatnonzero(labels[g['label']]==g['value']) for name,g in cohort['groups'].items() if g['supported']};mean_names=['coverage']+['recall_'+str(k) for k in range(6)]+['zero_'+str(k) for k in range(6)]+['unreachable_'+str(k) for k in range(5)]+['severity','near_far_D'];cohort_draws={name:np.empty((2000,len(groups),len(mean_names)),np.float64) for name in names};cohort_values={}
        if not np.array_equal(labels['query_ids'],base['query_ids']) or not np.array_equal(labels['query_families'],families):raise ValueError('Frozen cohortpanel IDs differ')
        for name in names:
            p=profiles[name]
            if not np.array_equal(p['query_ids'],base['query_ids']) or not np.array_equal(p['query_families'],families):raise ValueError('Paired family panel order differs')
            cohort_values[name]=np.column_stack((p['coverage'],p['recall'],(p['recall']==0).astype(np.float64),np.isposinf(p['inverse_budget_10_25_50_75_90']).astype(np.float64),severity_arrays[name],p['near_far_D']))
        for rep in range(2000):
            sampled=rng.integers(0,len(unique),size=len(unique));counts=np.bincount(sampled,minlength=len(unique));indices=np.concatenate([members[f] for f in sampled]);point_weights=counts[inverse].astype(np.float64)
            for name in names:
                stats=statistics(profiles[name],severity_arrays[name],indices,np);draws[name][rep]=list(stats.values());values=cohort_values[name]
                for col,(label,rows) in enumerate(groups.items()):
                    w=point_weights[rows];total=w.sum();cohort_draws[name][rep,col]=(w@values[rows])/total if total else np.nan
            if (rep+1)%250==0:write(out/'progress.json',dict(role=role,complete_replicates=rep+1,required_replicates=2000,elapsed_seconds=time.monotonic()-start))
        for name in names:
            point=points[name];values=cohort_values[name];detail={}
            for label,g in cohort['groups'].items():
                if not g['supported']:detail[label]=dict(**g,status='unsupported_fewer_than30_query_families');continue
                col=list(groups).index(label);rows=groups[label];v=values[rows];means=v.mean(0);detail[label]=dict(**g,status='descriptive_supported',mean_metrics={key:dict(point=float(means[i]),ci95=interval(cohort_draws[name][:,col,i],np)) for i,key in enumerate(mean_names)},query_tail_profile=dict(recall=[distribution(profiles[name]['recall'][rows,i]) for i in range(6)],inverse=[distribution(profiles[name]['inverse_budget_10_25_50_75_90'][rows,i]) for i in range(5)],severity=distribution(severity_arrays[name][rows])),tail_uncertainty='Cohort taildistributions descriptive; bootstrapintervals aboveare means/zero/unreachable. No unregisteredcohort gate.')
            records[name]=dict(profile=rank['profiles'][name],severity=severity['profiles'][name],statistics={key:dict(point=value,ci95=interval(draws[name][:,i],np)) for i,(key,value) in enumerate(point.items())},statistic_order=list(point),replicates=save_array(out/'retained'/(name+'-statistics.npy'),draws[name]),cohorts=detail,cohort_mean_order=mean_names,cohort_order=list(groups),cohort_replicates=save_array(out/'retained'/(name+'-cohort-means.npy'),cohort_draws[name]),language=cohort['language'])
    contrasts={}
    for update in (81920,163840):
        candidate=f'{ds}-L-u{update}-dev-display3';control=f'{ds}-S-u{update}-dev-display3';cp=points[candidate];sp=points[control];keys=list(cp);cd=draws[candidate];sd=draws[control];absolute={key:dict(point=cp[key]-sp[key],ci95=interval(cd[:,i]-sd[:,i],np)) for i,key in enumerate(keys) if not key.endswith('_population_p50') and not key.endswith('_population_p95')};primary=cd[:,keys.index('B15_mean')]-sd[:,keys.index('B15_mean')];adjusted=interval(primary,np,level=.9875);lo,hi=adjusted['interval'];relative={}
        for key in ('severity_p95','inverse90_reachable_p95','near_far_D_mean'):
            a=cd[:,keys.index(key)];b=sd[:,keys.index(key)];rep=np.divide(a-b,b,out=np.full(len(a),np.nan),where=b>0);relative[key]=dict(point=(cp[key]-sp[key])/sp[key] if sp[key]>0 else None,ci95=interval(rep,np),zero_control=sp[key]==0,positive_candidate_against_zero=sp[key]==0 and cp[key]>0)
        flags=dict(broader_budget_loss={k:cp[k+'_mean']<sp[k+'_mean']-.005 for k in ('B250','B2000')},zero_B15_increase=cp['B15_zero']>sp['B15_zero']+.01,unreachable90_increase=cp['inverse90_unreachable']>sp['inverse90_unreachable']+.01,p95_severity_increase=cp['severity_p95']>1.10*sp['severity_p95'],reachable_inverse90_p95_increase=None if not math.isfinite(cp['inverse90_reachable_p95']) or not math.isfinite(sp['inverse90_reachable_p95']) else cp['inverse90_reachable_p95']>1.10*sp['inverse90_reachable_p95'])
        flags_flat=list(flags['broader_budget_loss'].values())+[flags[k] for k in ('zero_B15_increase','unreachable90_increase','p95_severity_increase','reachable_inverse90_p95_increase')];any_harm=any(v is True for v in flags_flat);harm_defined=all(v is not None for v in flags_flat)
        contrasts[str(update)]=dict(candidate=candidate,control=control,absolute=absolute,relative=relative,primary_B15_adjusted9875=adjusted,point_harm_flags=flags,descriptive_other_budget_loss={k:cp[k+'_mean']<sp[k+'_mean']-.005 for k in ('B100','B1000','B10000')},any_point_harm=any_harm,harm_defined=harm_defined,quality_margin_status='useful_margin_supported' if lo>.005 else ('scoped_negative_for_useful_margin' if hi<.005 else 'unresolved'),displayed_harm_supported=hi<0,final_quality_criterion=(lo>.005 and harm_defined and not any_harm) if update==163840 else None,near_far_surrogate10percent=relative['near_far_D_mean']['point'] is not None and relative['near_far_D_mean']['point']<=-.1,interpretation='Qualitycriteria only. Fullimplementation/exposure/serving andscientificreview remainrequiredforutility. Halfcheckpointdescriptive; no adaptation ofhorizon,source,gate orpromotion. B250/B2000 aretheexpresslyenumeratedinheritedharmbudgets; remainingbudgetskeepdescriptivelossflags,notnewvetoes.')
    return dict(dataset=ds,profiles=records,contrasts=contrasts,rank=bind(spec['rank_result']),severity=bind(spec['severity_result']),cohorts=bind(spec['cohort_result']),bootstrap=dict(replicates=2000,seed=271028,generator='NumPyPCG64',unit='Wholequeryfamily, ascendinguniqueIDs, drawsamefamilycountwithreplacement; preserveallmemberqueries; point-weightedmeans fromreplicatedpoints',pairing='Sameorderedfamilydraws for allmaps/checkpoints/cohortsinrole; separateoriginaldatasetpopulations; fixedfourcontrast Bonferroniallocation retained.',primary_interval_level=.9875,descriptive_interval_level=.95,quantiles='Queryp95leftempiricalceil(.95*n)-1, samerulefiniteinverse; bootstrappercentilelinear extendedtoinfinity; no unreachable removalfrompopulationstatistics.'),validity='Savedcompletefractional-source profiles andpairedqueryidentities checked; exposure andserving validity recordedseparately.',mechanism='Surrogate D/clamp/hidden/path results descriptive; notdisplayedrank substitution.',utility='Candidatequality findings conditionalonfixedfits/support/sourcearithmetic/exposeddevelopmentfamilies. Harmabsence isnot proofofsafety.',promotion='Not assessed; no confirmation/reserve opened.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);start=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=evaluate(spec,out,np,torch);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
