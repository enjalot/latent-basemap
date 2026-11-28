"""Full M4 current and fixed-original profiles from immutable named view ranks."""
from pathlib import Path
import copy
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_r4_profiles_v1 import unbundle
from .owner_r4_truth_v1 import bundle
from .owner_m4_truth_v1 import Rows
from .architecture_profiles_v1 import point_window_rank,score_from_rank
from .architecture_tail_profiles_v1 import source_excess,distribution
from .architecture_inverse_v1 import inverse_mass_thresholds
from .architecture_rank_v1 import truth_identity
from .architecture_truth_v1 import complete_truth_identity
from .m4_inverse_v1 import single_view_inverse
from experiments.benchmark_20261019.truth import array_sha256


def choose_rank(ranks,selected,truth):
    selected=np.asarray(selected,np.int64);flat=np.repeat(selected,np.diff(truth['offsets']));result=dict(ranks[0])
    for key in ('rank_strictly_closer','rank_tie_count'):
        values=ranks[0][key].copy()
        for view in range(len(ranks)):values[flat==view]=ranks[view][key][flat==view]
        result[key]=values
    for key in ('map_top15_reference_positions','map_top15_distance_squared','eligible_reference_count'):
        values=ranks[0][key].copy()
        for view in range(len(ranks)):values[selected==view]=ranks[view][key][selected==view]
        result[key]=values
    result['backend']='m4-whole-query-single-named-view-composition-v1';result['selection_sha256']=array_sha256(selected)
    return result


def inverse(profile,truth,kind):
    if truth['scope']=='current_reference':return single_view_inverse(profile,truth,view_kind=kind)
    if truth['scope']!='fixed_original_truth_competition' or not truth.get('original_truth_binding'):raise ValueError('Authenticated preserved original target required')
    literal=inverse_mass_thresholds(profile,[1.,3.,5.,10.,15.]);budgets=literal['inverse_budgets'].copy();missing=np.empty(len(budgets),np.int64)
    for row in range(len(budgets)):
        lo,hi=profile['truth_offsets'][row:row+2];s=profile['rank_strictly_closer'][lo:hi];t=profile['rank_tie_count'][lo:hi];missing[row]=int((s<0).sum());budgets[row,-1]=np.inf if missing[row] else np.max(s+t)
    return dict(inverse_budgets=budgets,unreachable=np.isposinf(budgets),missing_positive_support_items=missing,literal_fp64_mass15_inverse=literal['inverse_budgets'][:,-1],literal_fp64_mass15_unreachable=literal['unreachable'][:,-1],full_view_recovered_mass=literal['full_view_recovered_mass'],full_target_diagnostic_disagreement=budgets[:,-1]!=literal['inverse_budgets'][:,-1],scope='Same registered M4 complete-positive-support semantics applied to authenticated fixed original65536 target table; expanded262144 competing references. No target reselection.',view_kind=kind)


def summaries(profile,masks):
    result={}
    for name,mask in masks.items():
        count=int(mask.sum());row=dict(queries=count)
        row['scalar']={key:distribution(profile[key][mask]) for key in ('utility','coverage','excluded_mass','eligible_reference_count','map_top15_source_excess','map_top15_source_mean_ratio')}
        row['per_budget']={key:[distribution(profile[key][mask,j]) for j in range(6)] for key in ('recall','conditional_recall','eligible_but_missed','actual_budget','zero_recovery')}
        row['inverse']=[distribution(profile['inverse_budgets'][mask,j]) for j in range(5)]
        row['payload_p90']=None if not count else float(np.quantile(profile['eligible_reference_count'][mask],.9,method='higher'))
        result[name]=row
    return result


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic();guard=threadpool_limits(1);qsource=rsource=None
    try:
        source=read(checked(spec['source_result']))['result'];projection=read(spec['projection_result'])['result'];policies=read(spec['policy_result'])['result'];utility=read(spec['utility_result'])['result'];truth_record=read(spec['truth_result'])['result'];truth=unbundle(truth_record['truth']);roles=source['roles'];tier=spec['references'];scope=spec['truth_scope']
        def array(binding):return np.load(checked(binding),allow_pickle=False)
        qi=array(roles['query']['ids']);qf=array(roles['query']['families']);ri=array(roles['reference']['ids'])[:tier];rf=array(roles['reference']['families'])[:tier];qo=array(projection['owners']['query']);ro=array(projection['owners']['reference'])[:tier]
        if scope=='fixed_original_truth_competition':
            if tier!=262144 or truth_record['references']!=65536:raise ValueError('Exact nested65536-to262144 pair required')
            original=truth_record['truth'];truth=copy.deepcopy(truth);truth.update(scope=scope,original_truth_binding=original,registered_density_pair=spec['scientific'],reference_ids_set_sha256=array_sha256(np.sort(ri)),reference_ids_ordered_sha256=array_sha256(ri),reference_families_sha256=array_sha256(rf));truth['complete_truth_identity']=complete_truth_identity(truth);truth['rank_truth_identity']=truth_identity(truth)
            dest=out/'retained/fixed-original-truth.json';write(dest,bundle(dest.with_suffix('.npz'),truth));truth_binding=bind(dest)
        else:
            if scope!='current_reference' or truth_record['references']!=tier:raise ValueError('Current full reference truth required')
            truth_binding=truth_record['truth']
        qsource=Rows(roles['query']);rsource=Rows(roles['reference'],np.arange(tier));tree=read(checked(source['tree']));margin=array(projection['margins']['query']);boundary=margin<tree['boundary_threshold']
        common={'all':np.ones(len(qi),bool),'training-frozen-boundary':boundary};common.update({'owner'+str(o):qo==o for o in range(16)})
        profiles={};summaries_out={};ranks={};values={};timing={};cover=None
        def publish(name,rank,local=True,selected=None,oracle=False,bank=None):
            nonlocal cover
            begun=time.monotonic();profile=score_from_rank(qi,ri,truth,rank,query_families=qf,reference_families=rf,query_charts=qo if local else None,reference_charts=ro if local else None,truth_scope=scope,budget_rounding_rule='ceil')
            if local:
                if cover is None:cover=profile['coverage'].copy()
                elif not np.array_equal(cover,profile['coverage']):raise ValueError('All local policies must have identical exact coverage')
            profile.update(utility=profile['recall'][:,:3]@np.asarray([.5,.3,.2]),zero_recovery=profile['recall']==0,owner=qo,boundary=boundary,**source_excess(qsource,rsource,profile,truth))
            inv=inverse(profile,truth,'point_selected_single_view' if selected is not None else 'fixed_named_view');profile.update(inv)
            masks=dict(common)
            if selected is not None:profile['selected_view']=np.asarray(selected,np.int64)
            if bank is not None:
                counts=np.asarray(utility['fixed'][bank]['counts']);masks['no-fit-owner']=counts[qo]==0;profile['no_fit_owner']=masks['no-fit-owner']
                if selected is not None:
                    defaults=np.asarray(utility['fixed'][bank]['selected'])[qo];profile['selected_default']=selected==defaults;masks['default-selected']=profile['selected_default'];masks['nondefault-selected']=~profile['selected_default']
            else:masks['no-fit-owner']=np.zeros(len(qi),bool)
            # W's absent-positive fit anchors are a training diagnostic. New
            # query zero eligible mass is reported separately, without claiming
            # it was a dropped training record.
            masks['W-zero-positive-mass']=profile['coverage']==0
            summary=summaries(profile,masks);directory=out/'retained'/name;directory.mkdir();write(directory/'profile.json',bundle(directory/'profile.npz',profile));write(directory/'summary.json',summary)
            profiles[name]=dict(profile=bind(directory/'profile.json'),summary=bind(directory/'summary.json'),oracle=oracle,truth=truth_binding,scope=scope,local=local,selected_view_scope='One whole named view perquery, same reference function for every record and budget.' if selected is not None else 'Fixed named coordinate function.')
            values[name]=profile;timing[name]=time.monotonic()-begun;write(out/'progress.json',dict(completed=list(profiles),elapsed_seconds=time.monotonic()-started))
        qr=array(projection['root']['query']);rr=array(projection['root']['reference'])[:tier]
        for label,local in (('F0-all',False),('F0-filter',True)):
            rank=point_window_rank(qr,rr,qi,ri,truth,query_families=qf,reference_families=rf,query_charts=qo if local else None,reference_charts=ro if local else None);ranks[label]=rank;publish(label,rank,local)
        for name in ('W0','W+','I','D'):
            qm=array(projection['maps'][name]['query']);rm=array(projection['maps'][name]['reference'])[:tier];ranks[name]=[]
            for view in range(qm.shape[1]):
                rank=point_window_rank(qm[:,view],rm[:,view],qi,ri,truth,query_families=qf,reference_families=rf,query_charts=qo,reference_charts=ro);ranks[name].append(rank);publish(name if name in ('W0','W+') else name+'-view'+str(view),rank,bank=name if name in ('I','D') else None)
        w=np.asarray(utility['wide_release']['selected'])[qo];publish('W-released',choose_rank([ranks['W0'][0],ranks['W+'][0]],w,truth),selected=w)
        diagnostics={}
        for name in ('I','D'):
            selected=np.asarray(utility['fixed'][name]['selected'])[qo];publish(name+'-fixed',choose_rank(ranks[name],selected,truth),selected=selected,bank=name)
            for kind,label in (('linear','linear'),('mlp','MLP')):
                selected=array(policies['policies'][name+'_'+kind]['query']['selected']);publish(name+'-'+label,choose_rank(ranks[name],selected,truth),selected=selected,bank=name)
            named=[values[name+'-view'+str(v)] for v in range(3)];us=np.stack([p['utility'] for p in named],axis=1);selected=us.argmax(axis=1);publish(name+'-U-oracle',choose_rank(ranks[name],selected,truth),selected=selected,oracle=True,bank=name)
            recall=np.stack([p['recall'] for p in named],axis=1);selected_per_budget=recall.argmax(axis=1);oracle=recall.max(axis=1);dest=out/'retained'/f'{name}-per-budget-oracle.json'
            write(dest,bundle(dest.with_suffix('.npz'),dict(recall=oracle,selected_view_by_budget=selected_per_budget,coverage=named[0]['coverage'],query_ids=qi,scope='Diagnostic changing-view oracle; not a servedmap, common selector, utility oracle or inverse-budget policy. No utility/model selection uses this output.')));diagnostics[name+'-per-budget-oracle']=bind(dest)
            # Explicit source-item overlap counts from exact fractional ranks.
            # Threshold0/1 support sets are not a virtual multi-view union and
            # do not assume a coupling between map boundary lotteries.
            overlap=np.zeros((len(qi),3,6,2),np.float64);pairs=((0,1),(0,2),(1,2))
            for row in range(len(qi)):
                lo,hi=truth['offsets'][row:row+2];mass=truth['weights'][lo:hi];credits=[]
                for p in named:
                    s=p['rank_strictly_closer'][lo:hi];t=p['rank_tie_count'][lo:hi];valid=s>=0;v=np.zeros((6,len(s)),np.float64);v[:,valid]=np.clip((p['actual_budget'][row,:,None]-s[valid])/t[valid],0,1);credits.append(v)
                for pair,(a,b) in enumerate(pairs):
                    overlap[row,pair,:,0]=(((credits[a]>0)&(credits[b]>0))*mass).sum(axis=1)/15
                    overlap[row,pair,:,1]=(((credits[a]==1)&(credits[b]==1))*mass).sum(axis=1)/15
            dest=out/'retained'/f'{name}-source-recovery-overlap.json';write(dest,bundle(dest.with_suffix('.npz'),dict(source_mass_fraction=overlap,pairs=np.asarray(pairs),threshold_labels=np.asarray(['positive_credit_in_both','full_credit_in_both']),scope='Descriptive exact source-item support overlaps, all6budgets. No assumed cross-map tie lottery coupling or servedunion.')));diagnostics[name+'-source-recovery-overlap']=bind(dest)
        write(out/'result.json',dict(status='complete',result=dict(profiles=profiles,diagnostics=diagnostics,truth=truth_binding,references=tier,truth_scope=scope,policy=bind(spec['policy_result']),projection=bind(spec['projection_result']),scientific=spec['scientific'],timing=timing,scope='All11basepolicies,6namedviews,2single-viewutilityoracles,2changing-viewbudgetdiagnostics. Fullquality/tail/coverage/inverse/source-excess/owner/boundary profiles; no promotion until paireduncertainty andscientificreview.'),elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise
    finally:
        if qsource is not None:qsource.close()
        if rsource is not None:rsource.close()


if __name__=='__main__':main(sys.argv[1])
