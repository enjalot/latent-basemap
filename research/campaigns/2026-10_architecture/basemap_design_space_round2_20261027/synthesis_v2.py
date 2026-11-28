"""Read-only scientific contrasts; preserve original gates and expose their scope."""
from .common import *
from .jobs import spec, enqueue
from .substrate import DATASETS
from .students import ARMS
from . import panels
import numpy as np
import sys, time
REG = ROOT/'registrations/synthesis-v2.json'


def register():
    from experiments.basemap_design_space_20261027 import code_learning_screen
    immutable(REG, dict(status='registered', experiment_id='BDS-R2-synthesis-v2', created_utc=now(), campaign=bind(ROOT/'campaign.json'), source=bind(__file__), interval_source=bind(code_learning_screen.__file__),
        role='Read-only synthesis of the fixed experimental roster, including failures and all panels. Some initial outcomes were already exposed before this analysis registration. This is neither a new confirmation set nor a replacement of original gates.',
        contrasts='Every student versus its matched trained native control and versus frozen parent on all four panels; original alpha=.005 and B15>.005/B250>-.005 per development panel. Teacher 2x2 main effects and interaction are descriptive95% intervals. Propagation distinct-minus-average and bias-minus-fixed are descriptive95% intervals. Growth keeps original six per-dataset tests and adds paired99% arrival differences. Serving keeps original alpha=.05/12 and margins; one fixed128-probe continuation reported separately.',
        multiplicity='The original student registration did not designate one of the two development reference populations as the unique primary panel. Show both with original gates; do not retrospectively select a panel or claim global family control. Supplementary sensitivity intervals use20 teacher and40 propagation endpoints per dataset (including zero native contrasts), and16 serving endpoints. These are explicitly not replacement gates. No family-wide positive claim rests on the understated original count.',
        propagation='Re-evaluate the same fixed validation pair predictions against matched-time insertion targets and original targets. Keep training-prevalence constant reference unchanged. Pair losses are conditional empirical means; shared pair endpoints preclude naive independent-pair confidence intervals. Source retrieval has paired query-family intervals. Native arm calibration KL is a diagnostic, not its fitted loss.',
        populations='Development query families are certified for the selected panel; training query rows have row bootstrap only, except growth with full family closure. Context-teacher maps are query-conditioned oracle layouts, not a single deployable map. Stitch control is source-aware IDW, not a pointwise neural projector. Free coordinates are fitted rows only. All intervals condition on this one fitted model/arrival order; no fit-seed or dataset-universality claim.',
        source_profiles='Link unchanged full score artifacts for all six budgets, inverse/zero tails, coverage, source excess, density, movement, collisions and actual costs. Narrow primary decisions never replace these profiles.',
        forecast=dict(cpu_seconds_each=600, threads=2, host_gib=6, total_cpu_h_upper=4.5, new_disk_gib=.05), stopping='No tuning or additional numerical fit is admitted by this synthesis. Missing or invalid evidence remains unresolved.'))
    for ds in DATASETS:
        teacher_deps=[ROOT/'scores'/f'teacher-{ds}-{a}.json' for a in ARMS['teacher']]+[ROOT/'reports'/f'teacher-profile-{ds}.json',ROOT/'scores'/f'stitch-proxy-{ds}.json']
        add('teacher',ds,teacher_deps)
        add('propagation-ready',ds,[ROOT/'reports'/f'propagation-ordering-{ds}.json']+[ROOT/'scores'/f'propagation-{ds}-{a}.json' for a in ARMS['propagation']])
        add('growth',ds,[ROOT/'scores'/f'growth-{ds}-{a}.json' for a in ['simultaneous','random_batches','coherent_batches']])
        add('serving',ds,[ROOT/'reports/serving-balanced-latency-v1.json']+[ROOT/'scores'/f'serving-probe128-{ds}-{w}.json' for w in [32,96]])


def outpath(kind,ds): return ROOT/'reports'/f'synthesis-{kind}-{ds}-v2.json'
def add(kind,ds,deps):
    j=spec('26-synthesis-'+kind+'-'+ds+'-v2',MODULE+'.synthesis_v2',['run',kind,ds],threads=2,memory=6,seconds=600,disk=.005,outputs=[outpath(kind,ds)],card='shared',experiment='BDS-R2-synthesis-v2',registration=REG,sources=[__file__,panels.__file__,Path(__file__).with_name('common.py')],category='closeout')
    enqueue(j,[dict(path=str(p),status='complete') for p in deps])


def ci(value,groups,alpha=.05):
    from experiments.basemap_design_space_20261027.code_learning_screen import interval
    return interval(value,groups,alpha)
def arrays(profile): return dict(np.load(checked(profile['arrays'])))
def gate(v,index,margin):
    lo,hi=np.asarray(v['adjusted_ci'])[:,index]
    return dict(margin=margin,mean=v['mean'][index],lower=float(lo),upper=float(hi),decision='established' if lo>margin else 'below_margin' if hi<=margin else 'unresolved')
def contrast(a,b,groups,alpha=.05,robust_alpha=None):
    np.testing.assert_array_equal(a['actual_budget'],b['actual_budget'])
    np.testing.assert_array_equal(a['truth_ids'],b['truth_ids'])
    value=dict(recall=ci(a['recall']-b['recall'],groups,alpha),zero=ci((a['recall']==0).astype(float)-(b['recall']==0).astype(float),groups,alpha))
    if robust_alpha is not None:value['supplementary_recall']=ci(a['recall']-b['recall'],groups,robust_alpha)
    return value


def students(kind,ds):
    reports={a:read(ROOT/'scores'/f'{kind}-{ds}-{a}.json') for a in ARMS[kind]};native=read(ROOT/'scores'/f'native-{ds}.json');records={};factorial={}
    for panel in native['panels']:
        _,truth=panels.load_panel(ds,panel);groups=truth['query_groups'];levels=['0'] if kind=='teacher' else ['0','1'];record={};data={}
        for arm,v in reports.items():
            data[arm]={};record[arm]={}
            for level in levels:
                x=arrays(v['panels'][panel][level]);data[arm][level]=x
                control=arrays(reports['native']['panels'][panel][level]);frozen=arrays(native['panels'][panel]);comp=contrast(x,control,groups,.005,.05/(20 if kind=='teacher' else 40))
                record[arm][level]=dict(profile=v['panels'][panel][level],versus_matched_native=comp,versus_frozen_parent=contrast(x,frozen,groups),registered_panel_gates=dict(B15=gate(comp['recall'],0,.005),B250=gate(comp['recall'],1,-.005)) if panel.startswith('dev_') else None)
        records[panel]=dict(population='exposed development query families' if panel.startswith('dev_') else 'historical fitted training queries, row bootstrap only',arms=record)
        if kind=='teacher':
            r,f,a,fa=[data[k]['0']['recall'] for k in ['relational','frame','anchor','frame_anchor']]
            factorial[panel]=dict(frame_effect=ci((f-r+fa-a)*.5,groups),anchor_effect=ci((a-r+fa-f)*.5,groups),interaction=ci(fa-f-a+r,groups))
        else:
            factorial[panel]={}
            for level in levels:
                factorial[panel][level]={}
                for name,left,right in [('bias_effect','cal_distinct_bias','cal_distinct'),('calibration_effect','cal_distinct','raw_distinct'),('distinct_minus_average','cal_distinct_bias','cal_average_bias')]:
                    factorial[panel][level][name]=contrast(data[left][level],data[right][level],groups)
    return dict(score_sources={a:bind(ROOT/'scores'/f'{kind}-{ds}-{a}.json') for a in ARMS[kind]},frozen_source=bind(ROOT/'scores'/f'native-{ds}.json'),panels=records,mechanism_contrasts=factorial,
        original_gates_unchanged=True,complete_family_control_claimed=False,primary_reference_panel_ambiguity='Both registered development reference panels retained; neither selected retrospectively.',supplementary_alpha=.05/(20 if kind=='teacher' else 40),scope='One fixed seed; conditional query uncertainty only.')


def teacher(ds):
    result=students('teacher',ds);tpath=ROOT/'data'/ds/'teachers.json';t=read(tpath);p=read(ROOT/'reports'/f'teacher-profile-{ds}.json');oracle={}
    for population,item in t['panels'].items():
        oracle[population]=dict(local_teacher_minus_native=item['teacher_minus_native'],full_reference_teacher_minus_native=item['global_teacher_minus_native'],local_gain_gate=gate(item['teacher_minus_native'],0,.05),outside_loss_descriptive=item['global_minus_local'],outside_top15_fraction=item['outsider_top15_fraction'],means=item['means'],zero=item['zero'],local_global_truth_warning='Local and global panels have different source-neighbor populations and actual budgets. Their subtraction is descriptive, not an isolated causal estimate of outsider interference. The full-reference teacher-versus-native contrast holds source truth fixed.')
    result.update(target_source=bind(tpath),teacher_profiles=bind(ROOT/'reports'/f'teacher-profile-{ds}.json'),oracle=oracle,training_coverage=t['training_coverage'],overlap_coordinate_rms_ratio=t['overlap_coordinate_rms']/t['native_coordinate_rms'],stitch=read(ROOT/'scores'/f'stitch-proxy-{ds}.json'),stitch_source=bind(ROOT/'scores'/f'stitch-proxy-{ds}.json'),local_students={a:read(ROOT/'scores'/f'teacher-{ds}-{a}.json')['local'] for a in ARMS['teacher']})
    return result


def propagation(ds):
    from scipy.special import expit
    from .propagation_targets import kl
    result=students('propagation',ds);folder=ROOT/'data'/ds;p=read(folder/'propagation.json');extension=read(ROOT/'reports'/f'propagation-extension-{ds}.json');targets=np.load(checked(p['arrays']));new=np.load(checked(extension['arrays']));rel=np.load(folder/'relations.npz');pair=rel['validation_pairs'];n=read(folder/'native.json');fixed={}
    for arm in ARMS['propagation']:
        f=read(ROOT/'fits'/f'propagation-{ds}-{arm}'/'fit.json');fixed[arm]={}
        for level in [0,1]:
            prefix='raw' if arm=='raw_distinct' else 'cal';t=16 if level==0 else 1;z=np.load(checked(f['maps']['dev_queries'][str(level)]));d=((z[pair[:,0]]-z[pair[:,1]])**2).sum(1).clip(1e-12);bias=f['pair_diagnostics']['validation'][str(level)]['bias'];q=expit(-np.log(n['a'])-n['b']*np.log(d)+bias).clip(1e-7,1-1e-7)
            fitp=targets['fit_'+prefix+'_t'+str(t)];prior=targets['validation_'+prefix+'_t'+str(t)];matched=new[prefix+'_t'+str(t)]
            if arm=='cal_average_bias':fitp=(targets['fit_cal_t1']+targets['fit_cal_t16'])*.5;prior=(targets['validation_cal_t1']+targets['validation_cal_t16'])*.5;matched=(new['cal_t1']+new['cal_t16'])*.5
            mu=float(fitp.mean());oldkl=float(kl(prior,q).mean());assert abs(oldkl-f['pair_diagnostics']['validation'][str(level)]['kl'])<1e-6
            fixed[arm][str(level)]=dict(fitted=f['pair_diagnostics']['fit'][str(level)],original_dev=f['pair_diagnostics']['validation'][str(level)],matched_dev=dict(kl=float(kl(matched,q).mean()),constant_kl=float(kl(matched,mu).mean()),target_mean=float(matched.mean()),q_mean=float(q.mean())),constant_training_mean=mu,fit_mechanism_pass=f['pair_diagnostics']['fit'][str(level)]['kl']<=.9*f['pair_diagnostics']['fit'][str(level)]['constant_kl'])
    ordering=read(ROOT/'reports'/f'propagation-ordering-{ds}.json');free={}
    if ordering['admit_free_coordinates']:
        for arm in ['bounded','unbounded']:
            f=read(ROOT/'fits'/f'freeprop-{ds}-{arm}'/'fit.json');s=read(ROOT/'scores'/f'freeprop-{ds}-{arm}.json');free[arm]=dict(fit=f,score=s,source=bind(ROOT/'scores'/f'freeprop-{ds}-{arm}.json'),mechanism_pass={level:v['kl']<=.9*v['constant_kl'] for level,v in f['checkpoints']['32768'].items()})
    result.update(target_diagnostics=p['diagnostics'],matched_time_extension=extension,fixed_predictions_reassessed=fixed,ordering=ordering,free_coordinates=free,pair_uncertainty='All fixed pair means are descriptive; repeated shared endpoints are not independent observations. No naive pair bootstrap or fit-seed claim.',level_disagreement={a:read(ROOT/'scores'/f'propagation-{ds}-{a}.json')['level_disagreement'] for a in ARMS['propagation']})
    return result


def growth(ds):
    g=read(ROOT/'data'/ds/'growth.json');a=read(checked(g['audit']));roles=np.load(checked(a['roles']));reports={arm:read(ROOT/'scores'/f'growth-{ds}-{arm}.json') for arm in ['simultaneous','random_batches','coherent_batches']};arrival={};gates={}
    for arm,v in reports.items():
        gates[arm]=dict(new_B15=gate(v['cohorts']['new']['delta'],0,.005),old_B15=gate(v['cohorts']['old']['delta'],0,-.005),old_exactly_unchanged=v['old_exactly_unchanged'])
    for left,right in [('random_batches','simultaneous'),('coherent_batches','simultaneous'),('coherent_batches','random_batches')]:
        x=arrays(reports[left]['profiles']['candidate'])['recall'];y=arrays(reports[right]['profiles']['candidate'])['recall'];arrival[left+'-minus-'+right]={pop:ci((x-y)[ix],roles['query_components'][ix],.01) for pop,ix in [('old',np.arange(512)),('new',np.arange(512,1536))]}
    return dict(profiles=reports,original_gates=gates,arrival_contrasts=arrival,qualification=read(ROOT/'reports'/f'growth-qualification-{ds}.json'),fits={arm:read(ROOT/'fits'/f'growth-{ds}-{arm}'/'fit.json') for arm in reports},source_preparation=bind(ROOT/'data'/ds/'growth.json'),full_family_audit=bind(checked(g['audit'])),scope='Fitted-coordinate population only. Arrival rule changes both exposure age and optimizer history; one order instance per rule. Common final all-visible block does not equalize lifetime exposure. Old coordinates exactly fixed does not guarantee old neighbor rankings stay fixed.')


def serving(ds):
    timing=read(ROOT/'reports/serving-balanced-latency-v1.json');a=read(ROOT/'data'/ds/'audit.json');groups=np.load(checked(a['artifacts']['dev_queries']['roles']))['components'];records={}
    for width in [32,96]:
        v=read(ROOT/'scores'/f'serving-{ds}-{width}.json');probe=read(ROOT/'scores'/f'serving-probe128-{ds}-{width}.json');measure=timing['records'][ds+'-'+str(width)];results=v['results'];comparisons={}
        for name,left,right,margin in [('flat_codec','flat-sq8','flat-fp32',-.005),('ivf_codec','ivf-sq8','ivf-fp32',-.005),('fp32_candidate','ivf-fp32','flat-fp32',-.01),('sq8_candidate','ivf-sq8','flat-sq8',-.01)]:
            x=arrays(results[left])['recall']-arrays(results[right])['recall'];original=ci(x,groups,.05/12);comparisons[name]=dict(original=original,supplementary=ci(x,groups,.05/16),B15=gate(original,0,margin),B250=gate(original,1,margin))
        costs={};basebytes=results['flat-fp32']['bundle_bytes']+measure['native_query_model_bytes']
        for index,endpoint in enumerate(measure['endpoint_order']):
            key='ivf-sq8' if endpoint.startswith('ivf') else endpoint;complete=results[key]['bundle_bytes']+measure['native_query_model_bytes'];costs[endpoint]=dict(complete_reference_and_query_model_bytes=complete,reference_bundle_bytes=results[key]['bundle_bytes'],native_query_model_bytes=measure['native_query_model_bytes'],byte_saving=1-complete/basebytes,p95_ms=measure['p95_ms'][index],p95_ratio=measure['p95_ratio_vs_flatfp32'][index],p95_ratio_ci95=np.asarray(measure['ratio_ci95'])[:,1,index].tolist(),cost_point_gate=(complete<=.8*basebytes and measure['p95_ratio_vs_flatfp32'][index]<=.8))
        records[str(width)]=dict(initial=v,probe128=probe,original_contrasts=comparisons,balanced_cost=costs,timing=measure,
            gate_scope='Original per-contrast quality margins remain unchanged. Understated multiplicity prevents a complete-family claim. Probe128 is a new bounded diagnostic; initial32 outcomes remain the original recipe result.',
            serving_scope='Single-process warm index search,4CPUthreads,4096returned candidates; excludes source embedding, network transfer, UI and rendering. Complete bundle includes query native model, PCA and existing reference IDs/native cache; reconstruction arrays and research duplicates are separately charged as campaign storage.')
    return dict(widths=records,qualification=read(ROOT/'reports'/f'serving-qualification-{ds}.json'),timing_source=bind(ROOT/'reports/serving-balanced-latency-v1.json'),native_display_bitwise_unchanged=True)


def run(kind,ds):
    from threadpoolctl import threadpool_limits
    started=time.monotonic()
    if kind=='propagation-ready':
        ordering=read(ROOT/'reports'/f'propagation-ordering-{ds}.json');deps=[ROOT/'reports'/f'propagation-extension-{ds}.json']
        if ordering['admit_free_coordinates']:deps += [ROOT/'scores'/f'freeprop-{ds}-{a}.json' for a in ['bounded','unbounded']]
        add('propagation',ds,deps);result=dict(admit_free_coordinates=ordering['admit_free_coordinates'],analysis_dependencies=list(map(str,deps)))
    else:
        with threadpool_limits(limits=2):result=globals()[kind](ds)
    immutable(outpath(kind,ds),dict(status='complete',experiment_id='BDS-R2-synthesis-v2',registration=bind(REG),question=kind,dataset=ds,results=result,elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
