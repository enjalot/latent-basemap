"""Two learned scales: matched relational supervision, explicit capacity controls."""
from .common import *
from .jobs import enqueue,spec
import sys
import time
import numpy as np

REG=ROOT/'registrations/scale-sharing-screen-v1.json'
OUT=ROOT/'reports/scale-sharing-screen-v1.json'
ARMS=['static','independent','shared','width','independent_matched']
CHECKPOINTS=[8192,16384]


def register():
    from . import scale_models as sm,p1_evaluate
    from experiments.scale_explained_20261026 import map_score
    from experiments.benchmark_20261019 import metrics,truth
    from experiments.openalex_scale48_20261024 import public_source
    q=read(ROOT/'reports/scale-student-qualification-v1.json');assert q['qualification_passed']
    assert all(v['forecast16384_fit_seconds']+40<240 for v in q['arms'].values())
    immutable(REG,dict(status='registered',experiment_id='BDS-P1-B-sharing-screen-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),source=bind(__file__),models=bind(sm.__file__),
        qualification=bind(ROOT/'reports/scale-student-qualification-v1.json'),
        substrate=bind(ROOT/'reports/scale-student-data-v2.json'),
        parent_contract=bind(ROOT/'registrations/p1-useful-detail-full-support-v1.json'),
        external_evaluation=bind(ROOT/'registrations/p1-evaluation-v1.json'),
        parent_projection=bind(ROOT/'reports/p1-projection-v1.json'),
        cohorts=bind(ROOT/'reports/p1-control-cohorts-v1.json'),
        teacher=bind(ROOT/'reports/local-teacher-quality-v1.json'),
        hypothesis='Sharing one residual function across two distinct learned relation targets may improve the quality/cost frontier over a static compromise or independent functions. A switched single residual cannot establish this.',
        arms=ARMS,parameters={a:q['arms'][a]['parameters'] for a in ARMS},
        parameter_matching='Shared673858, static-width673655 and independent311x2=673630 differ by<0.04%. Independent512x2 has1314820 parameters; report its unchanged single-endpoint compute separately. All also depend on the same frozen12595714-parameter overview.',
        training=dict(successful_updates=16384,checkpoints=CHECKPOINTS,pairs_per_update=512,
            exposure='4194304 pairs per learned level, same immutable schedule across every architecture. Independent heads receive half the updates each; shared/static receive both. Equal aggregate pair events, not equal FLOPs.',
            optimizer='AdamW3e-4,weight_decay.01,cosine over16384,FP32,no AMP/TF32,finite gradients required.',
            objective='Huber(delta=.1) on map_distance/parent_scale versus teacher_distance/teacher_scale, plus.001 normalized squared fixed-anchor displacement. Training-only standardization and scales from substrate; all contexts including collapsed layouts retained.',
            parent_frame='Same cached parent training coordinates; overview parameters frozen. Serving recomputes the exact original overview from unit-normalized inputs. The standardized residual input is a common conditioning change, not an isolated contrast to native P1-A.'),
        evaluation=dict(external='Same exposed1024 development queries against all1M references, both checkpoints and both learned levels. Global eligibility; complete exact ties, six budgets, zero/quantile/inverse tails, coverage, source excess, density/collisions, native movement and turnover.',
            primary='Final shared minus static, width and independent_matched, separately at each learned level:6 contrasts,0.005 absolute B15 useful margin,99.1666667% pointwise paired family intervals for95% Bonferroni family coverage.',
            secondary='Prefix, full independent and parent contrasts, six-budget/source-density/parent-density/boundary profiles with95% descriptive paired family intervals. Never require every level to win to preserve a measured frontier.',
            mechanism='Held-out view2 contexts at each size, fit and validation-anchor roles: normalized pair Huber error; fitted16-row and independent-anchor recall; training-union membership.10% error reduction is a mechanism margin, not a utility substitute. Two-level output differences and static identity measured explicitly.',
            teacher_population='Local references31/255; source-aware IDW teacher anchor is a diagnostic, not a quality ceiling or deployable student. Collapsed teacher contexts remain in means and are counted.',
            uncertainty='One trained seed; external intervals condition on the fixed exposed panel and models. Local bootstrap unit is anchor identity; no independent confirmation or promotion.'),
        stopping='One fixed roster and common horizon, no outcome-dependent schedules or tuning. Explicit numeric checkpoints every1024 updates; incomplete exposure remains resource limited. Any changed objective/target requires a new identity.',
        forecast=dict(per_arm_gpu_stage_seconds=240,per_arm_cpu_score_wall_seconds=450,
            qualification_based_fit_seconds={a:q['arms'][a]['forecast16384_fit_seconds'] for a in ARMS},
            total_new_gpu_ceiling_hours=5*240/3600,per_arm_disk_gib=.6,total_new_cpu_reservation_core_hours=(5*240*5+5*450*3+300*3)/3600)))
    sources=[__file__,sm.__file__,p1_evaluate.__file__,public_source.__file__,metrics.__file__,truth.__file__,map_score.__file__,Path(__file__).with_name('common.py')]
    for arm in ARMS:
        fitout=ROOT/'fits'/('p1b-'+arm+'-v1')/'fit.json'
        enqueue(spec('p1b-fit-'+arm+'-v1',MODULE+'.scale_screen',['fit',arm],threads=4,memory=12,
            seconds=240,gpu=True,disk=.6,fit=True,outputs=[fitout],card='P1',experiment='BDS-P1-B-sharing-screen-v1',registration=REG,sources=sources))
        scoreout=ROOT/'scores/p1b-v1'/arm/'summary.json'
        enqueue(spec('p1b-score-'+arm+'-v1',MODULE+'.scale_screen',['score',arm],threads=2,memory=8,
            seconds=450,disk=.2,outputs=[scoreout],card='P1',experiment='BDS-P1-B-sharing-screen-v1',registration=REG,sources=sources),
            dependencies=[dict(path=str(fitout),status='complete')])
    enqueue(spec('p1b-report-v1',MODULE+'.scale_screen',['report'],threads=2,memory=4,seconds=300,disk=.05,
        outputs=[OUT],card='P1',experiment='BDS-P1-B-sharing-screen-v1',registration=REG,sources=sources),
        dependencies=[dict(path=str(ROOT/'scores/p1b-v1'/a/'summary.json'),status='complete') for a in ARMS])


def fit(arm):
    import torch
    from . import scale_models as sm,native_detail as nd,p1_evaluate
    from experiments.openalex_scale48_20261024.public_source import Source
    start=time.monotonic();r=read(REG)
    for key in ['source','models','qualification']:checked(r[key])
    p=read(checked(r['substrate']));v=read(checked(r['parent_contract']));b=read(checked(v['base']))
    sm.setup();data=sm.load_data(p);model=sm.ResidualLevels(arm,p['bound']).cuda();opt=sm.optimizer(model)
    folder=ROOT/'fits'/('p1b-'+arm+'-v1');folder.mkdir(parents=True,exist_ok=False)
    block=[];trace=[];tick=time.monotonic()
    for step in range(16384):
        block.append(sm.update(model,opt,data,step))
        if (step+1)%1024==0:
            torch.cuda.synchronize();trace.append(dict(updates=step+1,mean_relation_anchor_gradnorm=torch.stack(block).mean(0).cpu().tolist(),wall_seconds=time.monotonic()-tick));block=[]
            sm.save_checkpoint(folder/'checkpoints'/f'step{step+1}.pt',model,opt,step+1,dict(trace=trace,registration=bind(REG),schedule=p['artifacts']['pairs']))
    torch.cuda.synchronize();fit_seconds=time.monotonic()-tick
    del data,opt;torch.cuda.empty_cache()
    sys.path.insert(0,b['umap_vendor_site'])
    parent_state=torch.load(checked(v['model']),map_location='cpu',weights_only=False)['model_state_dict']
    native=nd.model_factory('flat',parent_state,p['bound'])(**v['training']);native._init_model(768);parent=native.model.eval().requires_grad_(False)
    _,_,_,_,selection,qi,ri,_=p1_evaluate.panel();control=read(checked(r['parent_projection']))
    transform=np.load(checked(p['artifacts']['feature-transform']));mean=transform['mean'];std=transform['std']
    source=Source('openalex-denseon');maps={};timings={};level_differences={}
    teacher=read(checked(r['teacher']));held=[a for a in teacher['records'] if a['view']==2]
    heldrows=np.unique(np.concatenate([np.load(checked(a['arrays']))['rows'] for a in held]))
    pilot=read(checked(v['pilot']));prep=read(checked(pilot['registration']))
    raw=np.load(checked(prep['gathered_vectors']),mmap_mode='r');oldbase=np.load(checked(prep['parent_train_coordinates']),mmap_mode='r')
    hx=np.asarray(raw[heldrows],np.float32);hx/=np.linalg.norm(hx,axis=1,keepdims=True);hstandard=(hx-mean)/std
    np.save(folder/'context-parent-positions.npy',heldrows);np.save(folder/'context-parent-coordinates.npy',np.asarray(oldbase[heldrows],np.float32))
    localmaps={}
    for update in CHECKPOINTS:
        state=torch.load(folder/'checkpoints'/f'step{update}.pt',map_location='cuda',weights_only=False)
        model.load_state_dict(state['model']);model.eval();maps[str(update)]={};localmaps[str(update)]={};tick=time.monotonic()
        for level in [1,2]:maps[str(update)][str(level)]={}
        for role,positions in [('dev_queries',selection),('ref_heldout',np.arange(len(ri)))]:
            outputs={level:np.empty((len(positions),2),np.float32) for level in [1,2]}
            original=np.load(checked(control['maps']['parent'][role]),mmap_mode='r')
            for begin in range(0,len(positions),8192):
                x=source.vectors(role,positions[begin:begin+8192],normalize=True)
                overview=nd.fixed_forward(parent,x);np.testing.assert_array_equal(overview,original[begin:begin+len(x)])
                for level in [1,2]:outputs[level][begin:begin+len(x)]=overview+sm.forward_fixed(model,(x-mean)/std,level)
            for level in [1,2]:
                path=folder/f'{update}-level{level}-{role}.npy';np.save(path,outputs[level]);maps[str(update)][str(level)][role]=bind(path)
            difference=np.linalg.norm(outputs[1]-outputs[2],axis=1)
            level_differences[f'{update}-{role}']=dict(mean=float(difference.mean()),quantiles=np.quantile(difference,[.5,.95,.99,1]).tolist(),exact_equal=bool(np.array_equal(outputs[1],outputs[2])))
            if arm in ('static','width'):assert np.array_equal(outputs[1],outputs[2])
        for level in [1,2]:
            z=np.asarray(oldbase[heldrows],np.float32)+sm.forward_fixed(model,hstandard,level)
            path=folder/f'{update}-level{level}-contexts.npy';np.save(path,z);localmaps[str(update)][str(level)]=bind(path)
        timings[str(update)]=time.monotonic()-tick
    source.close()
    immutable(folder/'fit.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),arm=arm,
        maps=maps,context_maps=localmaps,context_positions=bind(folder/'context-parent-positions.npy'),
        context_parent=bind(folder/'context-parent-coordinates.npy'),trace=trace,
        checkpoints={str(u):bind(folder/'checkpoints'/f'step{u}.pt') for u in CHECKPOINTS},
        exact_overview=True,static_identity_checked=arm in ('static','width'),level_differences=level_differences,
        trainable_parameters=sum(p.numel() for p in model.parameters()),frozen_parent_parameters=sum(p.numel() for p in parent.parameters()),
        pair_schedule=p['artifacts']['pairs'],target_schedule=p['artifacts']['target_distances'],
        pairs_per_level=p['pairs_per_level'],fit_seconds=fit_seconds,projection_seconds=timings,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def score(arm):
    from scipy.spatial.distance import pdist
    from scipy.stats import spearmanr
    from . import p1_evaluate
    from experiments.scale_explained_20261026 import map_score
    from experiments.benchmark_20261019 import metrics,truth
    from experiments.openalex_scale48_20261024.public_source import Source
    from threadpoolctl import threadpool_limits
    start=time.monotonic();r=read(REG);checked(r['source']);p=read(checked(r['substrate']))
    fp=ROOT/'fits'/('p1b-'+arm+'-v1')/'fit.json';f=read(fp);_,_,v,_,selection,qi,ri,t=p1_evaluate.panel()
    control=read(checked(r['parent_projection']));cohort=read(checked(r['cohorts']));source=Source('openalex-denseon')
    base={role:np.load(checked(a)) for role,a in control['maps']['parent'].items()}
    parent_top=np.load(checked(read(ROOT/'scores/p1-v1/parent/summary.json')['arrays']['map_top15_reference_ids']))
    teacher=read(checked(r['teacher']));held=[a for a in teacher['records'] if a['view']==2]
    pos=np.load(checked(f['context_positions']));cbase=np.load(checked(f['context_parent']))
    pilot=read(checked(v['pilot']));prep=read(checked(pilot['registration']));raw=np.load(checked(prep['gathered_vectors']),mmap_mode='r')
    trainrows=np.load(checked(p['artifacts']['parent_positions']));panels={};local={};folder=ROOT/'scores/p1b-v1'/arm
    with threadpool_limits(limits=2):
        for update in CHECKPOINTS:
            panels[str(update)]={};local[str(update)]={}
            for level in [1,2]:
                maps=f['maps'][str(update)][str(level)];q=np.load(checked(maps['dev_queries']));refs=np.load(checked(maps['ref_heldout']))
                result,witness=map_score.global_score(q,refs,qi,ri,t,dict(fit=bind(fp),checkpoint=update,level=level,global_eligibility=True))
                excess,receipt=metrics._top15_source_excess(source.store,source.arrays('ref_heldout')[0],source.vectors('dev_queries',selection),result,t['cutoff'],t['metric'])
                result['top15_source_distance_excess']=excess;saved=map_score.save(folder/str(update)/str(level),result)
                radius=np.sqrt(result['map_top15_distance_squared'][:,-1]);rho=float(spearmanr(t['cutoff'],radius).statistic)
                occupancy=np.histogram2d(refs[:,0],refs[:,1],bins=cohort['grid_edges'])[0]
                turnover=np.array([1-len(set(a)&set(b))/15 for a,b in zip(result['map_top15_reference_ids'],parent_top)])
                labels={key:np.load(checked(cohort['arrays'][key])) for key in ['source_density','parent_density','boundary']}
                panels[str(update)][str(level)]=dict(**saved,witnesses=witness,source_excess=metrics._distance_excess_summary(excess),source_read_receipt=receipt,
                    density=dict(source_map_k15_radius_spearman=rho if np.isfinite(rho) else None,exact_reference_collisions=len(refs)-len(np.unique(refs,axis=0)),
                        fixed_grid_empty_fraction=float(np.mean(occupancy==0)),fixed_grid_outside_rows=int(len(refs)-occupancy.sum())),
                    movement={key:np.quantile(np.linalg.norm(a-base[role],axis=1),[.5,.95,.99,1]).tolist() for key,a,role in [('queries',q,'dev_queries'),('references',refs,'ref_heldout')]},
                    turnover=dict(mean=float(turnover.mean()),quantiles=np.quantile(turnover,[.5,.95,.99]).tolist()),
                    cohort_means={key:{str(k):dict(rows=int((lab==k).sum()),means=result['recall'][lab==k].mean(0).tolist()) for k in np.unique(lab)} for key,lab in labels.items()})
                cm=np.load(checked(f['context_maps'][str(update)][str(level)]));records=[]
                for record in held:
                    # Each context size is evaluated at both learned levels, retaining cross-target behavior.
                    with np.load(checked(record['arrays'])) as a:
                        rows=a['rows'];ids=a['ids'];z=a['teacher_reference_coordinates'];selected=a['query_fitted_positions']
                        ri_local=ids[1:];qi_local=np.r_[ri_local[selected],ids[0]]
                        x=np.asarray(raw[rows],np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True)
                        tr=truth.build_truth(np.vstack((x[1:][selected],x[0])),x[1:],qi_local,ri_local,'cosine')
                        assert np.array_equal(tr['cutoff'],a['source_cutoff'])
                        coords=cm[np.searchsorted(pos,rows)];qm=np.vstack((coords[1:][selected],coords[0]))
                        sr=metrics.score_exact(qm,coords[1:],qi_local,ri_local,tr)
                        size=str(record['size']);td=pdist(np.asarray(z,np.float64))/p['training_scales']['teacher'][size]
                        sd=pdist(np.asarray(coords[1:],np.float64))/p['training_scales']['parent'][size]
                        err=np.abs(sd-td);huber=np.where(err<=.1,.5*err**2,.1*(err-.05))
                        records.append(dict(index=record['index'],anchor=record['anchor'],role=record['role'],size=record['size'],
                            fitted_recall=sr['recall'][:16].mean(0).tolist(),anchor_recall=sr['recall'][16].tolist(),
                            fitted_zero=float(np.mean(sr['recall'][:16,0]==0)),anchor_zero=bool(sr['recall'][16,0]==0),
                            parent_fitted_recall=a['parent.recall'][:16].mean(0).tolist(),parent_anchor_recall=a['parent.recall'][16].tolist(),
                            teacher_fitted_recall=a['teacher.recall'][:16].mean(0).tolist(),teacher_anchor_recall=a['teacher.recall'][16].tolist(),
                            normalized_relation_huber=float(huber.mean()),teacher_collapsed=bool(np.max(td)==0),
                            fitted_query_training_member_fraction=float(np.mean(np.isin(rows[1:][selected],trainrows))),
                            anchor_training_member=bool(rows[0] in trainrows),map_collisions=len(coords)-len(np.unique(coords,axis=0))))
                path=folder/str(update)/str(level)/'local-contexts.json';write(path,records);local[str(update)][str(level)]=bind(path)
    source.close();immutable(folder/'summary.json',dict(status='complete',arm=arm,registration=bind(REG),fit=bind(fp),panels=panels,local=local,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def interval(delta,groups):
    unique,inv=np.unique(groups,return_inverse=True);sums=np.zeros((len(unique),delta.shape[1]));np.add.at(sums,inv,delta)
    counts=np.bincount(inv);rng=np.random.default_rng(2026102773);draw=[]
    for _ in range(100):
        ix=rng.integers(0,len(unique),(100,len(unique)));draw.extend(sums[ix].sum(1)/counts[ix].sum(1)[:,None])
    return dict(mean=delta.mean(0).tolist(),ci95=np.quantile(draw,[.025,.975],axis=0).tolist(),
        ci99_166667=np.quantile(draw,[.05/12,1-.05/12],axis=0).tolist(),identity_families=len(unique),rows=len(delta))


def relative_reduction(candidate,control):
    candidate=np.asarray(candidate,np.float64);control=np.asarray(control,np.float64)
    rng=np.random.default_rng(2026102774);ix=rng.integers(0,len(candidate),(10000,len(candidate)))
    denominators=control[ix].mean(1)
    assert np.all(denominators>0)
    draws=1-candidate[ix].mean(1)/denominators
    return dict(mean=float(1-candidate.mean()/control.mean()),ci95=np.quantile(draws,[.025,.975]).tolist(),anchor_units=len(candidate))


def report():
    r=read(REG);values={a:read(ROOT/'scores/p1b-v1'/a/'summary.json') for a in ARMS}
    fits={a:read(checked(s['fit'])) for a,s in values.items()};control=fits['static']
    assert all(f['pair_schedule']==control['pair_schedule'] and f['target_schedule']==control['target_schedule'] and f['exact_overview'] for f in fits.values())
    cohort=read(checked(r['cohorts']));groups=np.load(checked(cohort['arrays']['identity_components']))
    parent=np.load(checked(read(ROOT/'scores/p1-v1/parent/summary.json')['arrays']['recall']))
    contrasts={};mechanism={};local_uncertainty={}
    for update in CHECKPOINTS:
        for level in [1,2]:
            scores={a:np.load(checked(v['panels'][str(update)][str(level)]['arrays']['recall'])) for a,v in values.items()}
            scores['parent']=parent
            for candidate,base in [('shared',b) for b in ['static','width','independent_matched','independent','parent']]:
                key=f'{candidate} minus {base}, step{update}, level{level}';contrasts[key]=interval(scores[candidate]-scores[base],groups)
            local={a:read(checked(v['local'][str(update)][str(level)])) for a,v in values.items()}
            for role in ['fit','validation']:
                for size in [32,256]:
                    for a in ARMS:
                        rows=[v for v in local[a] if v['role']==role and v['size']==size]
                        mechanism[f'{a}, step{update}, level{level}, {role}, context{size}']=dict(contexts=len(rows),
                            normalized_relation_huber_mean=float(np.mean([v['normalized_relation_huber'] for v in rows])),
                            fitted_recall_mean=np.mean([v['fitted_recall'] for v in rows],axis=0).tolist(),
                            anchor_recall_mean=np.mean([v['anchor_recall'] for v in rows],axis=0).tolist(),
                            teacher_collapsed_count=sum(v['teacher_collapsed'] for v in rows),
                            fitted_query_training_member_fraction=float(np.mean([v['fitted_query_training_member_fraction'] for v in rows])),
                            anchor_training_members=sum(v['anchor_training_member'] for v in rows))
                        if size==(256 if level==1 else 32):
                            key=f'{a}, step{update}, level{level}, {role}'
                            anchors=np.array([v['anchor'] for v in rows]);assert len(np.unique(anchors))==len(anchors)
                            static=[v for v in local['static'] if v['role']==role and v['size']==size]
                            assert [v['anchor'] for v in rows]==[v['anchor'] for v in static]
                            local_uncertainty[key]=dict(
                                fitted_minus_parent=interval(np.array([v['fitted_recall'] for v in rows])-np.array([v['parent_fitted_recall'] for v in rows]),anchors),
                                anchor_minus_parent=interval(np.array([v['anchor_recall'] for v in rows])-np.array([v['parent_anchor_recall'] for v in rows]),anchors),
                                relative_huber_reduction_vs_static=relative_reduction([v['normalized_relation_huber'] for v in rows],[v['normalized_relation_huber'] for v in static]))
    primary={k:('useful_margin_supported' if v['ci99_166667'][0][0]>.005 else 'useful_margin_excluded_in_this_screen' if v['ci99_166667'][1][0]<.005 else 'unresolved')
        for k,v in contrasts.items() if 'step16384' in k and any('minus '+a+',' in k for a in ['static','width','independent_matched'])}
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),
        scores={a:bind(ROOT/'scores/p1b-v1'/a/'summary.json') for a in ARMS},contrasts=contrasts,mechanism=mechanism,matched_context_uncertainty=local_uncertainty,
        parameters=r['parameters'],level_differences={a:f['level_differences'] for a,f in fits.items()},
        cost={a:dict(fit_seconds=f['fit_seconds'],projection_seconds=f['projection_seconds']) for a,f in fits.items()},
        decisions=dict(validity='Same frozen pairs/targets, two learned levels, exact overview, static identity, explicit near-exact total-parameter independent control.',
            mechanism='Teacher relational approximation and fitted/anchor membership profiles retained separately from external utility.',utility=primary,promotion='not_assessed'),
        limitations=['One fit seed and exposed development panel; no confirmation.',
            'Only33766 supervised/anchor rows; local fitted query membership is explicit. Validation anchors remain excluded from training.',
            'Input standardization, anchor penalty and relational loss differ from P1-A; comparisons isolate sharing only within this roster.',
            'Local broad budgets saturate31/255 references. IDW anchor targets are not a teacher ceiling.',
            'Normalized relation error and display utility can move in opposite directions.'],completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
