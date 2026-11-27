"""Common exact-overview inference and full profiles for registered student studies."""
from .common import *
import sys
import time
import numpy as np


def aligned_target(teacher,parent,teacher_scale,parent_scale):
    z=np.asarray(teacher,np.float64)*parent_scale/teacher_scale
    centered=z-z.mean(0);p=np.asarray(parent,np.float64)
    u,_,vt=np.linalg.svd(centered.T@(p-p.mean(0)))
    return (centered@(u@vt)+p.mean(0)).astype(np.float32)


def project(model,folder,registration,substrate,checkpoints):
    import torch
    from . import scale_models as sm,native_detail as nd,p1_evaluate
    from experiments.openalex_scale48_20261024.public_source import Source
    r=registration;p=substrate;v=read(checked(r['parent_contract']));b=read(checked(v['base']))
    sys.path.insert(0,b['umap_vendor_site'])
    state=torch.load(checked(v['model']),map_location='cpu',weights_only=False)['model_state_dict']
    native=nd.model_factory('flat',state,p['bound'])(**v['training']);native._init_model(768)
    parent=native.model.eval().requires_grad_(False)
    _,_,_,_,selection,qi,ri,_=p1_evaluate.panel();control=read(checked(r['parent_projection']))
    transform=np.load(checked(p['artifacts']['feature-transform']));mean=transform['mean'];std=transform['std']
    teacher=read(checked(r['teacher']));contexts=[a for a in teacher['records'] if a['view']==2 or (a['view']==0 and a['role']=='fit')]
    rows=np.unique(np.concatenate([np.load(checked(a['arrays']))['rows'] for a in contexts]))
    pilot=read(checked(v['pilot']));prep=read(checked(pilot['registration']))
    raw=np.load(checked(prep['gathered_vectors']),mmap_mode='r');oldbase=np.load(checked(prep['parent_train_coordinates']),mmap_mode='r')
    hx=np.asarray(raw[rows],np.float32);hx/=np.linalg.norm(hx,axis=1,keepdims=True);hx=(hx-mean)/std
    np.save(folder/'context-parent-positions.npy',rows);np.save(folder/'context-parent-coordinates.npy',np.asarray(oldbase[rows],np.float32))
    maps={};local={};timings={};differences={};source=Source('openalex-denseon')
    for update,binding in checkpoints.items():
        model.load_state_dict(torch.load(checked(binding),map_location='cuda',weights_only=False)['model']);model.eval()
        tick=time.monotonic();maps[update]={str(level):{} for level in [1,2]};local[update]={}
        for role,positions in [('dev_queries',selection),('ref_heldout',np.arange(len(ri)))]:
            output={level:np.empty((len(positions),2),np.float32) for level in [1,2]}
            original=np.load(checked(control['maps']['parent'][role]),mmap_mode='r')
            for begin in range(0,len(positions),8192):
                x=source.vectors(role,positions[begin:begin+8192],normalize=True)
                overview=nd.fixed_forward(parent,x);np.testing.assert_array_equal(overview,original[begin:begin+len(x)])
                for level in [1,2]:output[level][begin:begin+len(x)]=overview+sm.forward_fixed(model,(x-mean)/std,level)
            for level in [1,2]:
                path=folder/f'{update}-level{level}-{role}.npy';np.save(path,output[level]);maps[update][str(level)][role]=bind(path)
            difference=np.linalg.norm(output[1]-output[2],axis=1)
            differences[f'{update}-{role}']=dict(mean=float(difference.mean()),quantiles=np.quantile(difference,[.5,.95,.99,1]).tolist(),exact_equal=bool(np.array_equal(output[1],output[2])))
        for level in [1,2]:
            z=np.asarray(oldbase[rows],np.float32)+sm.forward_fixed(model,hx,level)
            path=folder/f'{update}-level{level}-contexts.npy';np.save(path,z);local[update][str(level)]=bind(path)
        timings[update]=time.monotonic()-tick
    source.close()
    return dict(maps=maps,context_maps=local,context_positions=bind(folder/'context-parent-positions.npy'),
        context_parent=bind(folder/'context-parent-coordinates.npy'),exact_overview=True,level_differences=differences,
        projection_seconds=timings,frozen_parent_parameters=sum(a.numel() for a in parent.parameters()))


def score(registration_path,fit_path,folder):
    from scipy.spatial.distance import pdist
    from scipy.stats import spearmanr
    from . import p1_evaluate
    from .code_learning_screen import interval
    from experiments.scale_explained_20261026 import map_score
    from experiments.benchmark_20261019 import metrics,truth
    from experiments.openalex_scale48_20261024.public_source import Source
    from threadpoolctl import threadpool_limits
    started=time.monotonic();r=read(registration_path);p=read(checked(r['substrate']));f=read(fit_path)
    _,_,v,_,selection,qi,ri,t=p1_evaluate.panel();control=read(checked(r['parent_projection']));cohort=read(checked(r['cohorts']))
    groups=np.load(checked(cohort['arrays']['identity_components']));labels={k:np.load(checked(cohort['arrays'][k])) for k in ['source_density','parent_density','boundary']}
    source=Source('openalex-denseon');base={role:np.load(checked(a)) for role,a in control['maps']['parent'].items()}
    parent_summary=read(ROOT/'scores/p1-v1/parent/summary.json');parent_top=np.load(checked(parent_summary['arrays']['map_top15_reference_ids']))
    parent_recall=np.load(checked(parent_summary['arrays']['recall']))
    teacher=read(checked(r['teacher']));contexts=[a for a in teacher['records'] if a['view']==2 or (a['view']==0 and a['role']=='fit')]
    positions=np.load(checked(f['context_positions']));cbase=np.load(checked(f['context_parent']))
    pilot=read(checked(v['pilot']));prep=read(checked(pilot['registration']));raw=np.load(checked(prep['gathered_vectors']),mmap_mode='r')
    trainrows=np.load(checked(p['artifacts']['parent_positions']));panels={};local={};local_summary={}
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=2):
        for update,levels in f['maps'].items():
            panels[update]={};local[update]={}
            for level,maps in levels.items():
                q=np.load(checked(maps['dev_queries']));refs=np.load(checked(maps['ref_heldout']))
                result,witness=map_score.global_score(q,refs,qi,ri,t,dict(fit=bind(fit_path),checkpoint=update,level=level,global_eligibility=True))
                excess,receipt=metrics._top15_source_excess(source.store,source.arrays('ref_heldout')[0],source.vectors('dev_queries',selection),result,t['cutoff'],t['metric'])
                result['top15_source_distance_excess']=excess;saved=map_score.save(folder/update/level,result)
                radius=np.sqrt(result['map_top15_distance_squared'][:,-1]);rho=float(spearmanr(t['cutoff'],radius).statistic)
                occupancy=np.histogram2d(refs[:,0],refs[:,1],bins=cohort['grid_edges'])[0]
                turnover=np.array([1-len(set(a)&set(b))/15 for a,b in zip(result['map_top15_reference_ids'],parent_top)])
                panels[update][level]=dict(**saved,witnesses=witness,source_excess=metrics._distance_excess_summary(excess),source_read_receipt=receipt,
                    intervals=interval(result['recall'],groups),minus_parent=interval(result['recall']-parent_recall,groups),
                    zero_intervals=interval((result['recall']==0).astype(float),groups),
                    density=dict(source_map_k15_radius_spearman=rho if np.isfinite(rho) else None,exact_reference_collisions=len(refs)-len(np.unique(refs,axis=0)),
                        fixed_grid_empty_fraction=float(np.mean(occupancy==0)),fixed_grid_outside_rows=int(len(refs)-occupancy.sum()),
                        radius_quantiles=np.quantile(radius,[0,.1,.5,.9,1]).tolist()),
                    movement={key:np.quantile(np.linalg.norm(a-base[role],axis=1),[.5,.95,.99,1]).tolist() for key,a,role in [('queries',q,'dev_queries'),('references',refs,'ref_heldout')]},
                    turnover=interval(turnover,groups),
                    cohort_profiles={key:{str(k):dict(interval=interval(result['recall'][lab==k],groups[lab==k]),
                        minus_parent=interval((result['recall']-parent_recall)[lab==k],groups[lab==k])) for k in np.unique(lab)} for key,lab in labels.items()})
                cm=np.load(checked(f['context_maps'][update][level]));records=[];size=256 if level=='1' else 32
                for record in [a for a in contexts if a['size']==size]:
                    with np.load(checked(record['arrays'])) as a:
                        rows=a['rows'];ids=a['ids'];selected=a['query_fitted_positions'];ri_local=ids[1:];qi_local=np.r_[ri_local[selected],ids[0]]
                        x=np.asarray(raw[rows],np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True)
                        tr=truth.build_truth(np.vstack((x[1:][selected],x[0])),x[1:],qi_local,ri_local,'cosine');np.testing.assert_array_equal(tr['cutoff'],a['source_cutoff'])
                        coords=cm[np.searchsorted(positions,rows)];old=cbase[np.searchsorted(positions,rows)];qm=np.vstack((coords[1:][selected],coords[0]))
                        sr=metrics.score_exact(qm,coords[1:],qi_local,ri_local,tr,scaled_fractions=(.0001,.001,.01),
                            query_source=np.vstack((x[1:][selected],x[0])),reference_source=x[1:],source_metric='cosine')
                        td=pdist(a['teacher_reference_coordinates'].astype(np.float64))/p['training_scales']['teacher'][str(size)]
                        errors={}
                        target_coords=aligned_target(a['teacher_reference_coordinates'],old[1:],p['training_scales']['teacher'][str(size)],p['training_scales']['parent'][str(size)])
                        coordinate_error={}
                        for label,z in [('student',coords[1:]),('parent',old[1:])]:
                            diff=np.abs(pdist(z.astype(np.float64))/p['training_scales']['parent'][str(size)]-td)
                            errors[label]=float(np.where(diff<=.1,.5*diff**2,.1*(diff-.05)).mean())
                            coordinate_error[label]=float(np.mean(((z-target_coords)/p['training_scales']['parent'][str(size)])**2))
                        records.append(dict(index=record['index'],anchor=record['anchor'],role=record['role'],view=record['view'],size=size,
                            fitted_recall=sr['recall'][:16].mean(0).tolist(),anchor_recall=sr['recall'][16].tolist(),
                            fitted_query_recalls=sr['recall'][:16].tolist(),fitted_zero=float(np.mean(sr['recall'][:16,0]==0)),anchor_zero=bool(sr['recall'][16,0]==0),
                            actual_budget_fitted=sr['actual_budget'][0].tolist(),actual_budget_anchor=sr['actual_budget'][16].tolist(),
                            source_excess=metrics._distance_excess_summary(sr['top15_source_distance_excess']),coverage_mean=float(sr['coverage'].mean()),
                            parent_fitted_recall=a['parent.recall'][:16].mean(0).tolist(),parent_anchor_recall=a['parent.recall'][16].tolist(),
                            teacher_fitted_recall=a['teacher.recall'][:16].mean(0).tolist(),teacher_anchor_recall=a['teacher.recall'][16].tolist(),
                            normalized_relation_huber=errors,normalized_coordinate_mse=coordinate_error,teacher_collapsed=bool(np.max(td)==0),
                            fitted_query_training_member_fraction=float(np.mean(np.isin(rows[1:][selected],trainrows))),
                            anchor_training_member=bool(rows[0] in trainrows),map_collisions=len(coords)-len(np.unique(coords,axis=0))))
                path=folder/update/level/'local-contexts.json';write(path,records);local[update][level]=bind(path)
                for role,view in [('fit',0),('fit',2),('validation',2)]:
                    subset=[a for a in records if a['role']==role and a['view']==view];anchors=np.array([a['anchor'] for a in subset])
                    local_summary[f'{update}-level{level}-{role}-view{view}']=dict(contexts=len(subset),
                        student_huber=float(np.mean([a['normalized_relation_huber']['student'] for a in subset])),
                        parent_huber=float(np.mean([a['normalized_relation_huber']['parent'] for a in subset])),
                        fitted=interval(np.array([a['fitted_recall'] for a in subset]),anchors),anchor=interval(np.array([a['anchor_recall'] for a in subset]),anchors),
                        fitted_minus_parent=interval(np.array([a['fitted_recall'] for a in subset])-np.array([a['parent_fitted_recall'] for a in subset]),anchors),
                        anchor_minus_parent=interval(np.array([a['anchor_recall'] for a in subset])-np.array([a['parent_anchor_recall'] for a in subset]),anchors),
                        fitted_training_membership=float(np.mean([a['fitted_query_training_member_fraction'] for a in subset])),anchor_training_members=sum(a['anchor_training_member'] for a in subset))
    source.close();immutable(folder/'summary.json',dict(status='complete',registration=bind(registration_path),fit=bind(fit_path),panels=panels,local=local,
        local_summary=local_summary,elapsed_seconds=time.monotonic()-started,completed_utc=now()))
