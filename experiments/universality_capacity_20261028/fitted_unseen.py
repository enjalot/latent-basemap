"""Observed fitted/unseen query gaps, with stratified family uncertainty."""
from .common import *
from .jobs import spec,enqueue
from . import contrasts,profiles,main_fits,evaluation_roles
import numpy as np
import sys,time

REG=ROOT/'registrations/U2-fitted-unseen-query-gaps-v1.json'
GROUPS=['fitted_A','fitted_B','fitted_C','dev']
REPS=2000


def paths(ds,block):
    if block=='core':cells=[(n,w,2,u) for u in [main_fits.SHORT,main_fits.LONG] for n,w in contrasts.CELLS]
    elif block=='dimension':cells=[(4000000,1024,d,u) for u in [main_fits.SHORT,main_fits.LONG] for d in [2,16]]
    elif block=='large':cells=[(1000000,w,2,main_fits.SHORT) for w in [2048,4096]]
    elif block=='native':cells=[(1000000,0,2,200)]+[(1000000,w,2,main_fits.LONG) for w in [1024,2048]]
    else:raise ValueError(block)
    pp=[]
    for n,w,d,u in cells:
        if w==0:pp.append(ROOT/'native-scores'/f'{ds}-A1M-s42-clean1M.json')
        elif w==4096:pp.append(ROOT/'large-scores'/f'{ds}-n1000000-w4096-u323102-clean-r1000000.json')
        else:pp.append(contrasts.score_path(ds,n,w,u,'clean',1000000,d))
    return cells,pp


def register():
    immutable(REG,dict(status='registered',experiment_id='UC-U2-fitted-unseen-query-gaps-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),
        sources=[bind(p) for p in [__file__,contrasts.__file__,profiles.__file__,evaluation_roles.__file__]],evaluation=bind(evaluation_roles.REG),
        question='How do observed training-member versus unseen-query gaps change with support, width, work and native dimension on identical clean references?',
        hypothesis='An unseen-quality gain can coexist with a smaller fitted advantage, while a capacity gain could favor fitted members disproportionately. Query composition and changed targets/sampling remain alternative explanations.',
        evidence_context='Existing core role means and development comparisons have been inspected. This is exploratory interpretation of the frozen query roster, not a fresh confirmation or causal membership experiment.',
        roster='Both spaces, all four core support/width cells at Wshort/Wlong; both native16D controls with matched2D checkpoints; both large Wshort probes with matched medium; both native UMAP reusable baselines against the two A1M full neural recipes. All profiles use identical clean1M references,512 fitted-A queries,512 unseen-B,512 unseen-C and4096 common dev queries.',
        estimands='Primary observed gap: mean(A)-0.5*mean(B)-0.5*mean(C). Secondary: mean(A)-mean(dev). All four query-group profiles remain visible. Differences of these gaps across models use paired per-query changes within each query group. They do not turn A/B/C into identical query populations.',
        uncertainty='2000 stratified query-family bootstrap draws, seed271028. Resample families independently within A/B/C/dev and jointly across every model and profile axis in a block. Report conditional mean-gap and change-of-gap intervals for all recovery/zero/mean-inverse/severity axes. No neural-fit/training-draw variance, multiplicity guarantee or causal membership inference.',
        controls='Exact common query IDs/order, target CSR, budgets and source roles. A512 IDs must be in the A1M/A4M support; B/C/dev IDs must be absent. Existing whole-family role closure is inherited and bound. Validate constant and identical-model contrast behavior before real analysis.',
        limitation='Only stream-A heads are trained. U1 requires rotating the same queries through independently trained A/B/C heads; that test remains unrun. An A-minus-B/C difference can reflect source-query composition. Native UMAP keeps fitted A coordinates but inserts unseen queries and references; its200epochs/100k negative range differ from neural650874updates/250k range. Their contrast compares complete recipes, not isolated architectures. Do not call a zero-crossing interval equivalence or use these gaps to change optimization gates.',
        resources=dict(jobs=8,each_seconds=600,threads=2,memory_gib=4,disk_gib=.02,max_cpu_core_hours_with_controllers=4.3,new_gpu_hours=0,new_storage_gib=.17),
        stopping='Identity, membership, unreachable-inverse or numerical failure stops only that block. Large/dimension blocks depend only on their own profiles. Missing cells remain unresolved; no new fits or confirmation outcomes.',promotion='Not assessed.'))
    for ds in ['monet','openalex']:
        for block in ['core','dimension','large','native']:
            _,pp=paths(ds,block)
            enqueue(spec('19r-fitted-unseen-'+ds+'-'+block,MODULE+'.fitted_unseen',['run',ds,block],threads=2,memory=4,seconds=600,disk=.02,
                outputs=[ROOT/'reports'/f'fitted-unseen-{ds}-{block}-v1.json'],card='U1' if block=='native' else 'U2',experiment='UC-U2-fitted-unseen-query-gaps-v1',registration=REG,
                sources=[__file__,contrasts.__file__,profiles.__file__,evaluation_roles.__file__]),[dict(path=str(p),status='complete') for p in pp])


def boot_means(values,families,rng,replicates=REPS):
    # values: queries by the complete paired model/profile feature vector.
    unique,inv=np.unique(families,return_inverse=True);counts=np.bincount(inv);sums=np.zeros((len(unique),values.shape[1]),np.float64)
    np.add.at(sums,inv,values);weights=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=replicates)
    return (weights@sums)/(weights@counts)[:,None]


def qualify():
    fam=np.array([1,1,2,3]);x=np.c_[np.full(4,3.),np.full(4,-2.)]
    samples=boot_means(x,fam,np.random.default_rng(271028),32)
    np.testing.assert_allclose(samples,x[:1].repeat(32,0),rtol=0,atol=0)
    np.testing.assert_allclose(samples-samples,0,rtol=0,atol=0)
    # Whole-family resampling preserves unequal family row weights in the denominator.
    manual=np.array([[2.,4.],[2.,4.],[8.,10.],[14.,16.]])
    rng=np.random.default_rng(17);got=boot_means(manual,fam,rng,32)
    rng=np.random.default_rng(17);weights=rng.multinomial(3,[1/3]*3,size=32)
    expected=np.array([np.average(np.array([[2.,4.],[8.,10.],[14.,16.]]),axis=0,weights=w*np.array([2,1,1])) for w in weights])
    np.testing.assert_allclose(got,expected,rtol=0,atol=0)
    return dict(constant_profile=True,identical_model_zero_change=True,unequal_family_size_manual_parity=True)


def run(ds,block):
    from threadpoolctl import threadpool_limits
    started=time.monotonic();reg=read(REG)
    for b in reg['sources']:checked(b)
    controls=qualify();cells,pp=paths(ds,block);records,arrays=contrasts.loaded(pp)
    erp=ROOT/'data'/ds/'evaluation-v1/complete.json';er=read(erp);q=np.load(checked(er['queries']));rolesp=ROOT/'data'/ds/'roles.json';roles=read(rolesp)
    assert roles['confirmation_status']=='sealed_metadata_only' and roles['status']=='complete'
    for n in sorted(set(c[0] for c in cells)):
        train=np.load(checked(roles['records'][f'train_A_{n}']['ids']),mmap_mode='r')
        for group in GROUPS:
            a,b=er['query_ranges'][group];present=np.isin(q['ids'][a:b],train)
            assert np.all(present) if group=='fitted_A' else not np.any(present)
    base=arrays[0];assert np.array_equal(base['query_ids'],q['ids']) and np.array_equal(base['query_pack_positions'],np.arange(len(q['ids'])))
    labels=['recall:'+str(v) for v in base['budget_labels']]+['zero:'+str(v) for v in base['budget_labels']]+['inverse:'+str(v) for v in profiles.TARGETS]+['mean_top15_source_excess']
    value=np.stack([contrasts.features(a) for a in arrays],axis=1);ncell,nfeature=value.shape[1:];means={};boots={};group_records={};rng=np.random.default_rng(271028)
    with threadpool_limits(limits=2):
        for group in GROUPS:
            a,b=er['query_ranges'][group];x=value[a:b].reshape(b-a,-1);families=q['families'][a:b]
            means[group]=x.mean(0).reshape(ncell,nfeature);boots[group]=boot_means(x,families,rng).reshape(REPS,ncell,nfeature)
            group_records[group]=dict(queries=b-a,families=len(np.unique(families)),endpoint_features={str(i):dict(zip(labels,means[group][i].tolist())) for i in range(ncell)})
    gaps={};gapboots={}
    for name,weights in {'A_minus_mean_BC':{'fitted_A':1,'fitted_B':-.5,'fitted_C':-.5},'A_minus_dev':{'fitted_A':1,'dev':-1}}.items():
        mean=sum(weight*means[group] for group,weight in weights.items());bb=sum(weight*boots[group] for group,weight in weights.items());gapboots[name]=(mean,bb)
        ci=np.quantile(bb,[.025,.975],axis=0)
        gaps[name]={str(i):{f:dict(mean_gap=float(mean[i,j]),ci95_percentile=ci[:,i,j].tolist()) for j,f in enumerate(labels)} for i in range(ncell)}
    coefs={}
    if block=='core':
        for ui,u in enumerate([main_fits.SHORT,main_fits.LONG]):
            for key,weights in contrasts.CONTRASTS.items():
                v=np.zeros(ncell);v[ui*4:ui*4+4]=weights;coefs[f'{key}_u{u}']=v
        for i,(n,w) in enumerate(contrasts.CELLS):
            v=np.zeros(ncell);v[i]=-1;v[i+4]=1;coefs[f'long_minus_short_n{n}_w{w}']=v
    elif block=='dimension':
        for i,u in enumerate([main_fits.SHORT,main_fits.LONG]):
            v=np.zeros(ncell);v[2*i]=-1;v[2*i+1]=1;coefs[f'd16_minus_d2_u{u}']=v
    elif block=='native':
        coefs['neural_small_minus_native_recipe']=np.array([-1.,1.,0.])
        coefs['neural_medium_minus_native_recipe']=np.array([-1.,0.,1.])
    else:coefs['large_minus_medium_Wshort']=np.array([-1.,1.])
    changes={}
    for gap,(mean,bb) in gapboots.items():
        changes[gap]={}
        for name,coef in coefs.items():
            m=np.einsum('c,cf->f',coef,mean);v=np.einsum('c,rcf->rf',coef,bb);ci=np.quantile(v,[.025,.975],axis=0)
            changes[gap][name]={f:dict(mean_change=float(m[j]),ci95_percentile=ci[:,j].tolist()) for j,f in enumerate(labels)}
    immutable(ROOT/'reports'/f'fitted-unseen-{ds}-{block}-v1.json',dict(status='complete',registration=bind(REG),dataset=ds,block=block,
        profile_inputs=[bind(p) for p in pp],evaluation=bind(erp),roles=bind(rolesp),cells=[dict(training_n=n,width=w if w else None,dimension=d,update=u if w else None,epochs=None if w else u,method='neural' if w else 'native_UMAP') for n,w,d,u in cells],
        group_profiles=group_records,feature_order=labels,observed_gaps=gaps,changes_of_gap=changes,change_coefficients={k:v.tolist() for k,v in coefs.items()},
        controls=controls,membership_checks='A queries present; B/C/dev absent at every represented support. Whole-family closure inherited from bound roles.',
        validity='Identical reference/truth/budget/query frames across models and declared group membership verified.',
        mechanism='Observed fitted/unseen query gap and its change across interventions; source-query composition remains a competing explanation.',
        utility='All mean recovery/zero/inverse/severity axes and endpoint full-profile links retained.',promotion='Not assessed.',
        uncertainty='2000 stratified query-family resamples paired across models within each query group; conditional on fixed fits/reference roles. No rotated-head, draw/fit, causal or simultaneous claim.',
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
