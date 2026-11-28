"""Family-cross-fitted multinomial source-cell prediction, before confirmation."""
from .common import *
from .jobs import enqueue,spec
from . import router_features_v2 as features,composition_routing,routing_pipeline
import numpy as np
import sys
import time

REG=ROOT/'registrations/learned-router-model-v2.json'
QUAL=ROOT/'reports/learned-router-model-qualification-v1.json'
OUT=ROOT/'models/learned-router-v2/receipt.json'
RIDGES=[.001,.01,.1]


def load(b):return np.load(checked(b),mmap_mode='r')


def logits(x,beta):
    value=np.zeros(x.shape[:2])
    for j in range(x.shape[2]):value+=x[:,:,j]*beta[j]
    return value


def probability(x,beta):
    value=logits(x,beta);value-=value.max(1)[:,None];np.exp(value,out=value);value/=value.sum(1)[:,None]
    return value


def objective(beta,x,target_mean,ridge,baseline):
    z=logits(x,beta);maximum=z.max(1);z-=maximum[:,None];np.exp(z,out=z);denominator=z.sum(1)
    z/=denominator[:,None];delta=beta-baseline
    loss=float((maximum+np.log(denominator)).mean()-beta@target_mean+.5*ridge*(delta@delta))
    gradient=np.einsum('qc,qcf->f',z,x,optimize=False)/len(x)-target_mean+ridge*delta
    assert np.isfinite(loss) and np.isfinite(gradient).all()
    return loss,gradient


def fit_model(x,target,ridge,scale):
    from scipy.optimize import minimize
    baseline=np.zeros(x.shape[2]);baseline[0]=scale[0]
    mean=target.mean(0);before=objective(baseline,x,mean,ridge,baseline)[0];start=time.monotonic()
    result=minimize(objective,baseline,args=(x,mean,ridge,baseline),method='L-BFGS-B',jac=True,
        options=dict(maxiter=300,ftol=1e-12,gtol=1e-7,maxls=40))
    loss,grad=objective(result.x,x,mean,ridge,baseline)
    assert result.success and np.max(np.abs(grad))<=5e-5,(result.message,grad)
    assert loss<=before+1e-9
    return result.x,dict(ridge=ridge,success=bool(result.success),iterations=int(result.nit),
        function_evaluations=int(result.nfev),maximum_gradient=float(abs(grad).max()),
        initial_objective=before,final_objective=loss,baseline=baseline.tolist(),
        elapsed_seconds=time.monotonic()-start)


def register():
    c=read(features.REG)['case'];caps=PRIOR/'reports/worst-fold-windows/support4m-ref4m/routes.json'
    immutable(REG,dict(status='registered',source=bind(__file__),feature_registration=bind(features.REG),
        feature_receipt_path=str(features.OUT),query_role='dev_queries',source_truth_score=c['native_scores']['crossfit195'],
        incumbent_routes=bind(caps),native_fit=c['native_fit'],index=c['native_index'],
        groups=read(PRIOR/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'],
        folds_core=bind(routing_pipeline.calibration.parent.__file__),ridge_values=RIDGES,primary_ridge=.01,
        model='Four global linear coefficients over standardized log kernel mass, unit-centroid cosine, log cell population fraction and query dot mean vector. Multinomial softmax over all occupied fine cells. L2 penalty toward the inherited kernel coefficients.',
        target='Canonical global source-top15 fractional mass in each fine cell. Development labels only; no map coordinates or outcomes enter features.',
        preprocessing='Feature means and standard deviations use calibration queries only, all cells; scale floor1e-8. Same reference centroids are fixed for all folds.',
        validation='The four inherited deterministic family folds. Fit on the other three folds, predict only the held-out fold. Save all three prespecified ridge sensitivities. The primary ridge remains0.01 regardless of observed results.',
        optimization=dict(method='L-BFGS-B',maxiter=300,ftol=1e-12,gtol=1e-7,maxls=40,accept_max_gradient=5e-5),
        deployment='Fit exactly one all-development model at ridge0.01 before reviewing routing outcomes; freeze its coefficients and feature recipe for a separately registered reserve confirmation. Sensitivity models are descriptive and cannot replace it.',
        qualification='Finite-difference objective gradient, explicit dense target cross-entropy, penalized-objective improvement, and single/reversed query prediction identity on a synthetic fixture.',
        scope='This supervised study uses existing development labels. No fresh-primary or reserve query vectors, labels or scores are opened.',registered_utc=now()))
    enqueue(spec('learned-router-model-qualification-v1',MODULE+'.learned_router_model_v2',['qualify'],threads=1,memory=2,
        seconds=300,disk=.01,outputs=[QUAL]),dependencies=[{**bind(REG),'status':'registered'}])
    enqueue(spec('learned-router-model-v2',MODULE+'.learned_router_model_v2',['run'],threads=4,memory=12,
        seconds=3600,disk=1,outputs=[OUT]),dependencies=[{**bind(REG),'status':'registered'},
            dict(path=str(QUAL),status='passed'),dict(path=str(features.OUT),status='complete')])


def qualify():
    reg=read(REG);assert reg['source']==bind(__file__);rng=np.random.default_rng(20261026)
    x=rng.normal(size=(23,11,4));y=rng.random((23,11));y/=y.sum(1)[:,None]
    target=np.einsum('qc,qcf->qf',y,x,optimize=False);beta=rng.normal(size=4);base=np.array([1.,0,0,0]);ridge=.01
    loss,grad=objective(beta,x,target.mean(0),ridge,base);numeric=[]
    for j in range(4):
        shift=np.eye(4)[j]*1e-5
        numeric.append((objective(beta+shift,x,target.mean(0),ridge,base)[0]-objective(beta-shift,x,target.mean(0),ridge,base)[0])/2e-5)
    np.testing.assert_allclose(grad,numeric,rtol=0,atol=2e-9)
    explicit=float(-(y*np.log(probability(x,beta))).sum()/len(x)+.5*ridge*((beta-base)@(beta-base)))
    np.testing.assert_allclose(loss,explicit,rtol=0,atol=2e-14)
    fitted,detail=fit_model(x,target,.01,np.ones(4));p=probability(x,fitted)
    for rows in [np.array([0]),np.array([22,11,0])]:np.testing.assert_array_equal(probability(x[rows],fitted),p[rows])
    immutable(QUAL,dict(status='passed',registration=bind(REG),source=bind(__file__),
        finite_difference_gradient_max_error=float(abs(grad-numeric).max()),dense_target_objective_equal=True,
        independent_predictions_bitwise=True,optimization=detail,completed_utc=now()))


def run():
    from threadpoolctl import threadpool_limits
    from experiments.benchmark_20261019.truth import array_sha256
    threadpool_limits(4);start=time.monotonic();reg=read(REG)
    assert reg['source']==bind(__file__) and read(QUAL)['status']=='passed' and read(QUAL)['registration']==bind(REG)
    checked(reg['feature_registration']);checked(reg['folds_core'])
    feat=read(features.OUT);assert feat['status']=='complete' and feat['registration']==reg['feature_registration']
    raw=load(feat['arrays']['features']);qi=np.asarray(load(feat['query_ids']),np.int64);groups=load(reg['groups'])
    before=read(checked(reg['source_truth_score']));assert before['identity']['query_ids_sha256']==array_sha256(qi)
    index=read(checked(reg['index']));cell=load(index['arrays']['reference_cell'])
    fit=read(checked(reg['native_fit']));p=read(checked(fit['partition']));ri=load(p['ids'])[:fit['reference_count']]
    np.testing.assert_array_equal(load(p['ids'])[fit['reference_count']:],qi)
    truth_ids=load(before['arrays']['truth_ids']);offsets=load(before['arrays']['truth_offsets']);weights=load(before['arrays']['truth_weights'])/15
    order=np.argsort(ri,kind='stable');positions=order[np.searchsorted(ri[order],truth_ids)]
    np.testing.assert_array_equal(ri[positions],truth_ids);truth_cells=cell[positions]
    target=np.empty((len(qi),raw.shape[2]))
    for row in range(len(qi)):
        a,b=offsets[row:row+2];assert abs(weights[a:b].sum()-1)<1e-12
        target[row]=np.sum(raw[row,truth_cells[a:b]]*weights[a:b,None],axis=0)
    folds=routing_pipeline.calibration.folds(groups);assert set(folds)==set(range(4))
    folder=OUT.parent;folder.mkdir(parents=True,exist_ok=True);outputs={};models=[]
    for ridge in RIDGES:
        path=folder/f'oof-ridge{ridge}.npy';assert not path.exists()
        outputs[ridge]=np.lib.format.open_memmap(path,mode='w+',dtype=np.float64,shape=raw.shape[:2])
    for fold in range(4):
        train=folds!=fold;test=~train
        assert not set(groups[train].tolist())&set(groups[test].tolist())
        x=np.array(raw[train]);mean=x.mean((0,1));scale=np.maximum(x.std((0,1)),1e-8);x-=mean;x/=scale
        t=(target[train]-mean)/scale;held=(raw[test]-mean)/scale
        for ridge in RIDGES:
            beta,detail=fit_model(x,t,ridge,scale);value=probability(held,beta);outputs[ridge][test]=value
            for rows in [np.array([0]),np.array([len(held)-1,len(held)//2,0])]:
                np.testing.assert_array_equal(probability(held[rows],beta),value[rows])
            record=dict(fold=fold,ridge=ridge,mean=mean.tolist(),scale=scale.tolist(),beta=beta.tolist(),
                training_queries=int(train.sum()),heldout_queries=int(test.sum()),family_disjoint=True,optimization=detail)
            path=folder/f'fold{fold}-ridge{ridge}.json';immutable(path,record);models.append(bind(path))
            outputs[ridge].flush();print('Router fold model',fold,ridge,detail['iterations'],round(detail['elapsed_seconds'],2),flush=True)
        del x,t,held
    x=np.array(raw);mean=x.mean((0,1));scale=np.maximum(x.std((0,1)),1e-8);x-=mean;x/=scale
    beta,detail=fit_model(x,(target-mean)/scale,reg['primary_ridge'],scale)
    final=folder/'frozen-primary-model.json'
    immutable(final,dict(status='complete',registration=bind(REG),feature_registration=reg['feature_registration'],
        feature_names=feat['feature_names'],ridge=reg['primary_ridge'],mean=mean.tolist(),scale=scale.tolist(),beta=beta.tolist(),
        training_query_ids=feat['query_ids'],training_groups=reg['groups'],optimization=detail,
        selection='Prespecified ridge0.01; fitted before routing outcomes were computed.',fresh_queries_opened=False,reserve_opened=False))
    out_arrays={}
    for ridge,value in outputs.items():
        assert np.isfinite(value).all() and (value>=0).all();np.testing.assert_allclose(value.sum(1),1,rtol=0,atol=2e-14)
        out_arrays[str(ridge)]=bind(folder/f'oof-ridge{ridge}.npy')
    immutable(OUT,dict(status='complete',registration=bind(REG),qualification=bind(QUAL),features=bind(features.OUT),
        probabilities=out_arrays,fold_models=models,primary_deployment_model=bind(final),
        folds=composition_routing.save_arrays(folder/'folds',dict(folds=folds))['folds'],
        prediction_kind='Held-out-family probabilities; deployment coefficients separately fit on all development queries.',
        all_folds_family_disjoint=True,independent_query_predictions_bitwise=True,
        development_labels_opened=True,fresh_primary_opened=False,reserve_opened=False,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Learned router predictions and primary deployment model frozen',flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
