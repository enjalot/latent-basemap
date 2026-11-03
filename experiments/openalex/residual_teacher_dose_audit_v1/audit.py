"""Independent CPU model replay and full saved-array error reconstruction."""
import hashlib,json,math,os,resource,sys,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
S=C/'residual-teacher-dose-v1';CODE=C/'residual-teacher-dose-code-v1'
sys.path.insert(0,str(CODE))
from common import read,sha256,write_json,teacher,teacher_paths,guard,now
from totalcap import scalar_cap

def run():
    started=time.monotonic();guard();assert os.environ['CUDA_VISIBLE_DEVICES']==''
    assert read(S/'terminal.json')['status']=='complete'
    for name in ['launch.json','worker-launch.json']:
        identity=read(S/name);p=Path('/proc',str(identity['pid']),'stat')
        if p.exists():
            fields=p.read_text().rsplit(')',1)[1].split()
            assert fields[19]!=str(identity['start_ticks']) or fields[0]=='Z'
    e=read(S/'execution.json');plan=read(S/'contract.json');complete=read(S/'complete.json')
    assert sha256(S/'complete.json')==read(S/'terminal.json')['complete_sha256']
    assert sha256(S/'contract.json')==e['contract_sha256'] and sha256(CODE/'manifest.json')==e['manifest_sha256']
    for name,h in read(CODE/'manifest.json').items():assert sha256(CODE/name)==h
    for path,h in plan['input_sha256'].items():guard();assert sha256(path)==h,path
    fit=np.load(S/'fit-ids.u32.npy');held=np.load(S/'heldout-ids.u32.npy');mon=np.load(S/'monitor-fit-ids.u32.npy');q=np.load(S/'witness-ids.u32.npy')
    np.testing.assert_array_equal(np.sort(np.r_[fit,held]),np.arange(2000000))
    assert len(fit)==1900000 and len(held)==100000 and np.isin(mon,fit).all() and np.isin(q,held).all()
    neighbors=np.load(S/'witness-neighbors.u32.npy');sim=np.load(S/'witness-cosine.f32.npy')
    assert np.isin(neighbors,fit).all() and np.all(neighbors!=q[:,None])
    import torch
    from model import ResidualTeacher,equal
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    features=np.load(C/'large-tsne-2m-v1/graph/anchor-vectors.f32.npy',mmap_mode='r')
    x=torch.from_numpy(np.array(features[q],dtype=np.float32))
    records={};plotdata={}
    for d in [2,3]:
        folder=S/f'{d}d';entry=read(folder/'complete.json')
        for name,h in entry['files'].items():guard();assert sha256(folder/name)==h,name
        native,motion=teacher(d);target=np.load(S/f'target-delta-{d}d.f32.npy')
        witnesses=np.unique(np.r_[[0,1999999],q,np.argsort(np.linalg.norm(motion,axis=1))[-16:]])
        expected=scalar_cap(native[witnesses],(native[witnesses].astype(np.float64)+motion[witnesses]).astype(np.float32))
        np.testing.assert_array_equal((expected.astype(np.float64)-native[witnesses]).astype(np.float32),target[witnesses])
        assert np.linalg.norm(expected.astype(np.float64)-native[witnesses],axis=1).max()<=5
        baseline=read(S/f'baseline-{d}d.json');center=target[fit].astype(np.float64).sum(axis=0)/len(fit)
        np.testing.assert_allclose(center,baseline['constant_fit_mean'],atol=1e-14,rtol=0)
        constant=(target[held].astype(np.float64)-center).ravel()
        constant_mse=float(constant@constant/len(constant))
        np.testing.assert_allclose(constant_mse,baseline['constant_fit_mean_heldout_MSE'],atol=1e-14,rtol=0)
        reconstruction_error=0.;curves=read(folder/'learning-curve.json')
        for point in curves:
            for name,ids in [('fit_monitor',mon),('heldout',held)]:
                raw=np.load(folder/f"{name}-predicted-delta-{point['updates']}.f32.npy")
                actual=scalar_cap(native[ids],(native[ids].astype(np.float64)+raw).astype(np.float32))
                error=actual.astype(np.float64)-native[ids]-target[ids].astype(np.float64)
                per_component=np.einsum('ij,ij->j',error,error)/len(ids)
                mean=math.fsum(float(v) for v in per_component)/d
                np.testing.assert_allclose(per_component,point[name]['per_dimension_MSE'],atol=1e-13,rtol=0)
                np.testing.assert_allclose(mean,point[name]['MSE'],atol=1e-13,rtol=0)
                reconstruction_error=max(reconstruction_error,abs(mean-point[name]['MSE']))
        model=ResidualTeacher(d)
        state=torch.load(folder/'checkpoint-10000.pt',weights_only=False,map_location='cpu')
        assert state['updates']==10000
        assert all(int(v['step'])==10000 for v in state['optimizer']['state'].values())
        model.load_state_dict(state['model']);model.eval()
        with torch.no_grad():cpu=model(x).numpy()
        gpu=np.load(folder/'witness-predicted-delta.f32.npy')
        np.testing.assert_allclose(cpu,gpu,atol=1e-5,rtol=1e-5)
        expected=scalar_cap(native[q],(native[q].astype(np.float64)+gpu).astype(np.float32))
        methods={'neural':expected.astype(np.float64)-native[q]}
        for method in ['constant','translation','affine']:methods[method]=np.load(S/f'witness-{method}-{d}d.f64.npy')
        perquery={name:np.mean((value-target[q])**2,axis=1) for name,value in methods.items()}
        mse={name:float(math.fsum(values)/len(values)) for name,values in perquery.items()}
        for name in baseline['witness_MSE']:np.testing.assert_allclose(mse[name],baseline['witness_MSE'][name],atol=1e-14,rtol=0)
        equal(torch.load(C/f'residual-teacher-preflight-v1/{d}d/canary-continuous.pt',weights_only=False,map_location='cpu'),torch.load(folder/'fresh-process-canary-restored.pt',weights_only=False,map_location='cpu'))
        affine_ratio=mse['neural']/mse['affine']
        np.testing.assert_allclose(affine_ratio,entry['neural_divided_by_affine_witness_MSE'],atol=1e-13,rtol=0)
        assert entry['at_least5percent_MSE_improvement_over_affine']==bool(affine_ratio<=.95)
        ratio=curves[-1]['heldout']['MSE']/constant_mse
        assert entry['at_least10percent_MSE_improvement_over_constant']==bool(ratio<=.9)
        records[str(d)]={'CPU_model_witnesses':1024,'CPU_GPU_max_absolute_prediction_error':float(abs(cpu-gpu).max()),
            'all_saved_curve_errors_recomputed':True,'curve_max_absolute_error':reconstruction_error,
            'all_optimizer_parameter_steps_equal10000':True,'fresh_process_canary_saved_states_equal':True,
            'actual_capped_teacher_coordinate_witnesses_within5':True,
            'stored_FP32_target_delta_max_norm':float(np.linalg.norm(target.astype(np.float64),axis=1).max()),
            'target_rounding_note':'Casting displacement separately toFP32 can exceed5 by rounding; the actual capped coordinates satisfy the bound.',
            'heldout_MSE_relative_to_fit_mean':ratio,'feasibility_mean_screen_passed':bool(ratio<=.9),'stronger_affine_error_screen_passed':bool(affine_ratio<=.95),
            'common1024_witness_MSE':mse,'neural_divided_by_affine_witness_MSE':mse['neural']/mse['affine'],
            'fraction_witnesses_neural_error_below_affine':float(np.mean(perquery['neural']<perquery['affine']))}
        plotdata[str(d)]={'curve':read(C/f'residual-teacher-preflight-v1/{d}d/learning-curve.json')+curves,'constant_heldout_MSE':constant_mse,'witness_MSE':mse}
    out=S/'postpilot-v1';out.mkdir()
    write_json(out/'plot-data.json',plotdata)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for row,d in enumerate(['2','3']):
        data=plotdata[d];curve=data['curve'];ax=axes[row,0]
        for key,label,color in [('fit_monitor','Training monitor','#397ba5'),('heldout','Regression holdout','#d98224')]:
            ax.plot([x['updates'] for x in curve],[100*x[key]['MSE']/data['constant_heldout_MSE'] for x in curve],marker='o',label=label,color=color)
        ax.axvline(2000,color='#777',ls='--',lw=1,label='Continuation starts')
        ax.set_xlabel('Successful regression updates');ax.set_ylabel('MSE / held-out constant MSE (%)')
        ax.set_title(d+'D learning curve');ax.grid(alpha=.2);ax.legend(fontsize=8)
        ax=axes[row,1];names=['constant','translation','affine','neural'];values=[data['witness_MSE'][n] for n in names]
        ax.barh(names,values,color=['#888','#6c9','#397ba5','#d98224']);ax.invert_yaxis()
        ax.set_xlabel('Mean squared coordinate error');ax.set_title(d+'D · same 1,024 held-out teacher rows');ax.grid(axis='x',alpha=.2)
    fig.suptitle('Residual teacher regression to10,000updates: training-only feasibility')
    fig.text(.5,.012,'Holdout excludes regression and control neighbors; teacher layout used these rows. No unseen map-recall result.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.96))
    for ext in ['png','svg']:fig.savefig(out/f'regression-feasibility.{ext}',dpi=180)
    plt.close(fig)
    write_json(S/'independent-audit.json',{'status':'passed','completed_utc':now(),'complete_sha256':sha256(S/'complete.json'),
        'worker_sha256':sha256(Path(__file__)),'original_processes_exited':True,'all_input_and_output_bindings_checked':True,
        'regression_roles_and_control_neighbor_exclusions_passed':True,'dimensions':records,'seconds':time.monotonic()-started,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'figures':{p.name:sha256(p) for p in out.iterdir()},
        'manual_visual_review_pending':True,'no_development_map_quality_measured':True,'no_further_fit_admitted':True,'final_test_queries_used':False})
    print(json.dumps(records,indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=2):run()
