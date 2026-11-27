"""Registered fixed-frame reconstruction diagnostics from saved coordinates."""
from pathlib import Path
import numpy as np
from .io import read, write, bind, checked, load
from .scoring import paired_intervals


def interval(values):
    return np.sort(np.asarray(values),axis=0)[[204,7987]].tolist()


def ratio_record(numerator,denominator,samples_numerator=None,samples_denominator=None):
    point=float(numerator/denominator) if denominator!=0 else 'undefined'
    result=dict(point=point)
    if samples_numerator is not None:
        a=np.asarray(samples_numerator);b=np.broadcast_to(samples_denominator,a.shape)
        undefined=int(np.count_nonzero(b==0))
        result.update(undefined_bootstrap_ratios=undefined,ci95=interval(a/b) if not undefined else 'undefined')
    return result


def point_errors(student,target,scale,destination):
    student=load(student);target=load(target)
    assert student.shape==target.shape and student.ndim==2 and student.shape[1]==3
    errors=np.lib.format.open_memmap(destination,mode='w+',dtype=np.float64,shape=(len(student),))
    for start in range(0,len(student),32768):
        delta=(np.asarray(student[start:start+32768],np.float64)-np.asarray(target[start:start+32768],np.float64))/scale
        assert np.isfinite(delta).all()
        errors[start:start+len(delta)]=np.mean(delta*delta,axis=1)
    errors.flush();del errors
    return load(destination)


def coordinate_generalization(root,roster,spec):
    root=Path(root);out=root/'reports'/spec['round'];out.mkdir(parents=True,exist_ok=True)
    records={};comparisons={};bindings={};draws={}
    for ds,data in roster['data'].items():
        target=roster['targets'][ds];checked(target['target_manifest'])
        for role in ['train','query','reference']:checked(target[role])
        query=np.load(checked(data['query_pack']));cells=[c for c in roster['cells'] if c['dataset']==ds]
        columns=[];names=[]
        for cell in cells:
            arm=cell['arm'];key=ds+'/'+arm;base=out/ds/arm;base.mkdir(parents=True,exist_ok=True)
            assert read(cell['fit_audit'])['status']=='pass'
            errors={role:point_errors(cell['coordinates'][role],target[role],target['frame']['scale'],base/(role+'-mse.npy')) for role in ['train','query','reference']}
            assert len(errors['train'])==2000000 and len(errors['query'])==6656 and len(errors['reference'])==4000000
            train=float(errors['train'].mean());refs={str(n):float(errors['reference'][:n].mean()) for n in [2000000,4000000]}
            panels={p:float(errors['query'][lo:hi].mean()) for p,(lo,hi) in roster['panels'].items()}
            assert np.isfinite([train,*refs.values(),*panels.values()]).all()
            records[key]=dict(training_mse=train,reference_mse=refs,panel_mse=panels)
            bindings[key]=dict(inputs={role:bind(path) for role,path in cell['coordinates'].items()},errors={role:bind(base/(role+'-mse.npy')) for role in errors})
            columns.append(np.asarray(errors['query'][:4096]));names.append(key)
            # Replay finite-population scalar reductions from persisted errors.
            assert train==float(load(base/'train-mse.npy').mean())
            assert refs['2000000']==float(load(base/'reference-mse.npy')[:2000000].mean())
            assert refs['4000000']==float(load(base/'reference-mse.npy').mean())
        point,ci,samples,digest=paired_intervals(np.column_stack(columns),query['families'][:4096],ds)
        assert digest==read(root/'reports/measurement'/f'{ds}-bootstrap.json')['draw_sha256']
        draws[ds]=digest
        np.savez_compressed(out/(ds+'-bootstrap.npz'),samples=samples,profiles=np.array(names))
        for i,key in enumerate(names):
            train=records[key]['training_mse'];assert np.isclose(point[i],records[key]['panel_mse']['dev'],rtol=1e-12,atol=1e-14)
            records[key]['development_mse']=dict(point=float(point[i]),ci95=ci[:,i].tolist())
            records[key]['development_minus_training']=dict(point=float(point[i]-train),ci95=interval(samples[:,i]-train))
            records[key]['development_over_training']=ratio_record(point[i],train,samples[:,i],train)
            if not key.endswith('_MAIN'):continue
            short=key.replace('_MAIN','_PB');j=names.index(short)
            comparisons[key+'--over--'+short]=dict(
                training_ratio=ratio_record(train,records[short]['training_mse']),
                reference_ratio={str(n):ratio_record(records[key]['reference_mse'][str(n)],records[short]['reference_mse'][str(n)]) for n in [2000000,4000000]},
                development_ratio=ratio_record(point[i],point[j],samples[:,i],samples[:,j]),
                development_difference=dict(point=float(point[i]-point[j]),ci95=interval(samples[:,i]-samples[:,j])),
            )
    scope='Adaptive descriptive readout after partial coarse outcomes were visible; fixed-frame normalized MSE, one fit per recipe. Pointwise paired-family intervals concern development sampling only and are not adjusted for exposed selection. Training/reference means are finite-population quantities. No causal mechanism or general plateau is identified.'
    summary=dict(status='pass',records=records,comparisons=comparisons,draw_hashes=draws,scope=scope)
    write(out/'summary.json',summary);write(out/'artifact-bindings.json',bindings)
    write(Path(spec['doc'])/'reviews'/(spec['round']+'-scalar-evidence-v1.json'),dict(summary,artifact_summary=bind(out/'summary.json'),accounting_snapshot=read(root/'status.json')))
    def fmt(v):return f'{v["point"]:.7g} [{v["ci95"][0]:.7g}, {v["ci95"][1]:.7g}]' if isinstance(v['point'],float) and isinstance(v['ci95'],list) else str(v)
    def scalar(v):return f'{v:.7g}' if isinstance(v,(float,int)) else str(v)
    lines=['# Fixed-frame reconstruction diagnostic','',scope,'','MSE units are squared coordinate residuals divided by the A-only target RMS radius squared, averaged across three dimensions. They are not percentages.','', '| Source / recipe | Full2M training MSE | Development MSE [95%] | 2M reference MSE | 4M reference MSE |','| --- | ---: | ---: | ---: | ---: |']
    for key,r in records.items():lines.append(f'| {key} | {r["training_mse"]:.7g} | {fmt(r["development_mse"])} | {r["reference_mse"]["2000000"]:.7g} | {r["reference_mse"]["4000000"]:.7g} |')
    lines+=['','Ratios are longer divided by matched short fit; values below1 indicate lower error. Training/reference ratios have no population-sampling interval.','', '| Comparison | Train ratio | Development ratio [95%] | 2M reference ratio | 4M reference ratio |','| --- | ---: | ---: | ---: | ---: |']
    for key,r in comparisons.items():lines.append(f'| {key} | {scalar(r["training_ratio"]["point"])} | {fmt(r["development_ratio"])} | {scalar(r["reference_ratio"]["2000000"]["point"])} | {scalar(r["reference_ratio"]["4000000"]["point"])} |')
    lines+=['',f'All panel means, development/training gaps and ratios, paired differences, zero-denominator accounting, exact input/output bindings and bootstrap samples are retained under `gsv:{out}`. No model was fitted or changed by this CPU diagnostic.','']
    (Path(spec['doc'])/'experiments'/'coordinate-diagnostic-learning.md').write_text('\n'.join(lines))
