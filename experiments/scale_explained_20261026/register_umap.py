"""Freeze paired window-policy experiments in the accepted UMAP environment."""
from .common import *
from .jobs import enqueue,spec
import copy


def main():
    pilot=ROOT/'reports/umap-window-control-pilot-v1.json'
    q=read(pilot);assert q['status']=='passed'
    runner=Path(__file__).with_name('umap_fit.py');wrapper=Path(__file__).with_name('umap_runtime.py')
    assert q['runner']==bind(runner)
    runtime_path=PRIOR/'benchmarks/openalex-denseon/4m/specs/U2-d.admission-v2.runtime.json'
    runtime_template=read(runtime_path)
    roster=read(PRIOR/'registrations/benchmark-compute-exposure-v1.json')
    conditions=[];historical2m=[]
    for dataset in ['openalex-denseon','jina-fineweb-en']:
        row2=next(c for c in roster['conditions'] if c['dataset']==dataset and c['method']=='U2-d' and c['rows']==2000000)
        historical2m.append(dict(dataset=dataset,exposure=bind(row2['output']),
            fit=read(row2['output'])['measured_cost']['fit'],
            interpretation='At2M the fixed200k and10% policies are identical; this is one reused measurement, not a replication.'))
        for n in [4000000]:
            row=next(c for c in roster['conditions'] if c['dataset']==dataset and c['method']=='U2-d' and c['rows']==n)
            exposure=read(row['output']);original_fit=read(checked(exposure['measured_cost']['fit']))
            assert original_fit['status']=='complete'
            original_spec_path=Path(original_fit['config_path']);original=read(original_spec_path)
            assert original['roles']['train']['rows']==n
            for key in ['train_vectors','knn_indices','knn_distances']:
                assert Path(original['inputs'][key]).is_file() or (dataset=='jina-fineweb-en' and n==4000000 and key=='train_vectors')
            # Fresh default runs witness the same initialization as each paired
            # treatment. Old default coordinates remain a reproducibility check.
            for window in ([100000,200000] if n==2000000 else [200000,400000]):
                short='oa' if dataset=='openalex-denseon' else 'fineweb'
                name=f'umap-{short}-n{n//1000000}m-w{window}-s42-v1'
                value=copy.deepcopy(original)
                value.update(dataset=name,negative_selection_range=window,
                    output_dir=str(ROOT/'fits/umap'/name),n_jobs=4,projection_threads=4)
                if dataset=='jina-fineweb-en' and n==4000000:
                    value['inputs']['train_vectors']=str(ROOT/'data/restored-fineweb4m/train_vectors.npy')
                    value['gather_receipt_path']=str(ROOT/'data/restored-fineweb4m/gather_receipt.json')
                assert not Path(value['output_dir']).exists()
                path=ROOT/'specs'/(name+'.fit.json');immutable(path,value)
                contract=copy.deepcopy(runtime_template)
                effective=copy.deepcopy(original_fit['parameters']);effective['negative_selection_range']=window
                contract.update(fit_spec_path=str(path),fit_spec_sha256=sha(path),
                    effective_recipe=effective,umap_run_path=str(runner),umap_run_sha256=sha(runner),
                    wrapper_path=str(wrapper),wrapper_sha256=sha(wrapper),
                    runtime_receipt_path=str(ROOT/'reports/umap-runtime'/(name+'.json')))
                runtime=ROOT/'specs'/(name+'.runtime.json');immutable(runtime,contract)
                conditions.append(dict(id=name,dataset=dataset,support_rows=n,negative_window=window,
                    window_fraction=window/n,is_default=window==200000,
                    fit_spec=bind(path),runtime=bind(runtime),parent_spec=bind(original_spec_path),
                    parent_fit=exposure['measured_cost']['fit'],output=str(Path(value['output_dir'])/'receipt.json')))
    registration=ROOT/'registrations/umap-window-factorial-v1.json'
    immutable(registration,dict(status='registered',source=bind(__file__),pilot=bind(pilot),runner=bind(runner),wrapper=bind(wrapper),
        questions=['Does keeping the negative-window fraction fixed alter the apparent2M-to4M regression?',
                   'Does shrinking or expanding that fraction have a reproducible effect at fixed support and fixed schedule?'],
        conditions=conditions,historical2m=historical2m,negative_window_policies=['fixed200k','fixed10%'],support_rows=[2000000,4000000],
        fixed=['same qualified graph at each support','same spectral seed and pinned environment',
               'identical actual post-initialization optimizer arrays within each support pair',
               '200 epochs','negative sample rate5','Adam','all other constructor arguments'],
        mechanism_scope='Window-policy intervention also changes the automatic negative-force prior/adaptation. A separate fixed-scale ablation is required to distinguish sampling locality from force magnitude.',
        evaluation='All six exact recall budgets on fixed heldout1M and fitted-reference panels, plus insertion-versus-fitted queries, density, inverse-budget tails and measured work. Use inherited source-neighbor lookups only after their identities match.',
        primary='Within4M-support difference for10% versus5% window fraction, and2M-to4M comparisons under fixed200k versus fixed10% policies; compare both datasets. No cell dropped for an unfavorable outcome.',
        default_replay='Compare new200k default outputs with the accepted historical fit. Report any deviation and retain both; do not silently substitute a changed baseline.',
        work_control_next='Use registered200-epoch results to qualify exposure accounting, then test matched total positive/negative work and common-schedule checkpoints under a separate frozen contract. Equal epochs are not equal total work.',
        inherited_warm_restart=bind(PRIOR/'delivery/round16-negative-window.md'),
        distinction_from_prior='The prior Fineweb study restarted Adam for50epochs from completed coordinates. Most recovery came from its unchanged-window extra-optimization control. These four fresh spectral-start fits test the window throughout training; no claim that the window alone explains the regression.',
        inference='Paired query intervals conditional on one spectral/optimizer seed; four fresh4M fits and two2M historical cells, no fresh-confirmation numerical access.'))
    for condition in conditions:
        value=read(condition['fit_spec']['path']);runtime=read(condition['runtime']['path'])
        job=spec(condition['id'],MODULE+'.umap_runtime',['--contract',condition['runtime']['path'],condition['fit_spec']['path']],
            threads=4,memory=40 if condition['support_rows']==2000000 else 64,
            seconds=7000 if condition['support_rows']==2000000 else 10000,
            disk=2 if condition['support_rows']==2000000 else 3,fit=True,
            python=runtime['base_python'],outputs=[condition['output']])
        job['env']={'PYTHONPATH':runtime['overlay_path']+os.pathsep+str(REPO),
                    'LD_LIBRARY_PATH':runtime['mkl_library_directory']}
        dependencies=[{**bind(pilot),'status':'passed'},{**bind(registration),'status':'registered'}]
        if condition['dataset']=='jina-fineweb-en':
            dependencies.append(dict(path=str(ROOT/'reports/restored-fineweb4m-v1.json'),status='complete'))
        enqueue(job,dependencies=dependencies)
    print('Registered4 fresh4M UMAP fits;2M fixed200k and10% controls reuse the same historical measurements.')


if __name__=='__main__':main()
