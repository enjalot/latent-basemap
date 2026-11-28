"""Preregister event-matched schedules and qualify true common-schedule prefixes."""
from .common import *
from .jobs import enqueue,spec
from . import umap_input_capture
from experiments.openalex_scale48_20261024 import compute_exposure_core as counter
import copy
import inspect
import sys
import time
import numpy as np

REG=ROOT/'registrations/umap-work-controls-v1.json'
QUAL=ROOT/'reports/umap-work-controls-qualification-v1.json'
PLAN=ROOT/'reports/umap-work-event-plan-v1.json'
UMAP_PYTHON='/data/latent-basemap/umap06dev-env/bin/python'


def register():
    parent=read(umap_input_capture.PARENT);conditions=[]
    exposure=read(PRIOR/'registrations/benchmark-compute-exposure-v1.json')['conditions']
    for dataset in ['openalex-denseon','jina-fineweb-en']:
        large=next(c for c in parent['conditions'] if c['dataset']==dataset and c['negative_window']==400000)
        targets={}
        for n in [2000000,4000000]:
            c=next(c for c in exposure if c['dataset']==dataset and c['method']=='U2-d' and c['rows']==n)
            path=Path(c['output']);d=read(path);assert d['status']=='complete' and d['exposure']['epochs']==200
            targets[str(n)]=bind(path)
        conditions.append(dict(dataset=dataset,baseline=large,exposures=targets))
    runtime=read(checked(read(umap_input_capture.REG)['runtime_template']))
    immutable(REG,dict(status='registered',source=bind(__file__),counter=bind(counter.__file__),
        counter_qualification=bind(PRIOR/'reports/compute-exposure-qualification-v2.json'),
        input_capture=bind(umap_input_capture.REG),conditions=conditions,
        question='At the same4M graph and optimizer initialization, separate extra scheduled work from a completed shorter optimizer schedule; compare nearly matched total event work at2M and4M.',
        support_policy='Use10%-of-support windows: historical2M/200k and new4M/400k. The automatic initial negative-force prior therefore has the same value; adaptive force histories can still differ.',
        epoch_choice='Before new window outcomes, choose the integer epoch count in1..200 whose scheduled positive activations on the retained4M graph are nearest the historical2M200-epoch count. Choose the smaller epoch on an exact tie. Require both positive and negative event totals within1%; record exact residuals and the bracketing epochs.',
        treatments=['Replay the captured4M200-epoch optimizer call with a native snapshot after the selected number of epochs; require its full endpoint to match the saved baseline bitwise.',
            'Run a completed short optimizer schedule of that selected length from the same captured initialization, graph, edge intervals and RNG. Only n_epochs changes.',
            'Compare common-schedule prefix to200-epoch endpoint, completed short schedule to prefix, and nearly matched-work4M short schedule to historical2M200 epochs.'],
        graph_policy='Reuse the exact200-epoch pruned CSR graph and exact captured epochs_per_sample array in both4M controls. Do not call simplicial_set_embedding again: that would recenter the coordinates and change pruning.',
        snapshot_policy='The native optimizer accepts an epoch list. Use[selected_epochs-1,200] to snapshot after exactly selected_epochs loop iterations and continue to the original200-epoch endpoint. This is an uninterrupted common-schedule observation, not a warm restart or a resumable checkpoint.',
        schedule_scope='Changing n_epochs changes the optimizer schedule bundle, including Adam schedules and the force-adaptation cutoff. Do not describe it as an isolated learning-rate intervention.',
        inference='Three B15 contrasts per dataset, six total:10000 paired development-family draws,95% and99.16666666666667% intervals. All six recall budgets, fitted/insertion diagnostics, density and costs accompany them. No fresh or reserve data.',
        limitations=['Event counts are scheduled edge activations and negative candidates, not nonzero gradients or FLOPs.',
            'Integer-epoch matching is approximate within the declared1% tolerance; matched total work gives different work per point.',
            'Across support sizes the graph and spectral initialization differ. Within4M they are held exactly fixed.',
            'Single seed, exploratory development study; no universal scaling claim.'],
        stopping='One prefix replay and one completed-short schedule for each dataset, after input reconstruction and numerical qualification. Retain all outcomes.',registered_utc=now()))
    for name,action,output in [('umap-work-controls-qualification-v1','qualify',QUAL),('umap-work-event-plan-v1','plan',PLAN)]:
        job=spec(name,MODULE+'.umap_work_plan',[action],threads=4,memory=8,seconds=900,disk=.02,
            python=runtime['base_python'],outputs=[output])
        job['env']={'PYTHONPATH':runtime['overlay_path']+os.pathsep+str(REPO),'LD_LIBRARY_PATH':runtime['mkl_library_directory']}
        dependencies=[{**bind(REG),'status':'registered'}]
        if action=='plan':dependencies.append(dict(path=str(QUAL),status='passed'))
        enqueue(job,dependencies=dependencies)
    print('Registered UMAP work and schedule controls before new window outcomes',flush=True)


def qualify():
    import umap
    import umap.umap_ as u
    import umap.layouts as layouts
    import numba
    from scipy.spatial.distance import cdist
    from experiments.openalex_scale48_20261024.qualify_compute_exposure_v2 import instrument
    r=read(REG);assert r['source']==bind(__file__) and r['counter']==bind(counter.__file__);numba.set_num_threads(4)
    n=1536;rng=np.random.default_rng(20261026);x=rng.normal(size=(n,16)).astype(np.float32)
    x/=np.linalg.norm(x,axis=1,keepdims=True);d=cdist(x,x,metric='cosine');np.fill_diagonal(d,-1)
    nn=np.argsort(d,axis=1,kind='stable')[:,:16].astype(np.int32)
    distances=np.maximum(np.take_along_axis(d,nn,axis=1),0).astype(np.float32)
    init=rng.normal(scale=1e-4,size=(n,2)).astype(np.float32)
    original=u.optimize_layout_euclidean;captured=[]
    def capture(*args,**kwargs):
        b=inspect.signature(original).bind(*args,**kwargs);b.apply_defaults();captured.append(copy.deepcopy(dict(b.arguments)))
        return original(*args,**kwargs)
    u.optimize_layout_euclidean=capture
    try:
        baseline=umap.UMAP(n_components=2,n_neighbors=16,metric='cosine',min_dist=.1,spread=1.,negative_sample_rate=5,
            random_state=42,transform_seed=42,n_epochs=200,n_jobs=4,low_memory=True,init=init.copy(),
            precomputed_knn=(nn,distances,None),negative_selection_range=153,verbose=False).fit_transform(x)
    finally:u.optimize_layout_euclidean=original
    assert len(captured)==1;values=captured[0];assert values['head_embedding'] is values['tail_embedding']
    p=101
    observed=original(**dict(copy.deepcopy(values),n_epochs=[p-1,200]))
    assert len(observed)==2;np.testing.assert_array_equal(observed[-1],baseline)
    direct_short=original(**dict(copy.deepcopy(values),n_epochs=p))
    assert np.isfinite(direct_short).all() and not np.array_equal(direct_short,observed[0])
    epoch,counted,ast_sha=instrument();counts=np.zeros((len(values['epochs_per_sample']),2),np.int64);snapshots={}
    def witness(*args,**kwargs):
        b=inspect.signature(epoch.py_func).bind(*args,**kwargs);b.apply_defaults();v=b.arguments
        counted(counts,**v)
        if v['n']+1 in [p,200]:snapshots[v['n']+1]=counts.copy()
    layouts.optimize_layout_euclidean_single_epoch_adam=witness
    try:instrumented=original(**copy.deepcopy(values))
    finally:layouts.optimize_layout_euclidean_single_epoch_adam=epoch
    np.testing.assert_array_equal(instrumented,baseline)
    for epochs in [p,200]:
        expected,_,_=counter.scheduled_events(values['epochs_per_sample'],values['epochs_per_sample']/5*1.5,epochs)
        np.testing.assert_array_equal(expected,snapshots[epochs])
    counts[:]=0;snapshots.clear();layouts.optimize_layout_euclidean_single_epoch_adam=witness
    try:instrumented_short=original(**dict(copy.deepcopy(values),n_epochs=p))
    finally:layouts.optimize_layout_euclidean_single_epoch_adam=epoch
    np.testing.assert_array_equal(instrumented_short,direct_short)
    expected,_,_=counter.scheduled_events(values['epochs_per_sample'],values['epochs_per_sample']/5*1.5,p)
    np.testing.assert_array_equal(expected,snapshots[p])
    immutable(QUAL,dict(status='passed',registration=bind(REG),source=bind(__file__),counter=bind(counter.__file__),
        fixture=dict(rows=n,epochs=200,prefix_epochs=p,window=153),native_snapshot_endpoint_bitwise_equal=True,
        direct_optimizer_replay_matches_full_UMAP=True,completed_short_schedule_differs_from_prefix=True,
        counted_kernel_coordinates_bitwise_equal=True,event_counts_exact_for_prefix_and_short_schedule=True,
        instrumented_kernel_ast_sha256=ast_sha,completed_utc=now()))
    print('Native common-schedule snapshots and event accounting qualified',flush=True)


def plan():
    from scipy.sparse import load_npz
    from umap.umap_ import make_epochs_per_sample
    import numba
    r=read(REG);assert r['source']==bind(__file__);assert read(QUAL)['status']=='passed';numba.set_num_threads(4)
    records=[];started=time.monotonic()
    for c in r['conditions']:
        small=read(checked(c['exposures']['2000000']));large=read(checked(c['exposures']['4000000']))
        graph_binding=large['exposure']['graph'];graph=load_npz(checked(graph_binding))
        assert graph.format=='csr' and graph.shape==(4000000,4000000) and graph.has_sorted_indices
        weights,multiplicities=np.unique(graph.data,return_counts=True)
        intervals=make_epochs_per_sample(weights,200);negative=intervals/5*1.5;cache={}
        def count(epochs):
            if epochs not in cache:
                events,_,_=counter.scheduled_events(intervals,negative,epochs)
                cache[epochs]=(events*multiplicities[:,None]).sum(0,dtype=np.int64)
            return cache[epochs]
        assert count(200).tolist()==[large['exposure']['positive_edge_activations'],large['exposure']['negative_candidate_attempts']]
        target=np.array([small['exposure']['positive_edge_activations'],small['exposure']['negative_candidate_attempts']],np.int64)
        lo,hi=1,200
        while hi-lo>1:
            mid=(lo+hi)//2
            if count(mid)[0]<target[0]:lo=mid
            else:hi=mid
        chosen=min([lo,hi],key=lambda k:(abs(int(count(k)[0])-int(target[0])),k))
        residual=count(chosen)/target-1.;assert np.max(np.abs(residual))<=.01
        records.append(dict(dataset=c['dataset'],baseline=c['baseline']['id'],graph=graph_binding,
            target_2m200_events=target.tolist(),selected_epochs=chosen,selected_4m_events=count(chosen).tolist(),
            relative_event_residual=residual.tolist(),both_event_totals_within_one_percent=True,
            bracketing_epochs=[dict(epochs=k,events=count(k).tolist()) for k in [lo,hi]],
            full4m200_events=count(200).tolist(),source_exposures=c['exposures']))
    immutable(PLAN,dict(status='passed',registration=bind(REG),qualification=bind(QUAL),conditions=records,
        event_order=['scheduled_positive_edge_activations','candidate_negative_attempts'],
        no_coordinate_or_quality_outcomes_used_to_choose_epochs=True,elapsed_seconds=time.monotonic()-started,completed_utc=now()))
    print('Selected UMAP work-matched epochs',[(v['dataset'],v['selected_epochs'],v['relative_event_residual']) for v in records],flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
