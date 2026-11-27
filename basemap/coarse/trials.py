"""Post-fit scoring, artifact verification and paired campaign reports."""
from pathlib import Path
import csv
import numpy as np
import torch
from .io import read,write,bind,checked,load,clean
from .scoring import METRICS,metric_matrix,paired_intervals


def verify_target(root,roster,spec):
    from .models import global_checkpoint,forward_global
    ds=spec['dataset'];target=read(Path(root)/'targets'/ds/'coarse/manifest.json')
    item=next(m for m in roster['maps'] if m['dataset']==ds and m['arm']==target['target'])
    y=load(checked(target['teacher_training']));z=load(checked(target['normalized_training']))
    assert y.shape==z.shape==(2000000,item['dimension']) and np.isfinite(y).all() and np.isfinite(z).all()
    frame=target['frame'];assert np.allclose((np.asarray(y,np.float64)-frame['mean'])/frame['scale'],z,atol=1e-6,rtol=1e-6)
    replay=None
    if item['kind']=='global':
        model,_=global_checkpoint(checked(item['model']),'cpu');x=load(roster['data'][ds]['source_train']);ix=np.asarray(spec['witness_positions'])
        expected=forward_global(model,x[ix],input_policy=item['input_policy']);actual=y[ix]
        err=float(np.max(np.abs(expected.astype(np.float64)-actual)))
        assert np.allclose(actual,expected,atol=1e-5,rtol=1e-6),err
        replay=dict(cpu_vs_target_max_abs_error=err,positions=ix.tolist(),tolerance=dict(atol=1e-5,rtol=1e-6))
    write(Path(root)/'verification'/f'target-{ds}.json',dict(status='pass',manifest=bind(Path(root)/'targets'/ds/'coarse/manifest.json'),cpu_realization_witness=replay))


def trial_roster(root,roster,spec):
    ds,arm,mode=spec['dataset'],spec['arm'],spec['routing']
    fit=read(Path(root)/'models'/ds/arm/'fit.json')
    mapped=arm+'__'+mode
    paths={r:bind(Path(root)/'coordinates'/ds/mapped/(r+'.npy')) for r in ['query','train','reference']}
    item=dict(dataset=ds,arm=mapped,family=mapped,kind='coordinates',dimension=fit['config']['dimension'],coordinates=paths)
    return dict(roster,maps=[item]),dict(spec,arm=mapped)


def score_fit(root,roster,spec):
    from .measurement import score
    adapted,task=trial_roster(root,roster,spec)
    score(root,adapted,task)


def verify_fit(root,roster,spec):
    from .verification import verify_measurement
    from .models import parameter_count
    root=Path(root);adapted,task=trial_roster(root,roster,spec)
    verify_measurement(root,adapted,task)
    ds,arm=spec['dataset'],spec['arm'];base=root/'models'/ds/arm
    fit=read(base/'fit.json');model=torch.load(checked(fit['model']),map_location='cpu',weights_only=False)
    package=torch.load(checked(fit['package']),map_location='cpu',weights_only=False)
    heads=torch.load(checked(fit['heads']),map_location='cpu',weights_only=False)
    restart=torch.load(base/'restart.pt',map_location='cpu',weights_only=False)
    assert model['updates']==restart['updates']==fit['spec']['updates']==fit['updates']
    assert model['frame']==package['frame']==heads['frame']
    assert fit['coordinate_support_coverage']==2000000
    assert fit['parameters']==parameter_count(**fit['config'])
    assert len(restart['optimizer']['state'])>0
    assert all(int(v['step'])==fit['updates'] for v in restart['optimizer']['state'].values())
    target=read(checked(fit['target']))
    checked(target['teacher_training']);checked(target['normalized_training'])
    if fit['pair_graph']:checked(fit['pair_graph'])
    if fit.get('pair_calibration_graph'):checked(fit['pair_calibration_graph'])
    if fit.get('loss_transform'):checked(fit['loss_transform'])
    coordinate_anchor=None
    if fit.get('coordinate_anchor'):
        anchor=read(checked(fit['coordinate_anchor']))
        checked(anchor['normalized_training'])
        assert anchor['target']==fit['target'] and anchor['alignment']==fit['loss_transform']
        assert anchor['source_model']==fit['initialization_source']
        coordinate_anchor=dict(manifest=fit['coordinate_anchor'],training_rows=anchor['training_rows'],fixed_loss_frame_exact=True)
    fixed_coefficient=None
    if fit.get('fixed_coefficient_reference'):
        reference=read(checked(fit['fixed_coefficient_reference']));record=read(base/'calibration.json')
        multiplier=fit['spec'].get('fixed_coefficient_multiplier',1.)
        assert fit['coefficient']==reference['coefficient']*multiplier
        assert not fit['calibration'] and record['records']==[] and record['policy']=='fixed_reference'
        assert record['reference']==fit['fixed_coefficient_reference'] and record['coefficient']==fit['coefficient']
        fixed_coefficient=dict(reference=fit['fixed_coefficient_reference'],coefficient=fit['coefficient'],multiplier=multiplier,no_fresh_calibration=True)
        if fit['spec']['rank_warmup_updates']==0:
            start=torch.load(base/'initialization.pt',map_location='cpu',weights_only=False)
            warm=torch.load(base/'warmup.pt',map_location='cpu',weights_only=False)
            assert start.keys()==warm.keys() and all(torch.equal(start[k],warm[k]) for k in start)
            fixed_coefficient['zero_warmup_state_exact']=True
    if spec.get('expected_pair_anchors'):assert fit['pair_anchor_count']==spec['expected_pair_anchors']
    active_positive_ranks=None
    if fit['spec'].get('pair_positive_columns') is not None:
        graph=read(fit['pair_graph']['path']);columns=fit['spec']['pair_positive_columns']
        assert columns==spec['expected_positive_columns']
        ranks=[graph['spec']['positive_ranks'][v] for v in columns]
        assert ranks==fit['spec']['pair_positive_ranks']==spec['expected_positive_ranks']
        witness=fit['first_pair_event'];count=fit['spec']['pair_sampling_witness_count']
        assert count>0 and witness['update']==fit['spec']['rank_warmup_updates']
        assert all(len(witness[k])==count for k in ['picks','columns','anchors','positives','negatives'])
        picks=np.asarray(witness['picks'],np.int64);chosen=np.asarray(witness['columns'],np.int64)
        assert all(int(v) in columns for v in chosen)
        a=load(checked(graph['files']['anchors']));p=load(checked(graph['files']['positives']));n=load(checked(graph['files']['negatives']))
        assert np.array_equal(a[picks],witness['anchors'])
        assert np.array_equal(p[picks,chosen],witness['positives'])
        assert np.array_equal(n[picks],witness['negatives'])
        active_positive_ranks=dict(columns=columns,ranks=ranks,pair_graph=fit['pair_graph'],first_training_event_witness_count=count,selected_endpoints_match_graph=True,scope='A first-event execution witness, not an exhaustive sampling audit or statistical uniformity test.')
        if spec.get('matched_pair_graph'):
            control_path=root/'models'/ds/spec['matched_pair_graph']/'fit.json';control=read(control_path)
            assert fit['pair_graph']==control['pair_graph']
            active_positive_ranks['matched_pair_graph_control']=bind(control_path)
    for name,value in model['model'].items():
        assert torch.isfinite(value).all() and torch.equal(value,package['model'][name]) and torch.equal(value,restart['model'][name])
        if name.startswith('head.'):assert torch.equal(value,heads['head'][name.removeprefix('head.')])
    coords=load(adapted['maps'][0]['coordinates']['train'])
    assert coords.shape==(2000000,fit['config']['dimension']) and np.isfinite(coords).all()
    serving=read(root/'serving'/ds/arm/'summary.json')
    assert serving['package_bytes']==Path(fit['package']['path']).stat().st_size
    assert serving['modes'][spec['routing']]['max_abs_replay_error']<=1e-5+1e-6*np.abs(coords).max()
    initialization=None
    source_initialization=None
    if fit.get('initialization_source'):
        source=torch.load(checked(fit['initialization_source']),map_location='cpu',weights_only=False)
        initial=torch.load(base/'initialization.pt',map_location='cpu',weights_only=False)
        assert source['config']==model['config'] and source['frame']==model['frame']
        assert source['model'].keys()==initial.keys() and all(torch.equal(initial[k],source['model'][k]) for k in initial)
        assert fit['inherited_updates']==source['updates'] and fit['loss_frame']==target['frame']
        source_initialization=dict(source=fit['initialization_source'],all_initial_tensors_exact=True,request_frame_unchanged=True,inherited_updates=fit['inherited_updates'],inherited_support=fit['inherited_support'])
        if spec.get('initial_package_control'):
            from .packaging import CoarseMap
            control_path=checked(spec['initial_package_control'])
            query=np.load(checked(roster['data'][ds]['query_pack']))['vectors'][5632:5696]
            actual=CoarseMap(base/'initial-package.pt','cpu','none').place(query)
            expected=CoarseMap(control_path,'cpu','none').place(query)
            assert np.array_equal(actual,expected)
            source_initialization.update(initial_package=bind(base/'initial-package.pt'),initial_request_control=spec['initial_package_control'],cpu256_calibration_replay_exact=True,initial_request_witness_count=len(query))
    if spec.get('matched_initialization'):
        left=torch.load(base/'initialization.pt',map_location='cpu',weights_only=False)
        other=root/'models'/ds/spec['matched_initialization']/'initialization.pt'
        right=torch.load(other,map_location='cpu',weights_only=False)
        assert left.keys()==right.keys() and all(torch.equal(left[k],right[k]) for k in left)
        initialization=dict(other=bind(other),all_tensors_equal=True)
    coefficient_match=None
    if spec.get('matched_coefficient'):
        other=root/'models'/ds/spec['matched_coefficient']/'fit.json';control=read(other)
        ratio=spec.get('coefficient_ratio',1.)
        assert fit['coefficient']==control['coefficient']*ratio
        assert len(fit['calibration'])==len(control['calibration'])
        for left,right in zip(fit['calibration'],control['calibration']):
            assert all(left[k]==right[k] for k in ['coordinate_norm','ranking_norm','ratio'])
            assert left['weighted_ratio']==fit['coefficient']*right['ranking_norm']/right['coordinate_norm']
        if ratio==1.:assert fit['calibration']==control['calibration']
        coefficient_match=dict(other=bind(other),coefficient=fit['coefficient'],expected_coefficient_ratio=ratio,calibration_unweighted_records_exact=True,weighted_records_match_declared_ratio=True)
        if spec.get('matched_warmup'):
            control_warmup=other.parent/'warmup.pt'
            left=torch.load(base/'warmup.pt',map_location='cpu',weights_only=False)
            right=torch.load(control_warmup,map_location='cpu',weights_only=False)
            assert left.keys()==right.keys() and all(torch.equal(left[k],right[k]) for k in left)
            coefficient_match.update(warmup=bind(base/'warmup.pt'),control_warmup=bind(control_warmup),warmup_tensors_exact=True)
    router=None
    if fit['config']['mode']=='gated':
        router_path=checked(roster['data'][ds]['router'])
        frozen=torch.load(router_path,map_location='cpu',weights_only=False)['model']
        assert all(torch.equal(value,model['model']['router.'+name]) for name,value in frozen.items())
        assert fit['parameters']-fit['trainable_parameters']==sum(v.numel() for v in frozen.values())
        router=dict(source=bind(router_path),all_tensors_unchanged=True)
    package_match=None
    if spec.get('matched_package'):
        other=root/'models'/ds/spec['matched_package']/'package.pt'
        relative=serving['package_bytes']/other.stat().st_size-1.
        assert abs(relative)<=spec['package_match_tolerance'],relative
        package_match=dict(other=bind(other),relative_byte_difference=relative,tolerance=spec['package_match_tolerance'])
    write(root/'verification'/ds/(arm+'__'+spec['routing'])/'fit-audit.json',dict(status='pass',model=fit['model'],heads=fit['heads'],package=fit['package'],updates=fit['updates'],support=2000000,matched_initialization=initialization,source_initialization=source_initialization,matched_coefficient=coefficient_match,coordinate_anchor=coordinate_anchor,fixed_coefficient=fixed_coefficient,active_positive_ranks=active_positive_ranks,frozen_router=router,package_match=package_match,parameters_verified=True,scope='Post-run root-owned implementation and request witnesses; not independent scientific replication.'))


def verify_pairs(root,roster,spec):
    root=Path(root);ds=spec['dataset'];base=root/'targets'/ds/spec.get('graph_name','source-pairs')
    manifest=read(base/'manifest.json');a={k:load(checked(v)) for k,v in manifest['files'].items()}
    count=len(a['anchors'])
    assert a['positives'].shape==a['positive_cosines'].shape==(count,5)
    assert all(a[k].shape==(count,) for k in ['anchors','negatives','negative_cosines','rank2000_cosines'])
    for key in ['anchors','positives','negatives']:assert a[key].min()>=0 and a[key].max()<2000000
    for key in ['positive_cosines','negative_cosines','rank2000_cosines']:assert np.isfinite(a[key]).all()
    assert len(np.unique(a['anchors']))==len(a['anchors'])
    prefix_check=None
    if manifest['spec'].get('prefix_graph_binding'):
        prefix=read(checked(manifest['spec']['prefix_graph_binding']));count=len(load(prefix['files']['anchors']))
        assert len(a['anchors'])==2000000 and np.array_equal(np.sort(a['anchors']),np.arange(2000000))
        for name,value in prefix['files'].items():
            original=load(checked(value))
            assert a[name][:count].dtype==original.dtype and np.asarray(a[name][:count]).tobytes()==np.asarray(original).tobytes()
        prefix_check=dict(manifest=manifest['spec']['prefix_graph_binding'],unchanged_rows=count,all_six_arrays_exact=True,complete_training_anchor_coverage=True)
    assert np.all(a['positive_cosines'][:,:-1]>=a['positive_cosines'][:,1:])
    assert np.all(a['negative_cosines']<a['rank2000_cosines'])
    assert not np.any(a['positives']==a['anchors'][:,None]) and not np.any(a['negatives']==a['anchors'])
    assert not np.any(a['positives']==a['negatives'][:,None])
    x=load(roster['data'][ds]['source_train']);witness=[]
    for j in spec['witness_positions']:
        ai=int(a['anchors'][j]);q=np.asarray(x[ai],np.float64);q/=np.linalg.norm(q)
        sims=np.empty(len(x),np.float64)
        for start in range(0,len(x),32768):
            z=np.array(x[start:start+32768],dtype=np.float64);z/=np.linalg.norm(z,axis=1,keepdims=True)
            sims[start:start+len(z)]=z@q
        sims[ai]=-np.inf;rows=np.arange(len(x));ranks=[]
        for endpoint in a['positives'][j]:
            endpoint=int(endpoint);t=sims[endpoint]
            ranks.append(int(np.count_nonzero(sims>t)+np.count_nonzero((sims==t)&(rows<endpoint))+1))
        witness.append(dict(anchor_position=j,anchor_row=ai,declared_ranks=manifest['spec']['positive_ranks'],fp64_ranks=ranks,rank_errors=(np.array(ranks)-manifest['spec']['positive_ranks']).tolist(),negative_fp64_cosine=float(sims[a['negatives'][j]])))
    suffix='-'+spec['graph_name'] if spec.get('graph_name') else ''
    write(root/'verification'/f'pairs-{ds}{suffix}.json',dict(status='pass',graph=bind(base/'manifest.json'),anchor_count=len(a['anchors']),frozen_prefix=prefix_check,witnesses=witness,scope='FP64 witnesses characterize the declared FP32 training graph. They do not redefine its arithmetic or open query truth.'))


def trial_report(root,roster,spec):
    root=Path(root);doc=Path(spec['doc']);out=root/'reports'/spec['round'];out.mkdir(parents=True,exist_ok=True)
    selected=read(root/'reports/measurement/summary.json')['selected_common_target']
    profiles=list(spec['profiles'])
    for ds in roster['data']:
        for n in [2000000,4000000]:profiles.append(dict(dataset=ds,arm=selected,references=n,baseline=True))
    records={};samples={};matrices={};packages={}
    for ds,data in roster['data'].items():
        q=np.load(data['query_pack']['path']);items=[x for x in profiles if x['dataset']==ds];ms=[];keys=[]
        for p in items:
            mapped=p['arm'] if p.get('baseline') else p['arm']+'__'+p['routing']
            key=f'{ds}/{mapped}/{p["references"]}';a=np.load(root/'scores'/ds/f'{mapped}-{p["references"]}'/'per-query.npz')
            assert np.array_equal(a['query_ids'],q['ids']) and np.array_equal(a['query_families'],q['families'])
            matrix=metric_matrix(a)[:4096];ms.append(matrix);keys.append(key);matrices[key]=matrix
            if not p.get('baseline'):
                pkgkey=ds+'/'+p['arm'];fit=read(root/'models'/ds/p['arm']/'fit.json');serving=read(root/'serving'/ds/p['arm']/'summary.json')
                packages[pkgkey]=dict(fit=fit,serving=serving)
        point,ci,bs,digest=paired_intervals(np.concatenate(ms,axis=1),q['families'][:4096],ds)
        assert digest==read(root/'reports/measurement'/f'{ds}-bootstrap.json')['draw_sha256']
        for i,key in enumerate(keys):
            lo=i*len(METRICS);hi=lo+len(METRICS);samples[key]=bs[:,lo:hi]
            records[key]={k:dict(point=float(point[lo+j]),ci95=ci[:,lo+j].tolist()) for j,k in enumerate(METRICS)}
        np.savez_compressed(out/f'{ds}-bootstrap.npz',samples=bs,keys=np.array(keys),metrics=np.array(METRICS))
        write(out/f'{ds}-bootstrap.json',dict(draw_sha256=digest,replicates=8192,keys=keys,metrics=METRICS))
    pairs=[]
    for p in spec['profiles']:
        ds,n=p['dataset'],p['references'];pairs.append((f'{ds}/{p["arm"]}__{p["routing"]}/{n}',f'{ds}/{selected}/{n}'))
    pairs+=spec.get('contrasts',[]);contrasts={}
    for left,right in dict.fromkeys(tuple(x) for x in pairs):
        delta=samples[left]-samples[right];ci=np.sort(delta,axis=0)[[204,7987]];point=(matrices[left]-matrices[right]).mean(0)
        contrasts[left+'--minus--'+right]={k:dict(point=float(point[j]),ci95=ci[:,j].tolist()) for j,k in enumerate(METRICS)}
    utilities={}
    arms=sorted({(p['arm'],p['routing']) for p in spec['profiles']})
    for arm,mode in arms:
        cells=[records[f'{ds}/{arm}__{mode}/{n}'] for ds in roster['data'] for n in [2000000,4000000]]
        utilities[arm+'__'+mode]=float(np.mean([sum(c[k]['point'] for k in ['R0.1%','R1%','R10%'])/3 for c in cells]))
    strict_wins={}
    for arm,mode in arms:
        passed=True
        for ds in roster['data']:
            for n in [2000000,4000000]:
                c=contrasts[f'{ds}/{arm}__{mode}/{n}--minus--{ds}/{selected}/{n}']
                passed=passed and c['R0.1%']['ci95'][0]>0 and c['R1%']['ci95'][0]>0 and c['tail10%']['ci95'][1]<0
        strict_wins[arm+'__'+mode]=dict(all_four_cells=bool(passed),within_35MB=all(packages[ds+'/'+arm]['serving']['package_bytes']<=35000000 for ds in roster['data']))
    summary=clean(dict(round=spec['round'],baseline=selected,records=records,contrasts=contrasts,utilities=utilities,strict_wins=strict_wins,packages=packages,scope='Exposed development, one fit per cell; pointwise family bootstrap does not correct selection or establish seed robustness.'))
    write(out/'summary.json',summary)
    with (doc/'experiments'/(spec['round']+'-all-metrics.csv')).open('w') as f:
        writer=csv.writer(f,lineterminator="\n");writer.writerow(['kind','profile_or_contrast','metric','point_fraction','lower95_fraction','upper95_fraction'])
        for kind,group in [('absolute',records),('contrast',contrasts)]:
            for key,values in group.items():
                for metric,v in values.items():writer.writerow([kind,key,metric,v['point'],*v['ci95']])
    def cell(v):return f'{v["point"]*100:.3f} [{v["ci95"][0]*100:.3f}, {v["ci95"][1]*100:.3f}]'
    lines=[f'# {spec["round"]} — coarse students','',f'Common baseline: {selected}. Global-visibility recall and tail metrics recover mass-15 source truth and are percentages, with pointwise 95% paired-family intervals on the 4096 development families. Intervals are not adjusted for exposed target/recipe selection. Package sizes are bytes and request times are milliseconds. No protected panel was used.','', '| Dataset / model / routing / references | R0.1% | R1% | Tail10% | Package bytes | Warm singleton ms |','| --- | ---: | ---: | ---: | ---: | ---: |']
    for p in spec['profiles']:
        ds,arm,mode,n=p['dataset'],p['arm'],p['routing'],p['references'];key=f'{ds}/{arm}__{mode}/{n}';r=records[key];serve=packages[ds+'/'+arm]['serving'];lat=serve['modes'][mode]['timings']['singleton']['median_seconds']*1000
        lines.append('| '+key+' | '+' | '.join(cell(r[k]) for k in ['R0.1%','R1%','tail10%'])+f' | {serve["package_bytes"]:,} | {lat:.3f} |')
    lines+=['','Paired differences from the selected existing map, in percentage points:','', '| Profile | R0.1% | R1% | Tail10% |','| --- | ---: | ---: | ---: |']
    for p in spec['profiles']:
        ds,n=p['dataset'],p['references'];key=f'{ds}/{p["arm"]}__{p["routing"]}/{n}';v=contrasts[key+'--minus--'+f'{ds}/{selected}/{n}'];lines.append('| '+key+' | '+' | '.join(cell(v[k]) for k in ['R0.1%','R1%','tail10%'])+' |')
    lines+=['',f'[All six budgets, tail metrics and registered paired contrasts]({spec["round"]}-all-metrics.csv). Complete fit traces, gradient calibration, request timings, package bindings and bootstrap draws are retained under `gsv:{out}`. Package bytes exclude the upstream encoder/PCA and shared runtime; placement consumes only canonical vectors and packaged weights.','', 'This generated evidence page precedes root interpretation and independent scalar claims review. A high selection utility alone does not establish a strict coarse win.','']
    (doc/'experiments'/(spec['round']+'-learning.md')).write_text('\n'.join(lines))
