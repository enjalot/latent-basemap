"""Matched-identity differences in responses to eight already-completed interventions."""
import argparse
import math
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now, array_sha
from depth_resolution_math import Inputs
from inference import bootstrap, intervals
from paired_spaces import canonical_rows
from report_metric import export

PREFIX='paired-response-'
Q=2048
BUDGETS=[15,250,2000,16000]
SEED=202610196700
PAIRS=[('monet-clip512','monet-dino1536'),('jina-fineweb-paired','qwen-fineweb-paired')]
TREATMENTS=[
 ('hierarchy','Hierarchy vs flat413','backbone-hierarchy-evaluation-v1/{key}/backbone_fine15-recall.f64.npy','backbone-hierarchy-evaluation-v1/{key}/flat413_long-recall.f64.npy','262K support; parent263/local100 versus flat413, equal row-epochs,17versus1fits and2versus1placements.'),
 ('half_blend','Half blend vs flat413','backbone-static-blend-evaluation-v1/{key}/local_fraction0.5-recall.f64.npy','backbone-static-blend-evaluation-v1/{key}/flat413_long-recall.f64.npy','Same262K backbone fits; static50/50 composition, equal fit row-epochs to flat413, two placement passes.'),
 ('larger_support','Support65K to262K','support-dose-factorial-evaluation-v1/{key}/large200-recall.f64.npy','support-dose-factorial-evaluation-v1/{key}/small200-recall.f64.npy','Fixed200epochs,4x support and fit row-epochs; not equal work.'),
 ('longer_fit','Epochs200 to800','support-dose-factorial-evaluation-v1/{key}/large800-recall.f64.npy','support-dose-factorial-evaluation-v1/{key}/large200-recall.f64.npy','Fixed262K support,4x epochs and fit row-epochs.'),
 ('partial_whitening','Partial whitening','metric-evaluation-v1/{key}/partial-whiten-renorm/new_map_original_truth-recall.f64.npy','static-evaluation-v2/{key}/whole250-recall.f64.npy','Training-fitted metric transform,65Ksupport/250epochs; retains original source-neighbor truth.'),
 ('mixed_sampling','25%FPS mixture','mixture-support-evaluation-v1/{key}/recall.f64.npy','static-evaluation-v2/{key}/whole250-recall.f64.npy','65K support/250epochs;25%farthest-point plus75%uniform versus uniform; selection/search work additional.'),
 ('farthest_sampling','All FPS sampling','representative-evaluation-v1/{key}/farthest_first/recall.f64.npy','static-evaluation-v2/{key}/whole250-recall.f64.npy','65K support/250epochs; farthest-point versus uniform; selection/search work additional.'),
 ('confidence_gate','Gate vs constant','confidence-blend-evaluation-v1/main/{key}/confidence_gated-recall.f64.npy','confidence-blend-evaluation-v1/main/{key}/training_mean-recall.f64.npy','Same262Kparent/local fits and two placements; pointwise vote gate versus training-mean constant weight.')]


def columns():return [dict(intervention=t[0],budget=b) for t in TREATMENTS for b in BUDGETS]


def checked_stage(a,name):
    root=H/name;a.bind(root/'terminal.json');t=read(root/'terminal.json');assert t['status']=='complete' and t['returncode']==0
    a.bind(root/'summary.json',t['summary_sha256']);return root,read(root/'summary.json')


def checked_array(a,path):
    path=Path(path);r=a.receipt(path.parent);value=a.array(path.parent,path.name,r)
    assert value.shape==(Q,4) and np.isfinite(value).all() and value.min()>=-1e-13 and value.max()<=1+1e-13
    return value


def identity(a,first,second):
    records=[]
    for role in ['training','reference','query']:
        values=[]
        for name in [first,second]:
            training=H/'training-panels-v1'/name;a.receipt(training)
            root=training if role=='training' else H/'evaluation-panels-v1'/name
            filename='source-rows.u32.npy' if role=='training' else role+'-rows.u32.npy'
            a.array(root,filename)
            values.append(canonical_rows(name,role))
        np.testing.assert_array_equal(*values)
        records.append(dict(role=role,rows=len(values[0]),canonical_identity_sha256=array_sha(values[0])))
    family=[]
    for name in [first,second]:family.append(a.array(H/'evaluation-panels-v1'/name,'query-family.npy'))
    np.testing.assert_array_equal(*family);assert len(np.unique(family[0]))==Q
    return records


def labels(a,first,second,dimension):
    axes={}
    for side,name in [('first',first),('second',second)]:
        root=H/'cohorts-v1'/name;r=a.receipt(root);a.bind(root/'labels.json',r['files']['labels.json'])
        for axis,items in read(root/'labels.json').items():axes[side+':'+axis]=np.asarray(items)
        boundary=a.array(H/'static-evaluation-v2'/f'{name}-{dimension}d','query-boundary.bool.npy')
        axes[side+':boundary']=np.where(boundary,'boundary','interior')
    pair=H/'paired-spaces-v1'/(first+'__'+second);pr=a.receipt(pair)
    shared=a.array(pair,'query-source-truth-overlap.f64.npy',pr)
    names=np.asarray(['[0,.25)','[.25,.5)','[.5,.75)','[.75,1]'])
    axes['paired:source15_overlap']=names[np.minimum(np.searchsorted([.25,.5,.75],shared,side='right'),3)]
    return axes


def bytes_guard():
    guard();seen=set();total=0
    for root in H.glob(PREFIX+'*'):
        if not root.is_dir():continue
        for p in root.rglob('*'):
            if p.is_file():
                s=p.stat();key=(s.st_dev,s.st_ino)
                if key not in seen:total+=s.st_blocks*512;seen.add(key)
    assert total<.08*2**30,'Paired response80MiB approximate cap (.08GiB)'
    return total


def evaluate(out,intent):
    a=Inputs();records=[]
    for stage in intent['completed_source_stages']:checked_stage(a,stage)
    for first,second in PAIRS:
        matching=identity(a,first,second)
        for dimension in [2,3]:
            guard();key=first+'__'+second+f'-{dimension}d';root=out/key;root.mkdir();effects=[];paths=[]
            for name in [first,second]:
                modelkey=f'{name}-{dimension}d';arrays=[];bound=[]
                for treatment in TREATMENTS:
                    candidate=H/treatment[2].format(key=modelkey);control=H/treatment[3].format(key=modelkey)
                    arrays.append(checked_array(a,candidate)-checked_array(a,control))
                    bound.append(dict(intervention=treatment[0],candidate=str(candidate),control=str(control),candidate_sha256=a.bind(candidate),control_sha256=a.bind(control)))
                effects.append(np.concatenate(arrays,axis=1));paths.append(bound)
            effects=np.stack(effects);delta=effects[1]-effects[0];assert delta.shape==(Q,32)
            rep,qualification=bootstrap(delta,SEED);ci=intervals(rep,32)
            result=[]
            for j,c in enumerate(columns()):
                result.append(dict(**c,first_effect=float(effects[0,:,j].mean()),second_effect=float(effects[1,:,j].mean()),
                    interaction=float(delta[:,j].mean()),conditional_family_adjusted95_interval=ci[j].tolist(),
                    query_positive_fraction=float(np.mean(delta[:,j]>1e-13)),query_negative_fraction=float(np.mean(delta[:,j]<-1e-13))))
            cohorts={}
            for axis,items in labels(a,first,second,dimension).items():
                groups={}
                for group in np.unique(items):
                    mask=items==group;groups[str(group)]=dict(queries=int(mask.sum()),eligible=bool(mask.sum()>=40),
                        first_effect=effects[0,mask].mean(0).tolist(),second_effect=effects[1,mask].mean(0).tolist(),interaction=delta[mask].mean(0).tolist())
                cohorts[axis]=groups
            for f,v in [('model-effects.f64.npy',effects),('query-interaction.f64.npy',delta),('bootstrap.f64.npy',rep)]:np.save(root/f,v)
            record=dict(status='complete',utc=now(),first=first,second=second,dimension=dimension,references=262144,queries=Q,
                identity_checks=matching,source_score_paths=paths,contrasts=result,cohorts=cohorts,bootstrap=qualification,
                bindings=a.bindings.copy(),files={p.name:sha(p) for p in root.glob('*.npy')},scope=intent['scope'])
            write(root/'complete.json',record);records.append(dict(first=first,second=second,dimension=dimension,receipt_sha256=sha(root/'complete.json')))
            write(out/'progress.json',dict(status='paired_model_responses',utc=now(),complete=len(records),total=4));bytes_guard()
    return dict(cases=records,contrasts=128,bindings=a.bindings,artifact_bytes=bytes_guard(),new_fits=0,new_placements=0)


def audit(out,intent):
    a=Inputs();root,s=checked_stage(a,PREFIX+'evaluation-v1');rows=[];cohorts=[];checks=[]
    assert len(s['cases'])==4
    for case in s['cases']:
        first,second,dimension=case['first'],case['second'],case['dimension'];key=first+'__'+second+f'-{dimension}d';folder=root/key
        a.bind(folder/'complete.json',case['receipt_sha256']);r=a.receipt(folder)
        for p,digest in r['bindings'].items():a.bind(p,digest)
        for f,digest in r['files'].items():a.bind(folder/f,digest)
        assert r['identity_checks']==identity(a,first,second)
        effects=a.array(folder,'model-effects.f64.npy',r);delta=a.array(folder,'query-interaction.f64.npy',r);rep=a.array(folder,'bootstrap.f64.npy',r)
        assert effects.shape==(2,Q,32) and delta.shape==(Q,32) and rep.shape==(20000,32)
        assert r['bootstrap']['seed']==SEED and r['bootstrap']['draws']==20000
        for side,name in enumerate([first,second]):
            for k,treatment in enumerate(TREATMENTS):
                p=r['source_score_paths'][side][k];assert p['intervention']==treatment[0]
                assert p['candidate']==str(H/treatment[2].format(key=f'{name}-{dimension}d'))
                assert p['control']==str(H/treatment[3].format(key=f'{name}-{dimension}d'))
                for field in ['candidate','control']:a.bind(p[field],p[field+'_sha256'])
                candidate=np.load(p['candidate']);control=np.load(p['control'])
                # Explicit scalar subtraction independently reconstructs every
                # original model response before comparing the two models.
                expected=np.asarray([[float(candidate[q,b])-float(control[q,b]) for b in range(4)] for q in range(Q)])
                np.testing.assert_array_equal(effects[side,:,4*k:4*k+4],expected)
        for q in range(Q):
            np.testing.assert_array_equal(delta[q],np.asarray([float(effects[1,q,j])-float(effects[0,q,j]) for j in range(32)]))
        ci=np.quantile(rep,[.025/32,1-.025/32],axis=0).T;rng=np.random.default_rng(SEED);draws=0
        for begin in range(0,20000,128):
            sample=rng.integers(Q,size=(min(128,20000-begin),Q))
            for draw in sorted({0,127,128,9999,19999}.intersection(range(begin,begin+len(sample)))):
                expected=[math.fsum(delta[sample[draw-begin],j])/Q for j in range(32)]
                np.testing.assert_allclose(rep[draw],expected,atol=2e-13,rtol=0);draws+=1
        assert draws==5 and len(r['contrasts'])==32
        for j,(column,c) in enumerate(zip(columns(),r['contrasts'])):
            assert all(c[k]==v for k,v in column.items())
            values=[math.fsum(effects[0,:,j])/Q,math.fsum(effects[1,:,j])/Q,math.fsum(delta[:,j])/Q]
            np.testing.assert_allclose(values,[c['first_effect'],c['second_effect'],c['interaction']],atol=2e-13,rtol=0)
            np.testing.assert_allclose(ci[j],c['conditional_family_adjusted95_interval'],atol=2e-13,rtol=0)
            assert c['query_positive_fraction']==sum(v>1e-13 for v in delta[:,j])/Q and c['query_negative_fraction']==sum(v< -1e-13 for v in delta[:,j])/Q
            rows.append(dict(first=first,second=second,dimension=dimension,**column,first_effect_pp=100*values[0],second_effect_pp=100*values[1],
                interaction_pp=100*values[2],CI_low_pp=100*ci[j,0],CI_high_pp=100*ci[j,1],original_family_size=32,
                positive_query_fraction=c['query_positive_fraction'],negative_query_fraction=c['query_negative_fraction']))
        axes=labels(a,first,second,dimension);assert set(axes)==set(r['cohorts'])
        for axis,items in axes.items():
            groups=r['cohorts'][axis];assert set(groups)==set(np.unique(items))
            for group,c in groups.items():
                mask=items==group;size=int(mask.sum());assert size==c['queries'] and c['eligible']==(size>=40)
                firstmean=[math.fsum(effects[0,mask,j])/size for j in range(32)];secondmean=[math.fsum(effects[1,mask,j])/size for j in range(32)];difference=[math.fsum(delta[mask,j])/size for j in range(32)]
                for k,values in [('first_effect',firstmean),('second_effect',secondmean),('interaction',difference)]:np.testing.assert_allclose(c[k],values,atol=2e-13,rtol=0)
                for j,column in enumerate(columns()):cohorts.append(dict(first=first,second=second,dimension=dimension,axis=axis,group=group,queries=size,eligible=size>=40,**column,
                    first_effect_pp=100*firstmean[j],second_effect_pp=100*secondmean[j],interaction_pp=100*difference[j]))
        checks.append(dict(first=first,second=second,dimension=dimension,original_model_effect_cells=2*Q*32,interaction_cells=Q*32,independent_bootstrap_draws=5,matching_identity_roles=r['identity_checks']))
    assert len(rows)==128
    export(out/'all-interactions.csv',rows);export(out/'all-cohorts.csv',cohorts);write(out/'case-checks.json',checks);write(out/'bindings.json',a.bindings)
    return dict(cases=4,contrasts=128,cohort_rows=len(cohorts),independent_original_model_effect_cells=4*2*Q*32,independent_interaction_cells=4*Q*32,
        independent_bootstrap_draws=20,verified_bindings=len(a.bindings),bindings_sha256=sha(out/'bindings.json'),
        files={f:sha(out/f) for f in ['all-interactions.csv','all-cohorts.csv','case-checks.json']},artifact_bytes=bytes_guard(),new_fits=0,new_placements=0,
        scope='Whole matched-identity response audit. All128contrasts and32-contrast families remain explicit. Responses are to different representation-defined source-neighbor tasks; no isolated architecture, semantic quality or fresh-confirmation claim.')


def qualify():
    rng=np.random.default_rng(6700);scores=rng.uniform(size=(2,2,43,4));effects=scores[:,0]-scores[:,1];interaction=effects[1]-effects[0]
    for q in range(43):
        for j in range(4):
            expected=(float(scores[1,0,q,j])-float(scores[1,1,q,j]))-(float(scores[0,0,q,j])-float(scores[0,1,q,j]))
            assert interaction[q,j]==expected
    np.testing.assert_array_equal((effects[0]-effects[1]),-interaction)
    identical=np.stack([effects[0],effects[0]]);np.testing.assert_array_equal(identical[1]-identical[0],0)
    return dict(status='passed',scalar_difference_of_differences_cells=172,model_reversal_changes_sign=True,identical_responses_zero=True,new_data_or_quality_read=False)


def run(mode):
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);intent=read(H/(PREFIX+'intent-v1.json'));write(out/'intent.json',intent)
    assert intent['columns']==columns() and intent['pairs']==[list(p) for p in PAIRS]
    result=evaluate(out,intent) if mode=='evaluate' else audit(out,intent)
    write(out/'summary.json',dict(status='complete',utc=now(),seconds=time.monotonic()-tick,mode=mode,**result))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['evaluate','audit'],required=True);args=p.parse_args()
    with threadpool_limits(limits=2):run(args.mode)
