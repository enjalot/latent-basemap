"""Offline source-relation diagnostics; never used by a placement request."""
from pathlib import Path
import math,time
import numpy as np
import torch
from .io import read,write,bind,checked,load
from .scoring import paired_intervals


def self_rows(reference_ids,query_ids):
    order=np.argsort(reference_ids,kind='stable');sorted_ids=np.asarray(reference_ids)[order]
    assert np.all(sorted_ids[1:]!=sorted_ids[:-1])
    positions=np.searchsorted(sorted_ids,query_ids);valid=positions<len(order)
    result=np.full(len(query_ids),-1,np.int64)
    ix=np.flatnonzero(valid);ix=ix[sorted_ids[positions[ix]]==query_ids[ix]]
    result[ix]=order[positions[ix]]
    return result


def prepare_query_pairs(root,roster,spec):
    root=Path(root);ds=spec['dataset'];data=roster['data'][ds]
    out=root/'diagnostics/query-pairs'/ds;out.mkdir(parents=True,exist_ok=True)
    qpack=np.load(checked(data['query_pack']));raw=load(data['source_reference']);ids=load(data['reference_ids'])
    assert raw.shape==(4000000,768) and len(ids)==4000000 and qpack['vectors'].shape==(6656,768)
    excluded=self_rows(ids,qpack['ids'])
    x=torch.as_tensor(np.array(raw,copy=True),device='cuda');x=x/torch.linalg.vector_norm(x,dim=1,keepdim=True)
    q=torch.as_tensor(np.array(qpack['vectors'],dtype=np.float32,copy=True),device='cuda');q=q/torch.linalg.vector_norm(q,dim=1,keepdim=True)
    ranks=np.asarray(spec['positive_ranks'],np.int64);k=int(ranks.max());manifests={}
    for n in spec['reference_counts']:
        base=out/str(n);base.mkdir(parents=True,exist_ok=True);tick=time.monotonic()
        rng=np.random.Generator(np.random.PCG64(spec['negative_seeds'][str(n)]))
        positives=np.empty((len(q),len(ranks)),np.int64);positive_cosines=np.empty(positives.shape,np.float32)
        negatives=np.empty(len(q),np.int64);negative_cosines=np.empty(len(q),np.float32);cutoffs=np.empty(len(q),np.float32)
        for first in range(0,len(q),spec['query_batch']):
            query=q[first:first+spec['query_batch']];count=len(query);exclude=excluded[first:first+count]
            bestv=torch.full((count,k),-torch.inf,device='cuda');besti=torch.full((count,k),-1,device='cuda',dtype=torch.int64);bestkey=torch.full_like(besti,-1)
            for lo in range(0,n,spec['reference_chunk']):
                hi=min(n,lo+spec['reference_chunk']);block=query@x[lo:hi].T
                local=exclude-lo;valid=(local>=0)&(local<hi-lo);rows=np.flatnonzero(valid)
                if len(rows):block[torch.as_tensor(rows,device='cuda'),torch.as_tensor(local[valid],device='cuda')]=-torch.inf
                block=block+0.0;bits=block.view(torch.int32).to(torch.int64);ordered=torch.where(bits<0,~bits,bits+2147483648)
                keys=(ordered<<(n-1).bit_length())+(n-torch.arange(lo,hi,device='cuda'))
                key,index=torch.topk(keys,k=min(k,hi-lo),dim=1,largest=True,sorted=True);values=block.gather(1,index);index=index+lo
                values=torch.cat((bestv,values),1);indices=torch.cat((besti,index),1);keys=torch.cat((bestkey,key),1)
                bestkey,which=torch.topk(keys,k=k,dim=1,largest=True,sorted=True);bestv=values.gather(1,which);besti=indices.gather(1,which)
            last=first+count;positives[first:last]=besti[:,ranks-1].cpu().numpy();positive_cosines[first:last]=bestv[:,ranks-1].cpu().numpy();cutoffs[first:last]=bestv[:,-1].cpu().numpy()
            pending=np.arange(count);chosen=np.empty(count,np.int64);chosen_cos=np.empty(count,np.float32)
            for attempt in range(spec['max_negative_rounds']):
                candidates=rng.integers(0,n,size=(len(pending),spec['negative_candidates']),dtype=np.int64)
                blocked=(candidates==exclude[pending,None])|np.any(candidates[:,:,None]==positives[first:last][pending,None,:],axis=2)
                cosines=(query[pending,None,:]*x[torch.as_tensor(candidates,device='cuda')]).sum(2)
                cosines.masked_fill_(torch.as_tensor(blocked,device='cuda'),torch.inf)
                values,indices=cosines.min(1);values=values.cpu().numpy();indices=indices.cpu().numpy()
                accepted=np.isfinite(values)&(values<cutoffs[first:last][pending])
                chosen[pending[accepted]]=candidates[np.arange(len(pending))[accepted],indices[accepted]];chosen_cos[pending[accepted]]=values[accepted]
                pending=pending[~accepted]
                if not len(pending):break
            assert not len(pending),'No declared far negative for query relation graph'
            negatives[first:last]=chosen;negative_cosines[first:last]=chosen_cos
            write(base/'progress.json',dict(queries=last,total=len(q),seconds=time.monotonic()-tick))
        arrays=dict(query_ids=qpack['ids'],positives=positives,positive_cosines=positive_cosines,negatives=negatives,negative_cosines=negative_cosines,rank2000_cosines=cutoffs,excluded_rows=np.where(excluded<n,excluded,-1))
        for name,value in arrays.items():np.save(base/(name+'.npy'),value)
        torch.cuda.synchronize()
        write(base/'manifest.json',dict(dataset=ds,references=n,spec=spec,seconds=time.monotonic()-tick,files={name:bind(base/(name+'.npy')) for name in arrays},inputs={name:data[name] for name in ['query_pack','source_reference','reference_ids']},scope='Offline FP32 source-relation evaluation graph over the full declared reference prefix. Never training supervision or a request-time lookup.'))
        manifests[str(n)]=bind(base/'manifest.json')
    write(out/'manifest.json',dict(dataset=ds,references=manifests))


def verify_query_pairs(root,roster,spec):
    root=Path(root);ds=spec['dataset'];data=roster['data'][ds];base=root/'diagnostics/query-pairs'/ds
    qpack=np.load(checked(data['query_pack']));x=load(data['source_reference']);ids=load(data['reference_ids']);records={}
    for n in [2000000,4000000]:
        path=base/str(n)/'manifest.json';manifest=read(path);a={k:load(checked(v)) for k,v in manifest['files'].items()}
        assert np.array_equal(a['query_ids'],qpack['ids']) and a['positives'].shape==(6656,5) and a['negatives'].shape==(6656,)
        assert np.isfinite(a['positive_cosines']).all() and np.isfinite(a['negative_cosines']).all()
        assert np.all(a['positive_cosines'][:,:-1]>=a['positive_cosines'][:,1:])
        assert np.array_equal(a['positive_cosines'][:,-1],a['rank2000_cosines'])
        assert np.all((a['positives']>=0)&(a['positives']<n)) and np.all((a['negatives']>=0)&(a['negatives']<n))
        assert np.all(a['negative_cosines']<a['rank2000_cosines'])
        assert not np.any(ids[a['positives']]==qpack['ids'][:,None]) and not np.any(ids[a['negatives']]==qpack['ids'])
        assert not np.any(a['negatives'][:,None]==a['positives'])
        assert np.array_equal(a['excluded_rows'],self_rows(ids[:n],qpack['ids']))
        witnesses=[]
        for j in spec['witness_positions']:
            query=np.asarray(qpack['vectors'][j],np.float64);query/=np.linalg.norm(query);cosines=np.empty(n,np.float64)
            for first in range(0,n,32768):
                z=np.array(x[first:min(n,first+32768)],dtype=np.float64);z/=np.linalg.norm(z,axis=1,keepdims=True);cosines[first:first+len(z)]=z@query
            cosines[np.asarray(ids[:n])==qpack['ids'][j]]=-np.inf;rows=np.arange(n);ranks=[]
            for endpoint in a['positives'][j]:
                endpoint=int(endpoint);value=cosines[endpoint]
                ranks.append(int(np.count_nonzero(cosines>value)+np.count_nonzero((cosines==value)&(rows<endpoint))+1))
            witnesses.append(dict(query_position=j,fp64_ranks=ranks,rank_errors=(np.asarray(ranks)-manifest['spec']['positive_ranks']).tolist(),negative_fp64_cosine=float(cosines[a['negatives'][j]])))
        records[str(n)]=dict(manifest=bind(path),witnesses=witnesses,maximum_absolute_fp64_rank_error=max(abs(v) for row in witnesses for v in row['rank_errors']))
    write(base/'audit.json',dict(status='pass',references=records,scope='Root post-run shape/ID/acceptance checks and FP64 rank witnesses for a declared FP32 graph; witnesses characterize arithmetic differences without redefining the graph.'))


def relation_values(anchor,reference,positives,negatives,scale,epsilon,margin):
    anchor=np.asarray(anchor,np.float64)
    positive=(np.sum(((anchor[:,None,:]-np.asarray(reference[positives],np.float64))/scale)**2,axis=2)+epsilon)
    negative=(np.sum(((anchor-np.asarray(reference[negatives],np.float64))/scale)**2,axis=1)+epsilon)
    return np.logaddexp(0.,np.log(positive/negative[:,None])+math.log(margin)).mean(1)


def relation_diagnostic(root,roster,spec):
    root=Path(root);out=root/'reports'/spec['round'];out.mkdir(parents=True,exist_ok=True)
    records={};contrasts={};audits={};draws={};artifacts={}
    for ds,data in roster['data'].items():
        target=roster['targets'][ds];checked(target['manifest']);graph=read(checked(target['training_graph']));training={k:load(checked(graph['files'][k])) for k in ['anchors','positives','negatives']}
        audit_path=root/'diagnostics/query-pairs'/ds/'audit.json';audit=read(audit_path);assert audit['status']=='pass'
        audits[ds]=dict(artifact=bind(audit_path),maximum_absolute_fp64_rank_errors={n:v['maximum_absolute_fp64_rank_error'] for n,v in audit['references'].items()})
        query_graphs={n:{k:load(checked(v)) for k,v in read(root/'diagnostics/query-pairs'/ds/str(n)/'manifest.json')['files'].items()} for n in [2000000,4000000]}
        cells=[c for c in roster['cells'] if c['dataset']==ds]+[dict(dataset=ds,arm='UC_W2048_D3',coordinates=target['coordinates'])]
        columns=[];names=[];matrices={}
        for cell in cells:
            arm=cell['arm'];base=out/ds/arm;base.mkdir(parents=True,exist_ok=True)
            if 'fit_audit' in cell:assert read(cell['fit_audit'])['status']=='pass'
            coordinates={role:load(value) for role,value in cell['coordinates'].items()};scale=target['frame']['scale']
            assert all(coordinates[role].shape==(count,3) for role,count in [('train',2000000),('query',6656),('reference',4000000)])
            train=relation_values(coordinates['train'][training['anchors']],coordinates['train'],training['positives'],training['negatives'],scale,roster['rank_epsilon'],roster['rank_margin_ratio'])
            assert np.isfinite(train).all();np.save(base/'training-loss.npy',train);training_mean=float(train.mean())
            assert float(load(base/'training-loss.npy').mean())==training_mean
            for n,a in query_graphs.items():
                values=relation_values(coordinates['query'],coordinates['reference'][:n],a['positives'],a['negatives'],scale,roster['rank_epsilon'],roster['rank_margin_ratio'])
                assert values.shape==(6656,) and np.isfinite(values).all();np.save(base/(str(n)+'-query-loss.npy'),values)
                key=f'{ds}/{arm}/{n}';records[key]=dict(training_mean=training_mean,panel_means={panel:float(values[lo:hi].mean()) for panel,(lo,hi) in roster['panels'].items()})
                columns.append(values[:4096]);names.append(key);matrices[key]=values[:4096]
                assert records[key]['panel_means']['dev']==float(load(base/(str(n)+'-query-loss.npy'))[:4096].mean())
            artifacts[ds+'/'+arm]=dict(inputs={role:bind(value['path'] if isinstance(value,dict) else value) for role,value in cell['coordinates'].items()},outputs={p.name:bind(p) for p in base.glob('*.npy')})
        qpack=np.load(data['query_pack']['path']);point,ci,samples,digest=paired_intervals(np.column_stack(columns),qpack['families'][:4096],ds)
        assert digest==read(root/'reports/measurement'/f'{ds}-bootstrap.json')['draw_sha256'];draws[ds]=digest
        np.savez_compressed(out/(ds+'-bootstrap.npz'),profiles=np.array(names),samples=samples)
        for i,key in enumerate(names):
            assert np.isclose(point[i],records[key]['panel_means']['dev'],rtol=1e-12,atol=1e-14)
            records[key]['development']=dict(point=float(point[i]),ci95=ci[:,i].tolist())
            records[key]['development_minus_training']=dict(point=float(point[i]-records[key]['training_mean']),ci95=(ci[:,i]-records[key]['training_mean']).tolist())
        pairs=[]
        for n in [2000000,4000000]:
            for cell in cells:
                arm=cell['arm']
                if arm=='UC_W2048_D3':continue
                pairs.append((f'{ds}/{arm}/{n}',f'{ds}/UC_W2048_D3/{n}'))
                if arm.endswith('_MAIN'):pairs.append((f'{ds}/{arm}/{n}',f'{ds}/{arm.replace("_MAIN","_PB")}/{n}'))
                if '_RANK_' in arm:pairs.append((f'{ds}/{arm}/{n}',f'{ds}/{arm.replace("_RANK_","_MSE_")}/{n}'))
                if arm.startswith('S34_'):pairs.append((f'{ds}/{arm}/{n}',f'{ds}/{arm.replace("S34_","S8_",1)}/{n}'))
        for left,right in pairs:
            i,j=names.index(left),names.index(right);difference=samples[:,i]-samples[:,j]
            contrasts[left+'--minus--'+right]=dict(point=float((matrices[left]-matrices[right]).mean()),ci95=np.sort(difference)[[204,7987]].tolist())
    scope='Adaptive exposed-development surrogate diagnostic, one fitted instance; dimensionless FP64 saved-coordinate loss, lower is better. Pointwise paired-family intervals are unadjusted for adaptive selection. Training and reference pair populations differ. This does not replace coarse metrics or identify a unique failure mechanism.'
    summary=dict(status='pass',records=records,contrasts=contrasts,draw_hashes=draws,verification=audits,scope=scope)
    write(out/'summary.json',summary);write(out/'artifact-bindings.json',artifacts)
    write(Path(spec['doc'])/'reviews'/'relations-scalar-evidence-v1.json',dict(summary,artifact=bind(out/'summary.json'),accounting_snapshot=read(root/'status.json')))
    def fmt(v):return f'{v["point"]:.6g} [{v["ci95"][0]:.6g}, {v["ci95"][1]:.6g}]'
    lines=['# Source-relation surrogate diagnostic','',scope,'','| Source / model / reference count | Full training-bank loss | Development loss [95%] | Development minus training [95%] |','| --- | ---: | ---: | ---: |']
    for key,r in records.items():lines.append(f'| {key} | {r["training_mean"]:.6g} | {fmt(r["development"])} | {fmt(r["development_minus_training"])} |')
    lines+=['','| Paired contrast | Development loss difference [95%] |','| --- | ---: |']
    for key,v in contrasts.items():lines.append(f'| {key} | {fmt(v)} |')
    lines+=['',f'All panel means, fixed-bank and per-query losses, graph bindings, FP64 rank witnesses and bootstrap samples: `gsv:{out}` and `gsv:{root}/diagnostics/query-pairs/`. This page precedes root interpretation and independent scalar claims review. No new model was fitted and no request used the offline source graphs.','']
    (Path(spec['doc'])/'experiments'/'relations-learning.md').write_text('\n'.join(lines))
