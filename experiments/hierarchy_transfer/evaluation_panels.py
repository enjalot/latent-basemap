"""Heldout ID/family-disjoint panels for the new common-recipe comparisons."""
import hashlib
import os
from pathlib import Path
import time
import numpy as np
from common import H, OA, C, PRIOR, guard, now, read, write, sha
from training_panels import gather, text_families, contains, KEYTYPE

TRAIN = H/'training-panels-v1'
NREF=262144
NQUERY=2048
QPOOL=8192


def digests(x):
    return np.frombuffer(b''.join(hashlib.blake2b(memoryview(row).cast('B'),digest_size=16).digest() for row in x),dtype='V16')


def training_record(name):return read(TRAIN/name/'complete.json')


def save_family(out,names,specs,queries,references,query_family,reference_family,extra):
    """Shared model pairs reject vector clones jointly before final query selection."""
    tick=time.monotonic();staged=[];accepted=np.ones(len(queries[0]),bool)
    for name,spec,qrows,rrows in zip(names,specs,queries,references):
        guard();folder=out/name;folder.mkdir();qx,_,_=gather(spec,qrows);rx,rl,_=gather(spec,rrows)
        qh=digests(qx);rh=digests(rx);th=np.load(TRAIN/name/'vector-digest.v16.npy')
        valid=~contains(qh,np.unique(np.r_[rh,th]));_,first=np.unique(qh,return_index=True)
        unique=np.zeros(len(qh),bool);unique[first]=True;valid &= unique;accepted &= valid
        np.save(folder/'reference-vectors.f32.npy',rx);np.save(folder/'reference-rows.u32.npy',rrows)
        np.save(folder/'reference-shard.u16.npy',rl);np.save(folder/'reference-vector-digest.v16.npy',rh)
        np.save(folder/'reference-family.npy',reference_family)
        staged.append((folder,qx,qrows,qh,int((~valid).sum())))
    chosen=np.flatnonzero(accepted)[:NQUERY];assert len(chosen)==NQUERY, 'insufficientclone-freequerypool'
    records=[]
    for name,(folder,qx,qrows,qh,rejected) in zip(names,staged):
        np.save(folder/'query-vectors.f32.npy',qx[chosen]);np.save(folder/'query-rows.u32.npy',qrows[chosen])
        np.save(folder/'query-vector-digest.v16.npy',qh[chosen]);np.save(folder/'query-family.npy',query_family[chosen])
        assert len(np.intersect1d(qrows[chosen],np.load(folder/'reference-rows.u32.npy')))==0
        assert not contains(query_family[chosen],np.unique(reference_family)).any()
        record={'status':'complete','utc':now(),'name':name,'queries':NQUERY,'references':NREF,
            'candidate_queries':len(qrows),'clone_or_within_query_repeat_rejections':rejected,
            'paired_union_rejections':int((~accepted).sum()),'chosen_priority_indices':chosen.tolist(),
            'training_receipt_sha256':sha(TRAIN/name/'complete.json'),'metadata':extra,
            'files':{p.name:sha(p) for p in folder.glob('*.npy')},'seconds':time.monotonic()-tick,
            'quality_outcomes_opened':False,'normalization':'SameFP32sourcecast+rowL2asowntrainingreservoir',
            'scope':'New common-fit heldout benchmark; truth measured against262Keligibleprojectedreferences, not fullcorpus.'}
        write(folder/'complete.json',record);records.append(record);print({'completed':name,'clone_rejections':rejected},flush=True)
    return records


def monet(out):
    meta=PRIOR/'monet-identity-metadata-v1';names=['monet-clip512','monet-dino1536']
    cluster=np.load(meta/'cluster.u64.npy',mmap_mode='r');valid=np.load(meta/'cluster-valid.bool.npy',mmap_mode='r')
    idvalid=np.load(meta/'id-valid.bool.npy',mmap_mode='r');source=np.load(meta/'source.u8.npy',mmap_mode='r')
    prefix=np.load(meta/'id-prefix.u16.npy',mmap_mode='r');value=np.load(meta/'id-value.u64.npy',mmap_mode='r')
    def keys(ids):
        r=np.empty(len(ids),KEYTYPE);r['prefix']=prefix[ids];r['value']=value[ids];return r
    forbidden_family=np.load(TRAIN/'monet-protected-families.u64.npy');forbidden_keys=np.load(TRAIN/'monet-protected-identities.npy')
    train_rows=np.load(TRAIN/names[0]/'source-rows.u32.npy');train_family=np.unique(cluster[train_rows])
    prior_train=np.unique(np.r_[np.load('/data2/monet/random-clip-4m/pool_pos.npy'),np.load('/data2/monet/random-dino-12m/full_pos.npy')])
    native_family=np.unique(cluster[prior_train][valid[prior_train]])
    rng=np.random.default_rng(202610181501);candidate=rng.choice(len(cluster),size=2000000,replace=False).astype(np.uint32)
    eligible=valid[candidate]&idvalid[candidate]&(source[candidate]<9)
    eligible &= ~contains(cluster[candidate],forbidden_family)&~contains(keys(candidate),forbidden_keys)
    eligible &= ~contains(cluster[candidate],train_family)
    pool=candidate[eligible];qpool=pool[~contains(cluster[pool],native_family)]
    _,first=np.unique(cluster[qpool],return_index=True);qpool=qpool[np.sort(first)][:QPOOL];assert len(qpool)==QPOOL
    qf=cluster[qpool];rpool=pool[~contains(cluster[pool],np.sort(qf))][:NREF];assert len(rpool)==NREF
    assert not np.isin(qpool,prior_train).any()
    extra={'seed':202610181501,'native_training_rows_excluded_from_query':len(prior_train),
        'native_training_families_excluded_from_query':len(native_family),'reference_family_policy':'exclude allnewtrainandcandidatequeryfamilies plus allpriorprotectedfamilies/identities',
        'source_names':read(meta/'summary.json')['source_names'],
        'query_pool_source_counts':np.bincount(source[qpool],minlength=9).tolist(),
        'paired_models_same_ids':True}
    records=save_family(out,names,[training_record(n)['source'] for n in names],[qpool,qpool],[rpool,rpool],qf,cluster[rpool],extra)
    for name in names:
        folder=out/name;np.save(folder/'query-source.u8.npy',source[np.load(folder/'query-rows.u32.npy')])
        np.save(folder/'reference-source.u8.npy',source[rpool])
        record=read(folder/'complete.json');record['files'].update({p.name:sha(p) for p in folder.glob('*-source.u8.npy')});write(folder/'complete.json',record)
    return records


def openalex(out):
    spec=training_record('openalex')['source'];universe=np.load(OA/'qualified-selection/pool_store_rows.u32.npy',mmap_mode='r')
    old=read(PRIOR/'openalex-confirmation-roles-v1/summary.json');excluded=[np.asarray(universe[:12000000])]
    registry=[]
    for entry in old['exclusions']:
        p=Path(entry['path']);excluded.append(np.load(p));registry.append({'path':str(p),'sha256':sha(p)})
    p=PRIOR/'openalex-confirmation-roles-v1/query_store_rows.u32.npy';excluded.append(np.load(p));registry.append({'path':str(p),'sha256':sha(p)})
    forbidden=np.unique(np.concatenate(excluded));rng=np.random.default_rng(202610181502)
    candidates=rng.choice(np.asarray(universe),size=700000,replace=False)
    queries=candidates[~contains(candidates,forbidden)][:QPOOL];assert len(queries)==QPOOL
    training=np.load(TRAIN/'openalex/source-rows.u32.npy');refs=candidates[~contains(candidates,np.unique(np.r_[queries,training]))][:NREF]
    assert len(refs)==NREF
    return save_family(out,['openalex'],[spec],[queries],[refs],queries,refs,
        {'seed':202610181502,'new_queries_exclude_original12Muniformtraining_and_previous19roles':True,
         'registry':registry,'qualified_pool_exact_vector_families_unique':True,'all_original_sealed_rows_excluded':True})


def text_one(out,name,chunks,seed):
    record=training_record(name);spec=record['source'];rng=np.random.default_rng(seed)
    candidates=rng.choice(spec['rows'],size=min(spec['rows'],900000),replace=False).astype(np.uint32)
    family,metadata=text_families(spec,candidates,chunks)
    train_family=np.unique(np.load(TRAIN/name/'family.npy'));allowed=~contains(family,train_family)
    pool=candidates[allowed];pf=family[allowed];_,first=np.unique(pf,return_index=True)
    qi=np.sort(first)[:QPOOL];queries=pool[qi];qf=pf[qi];assert len(queries)==QPOOL
    ri=np.flatnonzero(~contains(pf,np.unique(qf)))[:NREF];refs=pool[ri];assert len(refs)==NREF
    return save_family(out,[name],[spec],[queries],[refs],qf,pf[ri],
        {'seed':seed,'family_metadata':metadata,'training_family_exclusion':True,
         'known_prior_sealed_directory_payloads_opened':False,'family_scope':'url forFineweb;articleID forWikipedia;contiguouschunk_indexdocumentrun perPile shard'})


def paired_text(out):
    names=['jina-fineweb-paired','qwen-fineweb-paired'];js=training_record(names[0])['source'];qs=training_record(names[1])['source']
    seed=202610181506;rng=np.random.default_rng(seed);candidate=rng.choice(qs['rows'],size=1000000,replace=False).astype(np.uint32)
    chunks='/data/chunks/fineweb-edu-sample-10BT-chunked-500/train';fam,metadata=text_families(qs,candidate,chunks)
    allowed=~contains(fam,np.unique(np.load(TRAIN/names[1]/'family.npy')));candidate=candidate[allowed];fam=fam[allowed]
    _,first=np.unique(fam,return_index=True);qi=np.sort(first)[:QPOOL];queries=candidate[qi];qf=fam[qi];assert len(queries)==QPOOL
    ri=np.flatnonzero(~contains(fam,np.unique(qf)))[:NREF];refs=candidate[ri];assert len(refs)==NREF
    jstarts=np.r_[0,np.cumsum([r['shape'][0] for r in js['shards']])[:-1]]
    qends=np.cumsum([r['shape'][0] for r in qs['shards']]);qstarts=np.r_[0,qends[:-1]]
    def remap(rows):
        which=np.searchsorted(qends,rows,side='right');result=np.empty(len(rows),np.uint32)
        for i,q in enumerate(qs['shards']):
            j=next(k for k,s in enumerate(js['shards']) if Path(s['path']).name==Path(q['path']).name)
            take=which==i;result[take]=jstarts[j]+rows[take]-qstarts[i]
        return result
    return save_family(out,names,[js,qs],[remap(queries),queries],[remap(refs),refs],qf,fam[ri],
        {'seed':seed,'family_metadata':metadata,'training_family_exclusion':True,'paired_models_same_chunk_rows':True,
         'paired_training_identity_receipts':[sha(TRAIN/n/'complete.json') for n in names]})


def run():
    out=Path(os.environ['TRANSFER_OUT']);tick=time.monotonic();intent=read(H/'evaluation-panels-intent-v1.json');write(out/'intent.json',intent)
    records=monet(out)+openalex(out)
    for name,chunks,seed in [
        ('jina-fineweb','fineweb-edu-sample-10BT-chunked-500',202610181503),
        ('jina-pile','pile-uncopyrighted-chunked-500',202610181504),
        ('minilm-wikipedia','wikipedia-en-chunked-120',202610181505)]:
        records.extend(text_one(out,name,'/data/chunks/'+chunks+'/train',seed))
    records.extend(paired_text(out))
    write(out/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,
        'panels':[{'name':r['name'],'receipt_sha256':sha(out/r['name']/'complete.json')} for r in records],
        'queries_per_panel':NQUERY,'references_per_panel':NREF,'quality_computed':False,
        'scope':'Prospectively selected heldout IDs/families for newcommonfits; existing finaltestroles remainclosed.'})


if __name__=='__main__':run()
