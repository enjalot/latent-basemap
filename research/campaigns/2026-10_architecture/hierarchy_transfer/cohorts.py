"""Outcome-blind source and training-threshold geometry cohorts for heldout queries."""
import os
from pathlib import Path
import time
import numpy as np
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from common import H,OA,PRIOR,guard,now,read,write,sha


def text_metadata(name,spec,rows):
    shards=spec['shards'];ends=np.cumsum([x['shape'][0] for x in shards]);starts=np.r_[0,ends[:-1]]
    group=np.searchsorted(ends,rows,side='right');values=[None]*len(rows);bindings=[]
    if 'fineweb' in name:root=Path('/data/chunks/fineweb-edu-sample-10BT-chunked-500/train')
    elif 'pile' in name:root=Path('/data/chunks/pile-uncopyrighted-chunked-500/train')
    else:root=Path('/data/chunks/wikipedia-en-chunked-120/train')
    for k in np.unique(group):
        guard();path=root/(Path(shards[k]['path']).stem+'.parquet');f=pq.ParquetFile(path)
        fields=[x for x in ['meta','score','dump','chunk_token_count'] if x in f.schema_arrow.names]
        select=np.flatnonzero(group==k);local=rows[select]-starts[k]
        table=f.read(columns=fields,use_threads=False).take(local)
        for target,value in zip(select,table.to_pylist()):values[target]=value
        bindings.append({'path':str(path),'bytes':path.stat().st_size,'mtime_ns':path.stat().st_mtime_ns,'rows':f.metadata.num_rows,'columns':fields})
    assert all(x is not None for x in values)
    result={}
    length=500 if 'jina' in name or 'qwen' in name else 120
    result['chunk_length']=['short' if x.get('chunk_token_count',length)<length/2 else 'long' for x in values]
    if 'fineweb' in name:
        result['crawl_dump']=[str(x.get('dump') or 'unknown') for x in values]
        result['education_score']=['unknown' if x.get('score') is None else ('below3' if float(x['score'])<3 else 'atleast3') for x in values]
    if 'pile' in name:result['source']=[str((x.get('meta') or {}).get('pile_set_name','unknown')) for x in values]
    return result,bindings


def run():
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);intent=read(H/'cohort-intent-v1.json');write(out/'intent.json',intent);records=[]
    for name in intent['panels']:
        guard();folder=out/name;folder.mkdir();roles=H/'evaluation-panels-v1'/name;training=H/'training-panels-v1'/name
        rr=read(roles/'complete.json');rows=np.load(roles/'query-rows.u32.npy');tr=read(training/'complete.json');labels={};bindings=[]
        if name.startswith('monet'):
            source=np.load(roles/'query-source.u8.npy');names=read(PRIOR/'monet-identity-metadata-v1/summary.json')['source_names']
            labels['source']=[names[int(x)] for x in source];bindings.append({'path':str(roles/'query-source.u8.npy'),'sha256':sha(roles/'query-source.u8.npy')})
        elif name=='openalex':
            metadata=ds.dataset(OA/'candidate-pool/metadata',format='parquet')
            table=metadata.to_table(columns=['store_row','field','year','type'],filter=ds.field('store_row').isin(rows.tolist()),use_threads=False)
            lookup={int(x['store_row']):x for x in table.to_pylist()};assert len(lookup)==len(rows)
            ordered=[lookup[int(x)] for x in rows]
            labels['field']=[str(x.get('field') or 'unknown') for x in ordered]
            labels['type']=[str(x.get('type') or 'unknown') for x in ordered]
            labels['decade']=[str((int(x['year'])//10)*10)+'s' if x.get('year') else 'unknown' for x in ordered]
            bindings.append({'metadata_directory':str(OA/'candidate-pool/metadata'),'selected_rows_sha256':sha(roles/'query-rows.u32.npy'),'matched_rows':len(lookup)})
        else:labels,bindings=text_metadata(name,tr['source'],rows)
        search=H/'source-search-v1'/name;sr=read(search/'complete.json');assert sr['role_receipt_sha256']==sha(roles/'complete.json')
        cos=np.load(search/'support-cosine.f64.npy')[-len(rows):];nn=np.load(search/'nearest-support.i32.npy')[-len(rows):]
        distances=np.sqrt(np.maximum(0,2-2*cos));valid=(distances[:,0]>1e-7)&(distances[:,29]>distances[:,0]+1e-9)
        lid=np.full(len(rows),np.nan);lid[valid]=28/np.sum(np.log(distances[valid,29,None]/distances[valid,:29]),axis=1)
        profile=read(H/'profiles-v1'/name/'complete.json');radius15median=profile['distance_quantiles_k15'][3];lidmedian=profile['local_dimension_bias_corrected_MLE']['30']['quantiles'][3]
        trainnn=np.load(H/'profiles-v1'/name/'neighbors.i32.npy')[:,:15];degree=np.bincount(trainnn.ravel(),minlength=65536)
        hubmean=degree[nn[:,:15]].mean(1)
        labels['support_density']=['dense' if x<=radius15median else 'sparse' for x in distances[:,14]]
        labels['local_dimension']=['degenerate' if not np.isfinite(x) else ('low' if x<=lidmedian else 'high') for x in lid]
        labels['neighbor_hubness']=['low' if x<=15 else 'high' for x in hubmean]
        np.save(folder/'query-radius15.f64.npy',distances[:,14]);np.save(folder/'query-lid30.f64.npy',lid);np.save(folder/'query-neighbor-indegree.f64.npy',hubmean)
        assert all(len(x)==len(rows) for x in labels.values());write(folder/'labels.json',labels)
        counts={axis:{str(v):int(np.sum(np.asarray(items)==v)) for v in np.unique(items)} for axis,items in labels.items()}
        r={'status':'complete','utc':now(),'name':name,'queries':len(rows),'counts':counts,
            'training_thresholds':{'radius15median':radius15median,'lid30median':lidmedian,'mean_indegree_threshold':15},
            'source_metadata_bindings':bindings,'role_receipt_sha256':sha(roles/'complete.json'),
            'profile_receipt_sha256':sha(H/'profiles-v1'/name/'complete.json'),'source_search_receipt_sha256':sha(search/'complete.json'),
            'files':{p.name:sha(p) for p in folder.iterdir() if p.suffix in ['.npy','.json']},
            'map_outcomes_read':False,'scope':'Metadata and source-only descriptors; subgroupsize>=40 for registeredretentionmeans, smallercohorts remainreported.'}
        write(folder/'complete.json',r);records.append(r);print({'completed':name,'cohort_axes':list(labels)},flush=True)
    write(out/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,'panels':records,'map_outcomes_read':False})


if __name__=='__main__':run()
