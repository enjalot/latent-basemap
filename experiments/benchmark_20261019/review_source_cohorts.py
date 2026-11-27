"""Replay source metadata cohort joins independently of the extraction helpers."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from .review_development_reports import ROOT, sha, bound, load_json

PATHS = {
    'openalex-denseon':'cohorts-rowwise-v1',
    'jina-multilingual':'cohorts-rowwise-v3-axes-v1',
    'jina-fineweb-en':'cohorts-rowwise-v2',
    'minilm-wikipedia-en':'cohorts-rowwise-partial-v1',
    'monet-clip':'cohorts-rowwise-v2-source-index-corrected-v1',
    'monet-dino-full':'cohorts-paired-v3',
    'monet-dino-pca768':'cohorts-paired-v3',
}


def read_array(item):
    return np.load(bound(item['path'],item['sha256']),mmap_mode='r',allow_pickle=False)


def review(output):
    results=[]; paired={}; oa=None
    for dataset,directory in PATHS.items():
        path=ROOT/f'datasets/{dataset}/{directory}/cohort-receipt.json'
        receipt=json.loads(path.read_text()); mb=receipt['role_manifest']; manifest=load_json(mb['path'],mb['sha256'])
        assert receipt['status']=='complete' and receipt['dataset_id']==dataset==manifest['dataset_id']
        assert mb['manifest_id']==manifest['manifest_id'] and receipt['minimum_queries']==30
        assert all(receipt['checks'][k] is False for k in ('embedding_values_opened','model_outputs_opened','scores_or_outcomes_opened'))
        role_data={}; dimensions=0
        for role,record in receipt['roles'].items():
            assert role in ('dev_queries','test_queries')
            rp=Path(manifest['role_arrays'][role]);ip=Path(manifest['role_id_arrays'][role]);base=Path(mb['path']).parent
            rp=rp if rp.is_absolute() else base/rp;ip=ip if ip.is_absolute() else base/ip
            assert record['ordered_source_rows']=={'path':str(rp.resolve()),'sha256':manifest['role_array_sha256'][role]}
            assert record['ordered_stable_ids']=={'path':str(ip.resolve()),'sha256':manifest['role_id_sha256'][role]}
            rows=read_array(record['ordered_source_rows']);ids=read_array(record['ordered_stable_ids'])
            assert rows.shape==ids.shape==(4096,)
            outputs={}
            for axis,dim in record['dimensions'].items():
                labels=read_array(dim['labels']);assert labels.shape==(4096,)
                counts={str(k):int(v) for k,v in zip(*np.unique(labels,return_counts=True))}
                assert dim['raw_counts']==counts and dim['minimum_queries']==30
                assert dim['unsupported_below_minimum']==sorted(k for k,v in counts.items() if v<30)
                assert '__ineligible_lt30__' not in counts
                if dataset!='openalex-denseon':
                    meta=dim['source_metadata']
                    for source in meta.get('source_evidence',[]):bound(source['path'],source['sha256'])
                    if meta['kind']=='constant':
                        assert np.all(labels==meta['label'])
                        assert meta['label']==({'jina-fineweb-en':'fineweb-edu-en','minilm-wikipedia-en':'wikipedia-en'}[dataset])
                    else:
                        assert meta['kind']=='label_array';raw=read_array(meta['label_array'])
                        expected=np.asarray([meta['label_values'][str(int(raw[int(row)]))] for row in rows])
                        assert np.array_equal(labels,expected)
                        if dataset=='jina-multilingual':
                            source=next(x for x in meta['source_evidence'] if x['path'].endswith('/identity/vector-sources.json'))
                            blocks=load_json(source['path'],source['sha256'])['blocks']; ends=np.cumsum([b['rows'] for b in blocks])
                            assert np.array_equal(raw[rows],np.searchsorted(ends,rows,side='right'))
                        if dataset=='monet-clip':
                            pool_source=next(x for x in meta['source_evidence'] if '/monet-pool-source-labels-v1/receipt.json' in x['path'])
                            pool=load_json(pool_source['path'],pool_source['sha256'])
                            full=read_array(pool['source_metadata']['full_source_labels']);positions=read_array(pool['source_metadata']['candidate_rows'])
                            assert np.array_equal(raw[rows],full[positions[rows]])
                outputs[axis]=np.asarray(labels)
                dimensions+=1
            role_data[role]=(np.asarray(rows),np.asarray(ids),outputs)
        assert set(role_data)=={'dev_queries','test_queries'}
        if dataset=='openalex-denseon':oa=(receipt,manifest,role_data)
        if dataset.startswith('monet-dino-'):paired[dataset]=role_data
        results.append({'dataset':dataset,'receipt':{'path':str(path),'sha256':sha(str(path))},'role_dimensions_verified':dimensions})

    receipt,manifest,roles=oa
    identity=manifest['source_store_identity'];cr=receipt['candidate_metadata_receipt']
    assert cr=={'path':identity['verification_receipt_path'],'sha256':identity['verification_receipt_sha256']}
    bound(cr['path'],cr['sha256'])
    source_rows=np.concatenate([roles[r][0] for r in ('dev_queries','test_queries')]); order=np.argsort(source_rows); sorted_rows=source_rows[order]
    assert len(np.unique(source_rows))==8192
    restored=[None]*8192
    for shard in receipt['source_metadata_shards']:
        path=bound(shard['path'],shard['metadata_sha256'])
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8191,columns=['store_row','field','year','type'],use_threads=False):
            current=np.asarray(batch.column(0)); ix=np.searchsorted(sorted_rows,current); safe=np.minimum(ix,len(sorted_rows)-1)
            selected=np.flatnonzero((ix<len(sorted_rows))&(sorted_rows[safe]==current))
            for j in selected:
                pos=int(order[ix[j]]);assert restored[pos] is None
                field,year,kind=[batch.column(c)[int(j)].as_py() for c in (1,2,3)]
                clean=lambda v:'__unknown__' if v is None or not str(v).strip() else str(v)
                y=int(year) if year is not None else 0
                restored[pos]={'field':clean(field),'work_type':clean(kind),'year_raw':str(y) if y>0 else '__unknown__',
                               'year_bin5':f'{y//5*5}-{y//5*5+4}' if y>0 else '__unknown__'}
    assert all(v is not None for v in restored)
    for index,role in enumerate(('dev_queries','test_queries')):
        for axis,labels in roles[role][2].items():assert np.array_equal(labels,[restored[index*4096+j][axis] for j in range(4096)])
    for role in ('dev_queries','test_queries'):
        full=paired['monet-dino-full'][role];pca=paired['monet-dino-pca768'][role]
        assert np.array_equal(full[0],pca[0]) and np.array_equal(full[1],pca[1])
        assert np.array_equal(full[2]['source_collection'],pca[2]['source_collection'])
    result={'schema':'manager-source-cohort-review-v1','status':'passed','receipts':results,
            'openalex_source_metadata_rows_rejoined':8192,'dino_paired_role_label_equality':True,
            'minilm_mix':'excluded until new v5 allocation and independent audit',
            'year_bin_policy':'five-year edges were an operational clarification after the initial freeze; no exact-edge preregistration claim',
            'embedding_values_or_model_outputs_or_scores_opened':False,
            'reviewer':{'path':__file__,'sha256':sha(__file__)}}
    with output.open('x') as f:json.dump(result,f,indent=2,sort_keys=True)
    print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);review(p.parse_args().output)
