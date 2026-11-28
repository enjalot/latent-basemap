"""Map registered shared text families into Jina multilingual's local key space.

Metadata-only: scans only the first 5M EN FineWeb/RPJ/Pile chunk_text and
source-family columns; never reads vector payloads, sealed query vectors, or
scores. Also searches exact source-text SHA256 values for the R0171 heldout
query reserve so any matches become local protected row/family selectors.
"""
from __future__ import annotations
import argparse, hashlib, json, mmap, os, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq


def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()


def v16(raw: bytes) -> np.void:
    return np.void(hashlib.blake2b(raw,digest_size=16).digest())


def ns_v16(namespace: str, value: object) -> np.void:
    return v16((namespace+':'+str(value)).encode('utf-8'))


def verify_hash(path: Path, expected: str) -> None:
    got=sha(path)
    if got != expected: raise ValueError(f'input SHA mismatch: {path}: {got} != {expected}')


def run(args) -> dict:
    root=Path('/data2/latent-basemap-research/benchmark-20261019')
    jm=root/'datasets/jina-multilingual/identity'
    union=root/'datasets/minilm-mix/identity/shared-text-protected-family-keys-v2.v16.npy'
    union_receipt=root/'datasets/minilm-mix/identity/shared-text-protection-union-v2-receipt.json'
    union_correction=root/'datasets/minilm-mix/identity/shared-text-protection-union-v2-correction-v2.json'
    source_receipt=jm/'family-identity-receipt-v3.json'
    family_path=jm/'family-keys.v16.v3.npy'
    text_path=jm/'family-keys.text.v16.npy'
    query_hash_path=Path('/data/latent-basemap/runs/round-0171/queue/artifacts/heldout-query-reserve/source-text-sha256.v32.npy')
    query_reserve_path=query_hash_path.parent/'query-reserve.json'
    query_rows_path=query_hash_path.parent/'canonical-query-rows.i64.npy'
    r0165_path=Path('/data/latent-basemap/runs/round-0165/queue-correction-1/artifacts/prompted-english-8m-frozen-prefix/frozen-prefix-population.json')
    r0187_path=Path('/data/latent-basemap/runs/round-0187/queue/artifacts/nested-population-summary.json')
    for p,expected in [(union,sha(union)),(union_receipt,sha(union_receipt)),(union_correction,sha(union_correction)),
                       (source_receipt,sha(source_receipt)),(family_path,sha(family_path)),(text_path,sha(text_path)),
                       (query_hash_path,'95b19b6d8cbbee507f8cda9346a0f968f3f4d418bed1970dcb2fbe65625cda89'),
                       (query_reserve_path,'1c9d149b6831595f4c36db91a46d3015a3984d3a864e276cb4cb877cd5bcdfd2'),
                       (query_rows_path,'1a365593cc4360620719fcd0d8d69d97d6579aec72d83066f9581717a925dee2'),
                       (r0165_path,sha(r0165_path)),(r0187_path,sha(r0187_path))]: verify_hash(p,expected)
    union_keys=np.load(union,mmap_mode='r',allow_pickle=False)
    if union_keys.dtype != np.dtype('V16'): raise ValueError('shared family union must be V16')
    union_set=set(map(bytes,union_keys))
    query_hashes=np.load(query_hash_path,mmap_mode='r',allow_pickle=False)
    if query_hashes.dtype != np.dtype('V32'): raise ValueError('R0171 text hashes must be V32')
    query_set=set(map(bytes,query_hashes))
    source=json.loads(source_receipt.read_text())
    fam=np.load(family_path,mmap_mode='r',allow_pickle=False)
    texts=np.load(text_path,mmap_mode='r',allow_pickle=False)
    if fam.shape!=(30_000_000,) or texts.shape!=fam.shape: raise ValueError('identity arrays do not align to the registered 30M source rows')
    # Collect full-source local namespace family keys, protected query rows,
    # and exact-text identities for all verified matches.
    union_local=set(); query_family=set(); query_text=set(); query_rows=[]
    block_records=[]; witnesses=[]; text_hits={}
    started=time.monotonic()
    for block in source['blocks'][:3]:
        name=block['block']; start=int(block['global_start']); stop=int(block['global_stop'])
        if name not in ('en-fineweb-edu','en-redpajama','en-pile'): raise ValueError(f'unexpected English block {name}')
        family_field=block['family_field']
        offset=0; rows_scanned=0; union_matches=0; query_matches=0
        per_files=[]
        for spec in block['parquet_sources']:
            take=int(spec['rows_used'])
            if not take: continue
            path=Path(spec['path']); before=path.stat()
            if (before.st_size,before.st_ino,before.st_mtime_ns)!=(spec['bytes'],spec['inode'],spec['mtime_ns']):
                raise ValueError(f'parquet file changed since identity receipt: {path}')
            pf=pq.ParquetFile(path)
            metadata_sha=hashlib.sha256(json.dumps(pf.metadata.to_dict(),sort_keys=True,separators=(',',':'),default=str).encode()).hexdigest()
            if metadata_sha != spec['metadata_sha256']: raise ValueError(f'parquet metadata changed: {path}')
            columns=['chunk_text']+([family_field] if name!='en-pile' else [])
            local=0; file_union=0; file_query=0
            for batch in pf.iter_batches(columns=columns,batch_size=8192):
                texts_col=batch.column(0).to_pylist()
                fam_col=batch.column(1).to_pylist() if name!='en-pile' else None
                if local+len(texts_col)>take: texts_col=texts_col[:take-local]; fam_col=None if fam_col is None else fam_col[:take-local]
                for i,text in enumerate(texts_col):
                    gr=start+offset+local+i
                    if text is None: raise ValueError(f'null chunk_text at {path}:{local+i}')
                    raw=text.encode('utf-8')
                    if name!='en-pile':
                        val=fam_col[i]
                        if val is None or not str(val): raise ValueError(f'null family value at {path}:{local+i}')
                        raw_key=v16(str(val).encode('utf-8'))
                        if bytes(raw_key) in union_set:
                            # Translate raw canonical key into the extractor's exact namespace encoding.
                            local_key=ns_v16(name,str(val))
                            if bytes(local_key)!=bytes(fam[gr]): raise ValueError(f'local family key mismatch at {name}:{gr}')
                            union_local.add(bytes(local_key)); union_matches+=1; file_union+=1
                            if len(witnesses)<8:
                                witnesses.append({'block':name,'source_row':gr,'raw_key_hex':bytes(raw_key).hex(),'namespaced_key_hex':bytes(local_key).hex(),'matches_sidecar':bytes(fam[gr])==bytes(local_key),'raw_differs_from_namespaced':bytes(raw_key)!=bytes(local_key)})
                    digest=hashlib.sha256(raw).digest()
                    if digest in query_set:
                        query_rows.append(gr); query_family.add(bytes(fam[gr])); query_text.add(bytes(texts[gr]))
                        query_matches+=1; file_query+=1
                        text_hits[digest.hex()]=text_hits.get(digest.hex(),0)+1
                local+=len(texts_col)
                if local>=take: break
            if local!=take: raise ValueError(f'short parquet scan for {path}: {local}/{take}')
            after=path.stat()
            if (after.st_size,after.st_ino,after.st_mtime_ns)!=(before.st_size,before.st_ino,before.st_mtime_ns): raise ValueError(f'parquet changed during scan: {path}')
            rows_scanned+=local; offset+=take
            per_files.append({'path':str(path),'rows_scanned':local,'bytes':before.st_size,'mtime_ns':before.st_mtime_ns,'inode':before.st_ino,'metadata_sha256':metadata_sha,'family_field':family_field,'shared_family_matches':file_union,'r0171_exact_text_matches':file_query})
        if offset!=stop-start: raise ValueError(f'block row count mismatch {name}: {offset}/{stop-start}')
        block_records.append({'block':name,'global_start':start,'global_stop':stop,'rows_scanned':rows_scanned,'shared_family_matches':union_matches,'r0171_exact_text_matches':query_matches,'files':per_files})
    # Fix witness origin and join test for namespaced ids vs raw hashes.
    if not witnesses or not all(w['matches_sidecar'] and w['raw_differs_from_namespaced'] for w in witnesses):
        raise ValueError('failed to prove canonical-to-namespaced mapping witnesses')
    n_queries=len(query_set); unique_query_rows=sorted(set(query_rows))
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    def save(name,arr,dtype):
        path=out/name; vals=np.asarray(sorted(arr),dtype=dtype)
        with path.open('wb') as f: np.save(f,vals,allow_pickle=False)
        return {'path':str(path),'dtype':str(vals.dtype),'rows':len(vals),'sha256':sha(path),'bytes':path.stat().st_size}
    outputs={
      'shared_local_family_keys':save('shared-prior-family-keys.local-v16.npy',union_local,'V16'),
      'r0171_protected_source_rows':save('r0171-protected-source-rows.u64.npy',unique_query_rows,'<u8'),
      'r0171_protected_family_keys':save('r0171-protected-family-keys.local-v16.npy',query_family,'V16'),
      'r0171_protected_exact_text_keys':save('r0171-protected-text-keys.local-v16.npy',query_text,'V16'),
    }
    r0165=json.loads(r0165_path.read_text());r0187=json.loads(r0187_path.read_text());reserve=json.loads(query_reserve_path.read_text())
    receipt={
      'schema':'benchmark-jina-multilingual-shared-protection-bridge-v1','status':'verified_with_historical_mapping_coverage',
      'dataset_id':'jina-multilingual','source_identity_receipt':{'path':str(source_receipt),'sha256':sha(source_receipt)},
      'source_family_sidecar':{'path':str(family_path),'sha256':sha(family_path),'encoding':'BLAKE2b-128 over namespace + ":" + exact str(value)'},
      'shared_union':{'path':str(union),'sha256':sha(union),'receipt_path':str(union_receipt),'receipt_sha256':sha(union_receipt),'coverage_correction_path':str(union_correction),'coverage_correction_sha256':sha(union_correction),'verified_bridges':['FineWeb raw URL -> en-fineweb-edu:<URL> namespaced key','RedPajama raw doc_id -> en-redpajama:<doc_id> namespaced key'],'pile_bridge_status':'unverified_conservative_candidates; not consumed by this translator'},
      'historical_r0165_r0187':{'r0165_training_population':{'path':str(r0165_path),'sha256':sha(r0165_path),'retained_training_rows':r0165['retained_rows'],'policy':'training support only; not excluded solely for prior training use'},'r0187_nested_populations':{'path':str(r0187_path),'sha256':sha(r0187_path),'policy':'quarter/half populations are training subsets; not excluded solely for prior training use'},'r0171_heldout_query_reserve':{'reserve_path':str(query_reserve_path),'reserve_sha256':sha(query_reserve_path),'source_text_hash_path':str(query_hash_path),'source_text_hash_sha256':sha(query_hash_path),'selector_path':str(query_rows_path),'selector_sha256':sha(query_rows_path),'query_reserve_rows':int(reserve['selected_rows']),'current_exact_text_match_occurrences':len(query_rows),'current_unique_protected_rows':len(unique_query_rows),'current_english_blocks_scanned':True,'source_text_hash_comparison':'SHA256 of exact UTF-8 chunk_text bytes; no query embedding array read'}},
      'blocks':block_records,'mapping_witnesses':witnesses,'outputs':outputs,
      'checks':{'source_metadata_read_only':True,'source_vector_values_opened':False,'sealed_role_vectors_opened':False,'query_embeddings_opened':False,'outcomes_read':False,'inference_or_scoring_performed':False},
      'limitations':['Only registered first 5M rows of the three English blocks were scanned; no cross-language raw text source mapping is claimed.','Pile source-family cross-chunker equivalence remains unverified and is not used as a verified bridge.','R0171 exact source-text matches bind only byte-identical current chunk_text; a zero match count does not establish that source documents are absent under different chunking.'],
      'runtime_seconds':time.monotonic()-started,
    }
    receipt_path=out/'bridge-receipt.json';receipt_path.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    receipt['receipt_path']=str(receipt_path);receipt['receipt_sha256']=sha(receipt_path)
    return receipt


def main():
    p=argparse.ArgumentParser();p.add_argument('--output-dir',required=True);args=p.parse_args()
    print(json.dumps(run(args),indent=2,sort_keys=True))
if __name__=='__main__':main()
