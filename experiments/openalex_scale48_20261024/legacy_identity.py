"""Resolve legacy artifact labels without weakening actual stable-row identity."""
from .common import *
from experiments.benchmark_20261019.truth import array_sha256
import numpy as np


def query_identity(summary, current_ids):
    ids = np.asarray(current_ids, np.int64)
    identity = summary['identity']
    canonical = array_sha256(ids)
    # These are computed by the numerical rank and truth producers, whereas
    # query_identity is a caller-supplied artifact label in the old CLI.
    assert identity['map_rank_identity']['query_ids_sha256'] == canonical
    assert identity['truth_identity']['query_ids_sha256'] == canonical
    assert summary['comparison_identity']['query_ids_sha256'] == canonical
    source = summary['source_role_identity']['query']
    assert source['role'] == 'dev_queries' and source['rows'] == len(ids)
    path = Path(source['ids_path'])
    assert sha(path) == source['ids_sha256'] == identity['input_sha256'][str(path)]
    stored = np.load(path, allow_pickle=False)
    assert stored.dtype.kind in 'iu' and stored.shape == ids.shape
    np.testing.assert_array_equal(np.asarray(stored, np.int64), ids)
    choices = dict(dtype_shape_int64_array_sha256=canonical,
        numpy_file_sha256=source['ids_sha256'],
        raw_ordered_int64_bytes_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
        raw_ordered_stored_dtype_bytes_sha256=hashlib.sha256(stored.tobytes()).hexdigest())
    matches = [name for name, digest in choices.items() if digest == identity['query_identity']]
    assert matches, 'Unrecognized legacy caller-supplied identity label'
    return dict(legacy_label=identity['query_identity'], matching_encodings=matches,
        canonical_ordered_int64_identity=canonical, original_query_id_file=bind(path),
        stored_dtype=str(stored.dtype), rows=len(ids),
        row_values_match_current_role=True, numerical_rank_truth_comparison_identities_match=True,
        explanation='Historical CLI query_identity is an opaque caller argument. Its observed encoding is verified separately; numerical map-rank, source-truth, comparison, input file hashes and actual ordered values all identify the same current dev rows.')


def qualify():
    catalog=read(ROOT/'registrations/public-baseline-heldout-catalog-v1.json')
    md=read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']
    keys=['minilm-wikipedia-en-524288-N2','minilm-wikipedia-en-524288-U2-n60',
          'openalex-denseon-524288-U2-n60','openalex-denseon-524288-U2-d']
    records=[]
    for key in keys:
        c=next(c for c in catalog['conditions'] if c['key']==key)
        assert bind(c['score']['path'])==c['score']
        s=read(c['score']['path']);ids=np.asarray(np.load(md[c['dataset']]['query_ids']['path']),np.int64)
        proof=query_identity(s,ids)
        for changed in [ids[::-1],ids+1]:
            try:query_identity(s,changed)
            except AssertionError:pass
            else:raise AssertionError('Changed ordered query identities were accepted')
        unknown=read(c['score']['path']);unknown['identity']['query_identity']='unknown'
        try:query_identity(unknown,ids)
        except AssertionError:pass
        else:raise AssertionError('Unrecognized label accepted')
        records.append(dict(key=key,summary=c['score'],proof=proof))
    p=ROOT/'reports/legacy-query-identity-qualification-v2.json'
    immutable(p,dict(status='passed',records=records,changed_ids_or_order_rejected=True,
        unknown_labels_rejected=True,source=bind(Path(__file__)),
        correction='The initial catalog validator incorrectly assumed all caller-supplied labels used the typed-array hash. Three labels instead use twoNumpy-file hashes andone raw-byte hash. Scoring rows and arrays are unchanged.',completed_utc=now()))
    print('LEGACY IDENTITY QUALIFIED',[(r['key'],r['proof']['matching_encodings']) for r in records],flush=True)


if __name__=='__main__':qualify()
