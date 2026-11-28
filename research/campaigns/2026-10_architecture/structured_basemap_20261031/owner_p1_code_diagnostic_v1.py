"""R1 fixed unseen own-code diagnostic on exact inherited code projections."""
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_r4_profiles_v1 import unbundle
from .owner_r4_truth_v1 import bundle
from .architecture_truth_v1 import ordered_distances


def evaluate(spec,out):
    scoring=read(checked(spec['scoring']));reuse=read(checked(spec['reuse_registration']))
    events_record=read(checked(spec['events_result']))['result'];events=unbundle(events_record['events'])
    if events['scoring']!=spec['scoring'] or events['diagnostic']!=scoring['code_diagnostics']:
        raise ValueError('Original frozen event/diagnostic identity differs')
    cached_record=read(checked(spec['code_cache_result']));cached=cached_record['result']
    source=read(checked(spec['source_cache_result']))['result']
    if cached['code_result']!=reuse['code_result']:raise ValueError('Different exact code projection producer')
    if events['source_cache']!=spec['source_cache_result']:
        raise ValueError('Source-only diagnostic event identity differs')
    qi=np.load(checked(source['roles']['dev']['ids']),allow_pickle=False)[:512]
    ri=np.load(checked(source['roles']['reference_clean']['ids']),allow_pickle=False)
    if not np.array_equal(qi,events['query_ids']) or not np.array_equal(ri[events['target_rows']],events['target_ids']):
        raise ValueError('Frozen diagnostic role positions differ')
    legal=events['negative_rows'][:,0]>=0
    if not np.array_equal(ri[events['negative_rows'][legal]],events['negative_ids'][legal]):
        raise ValueError('Frozen negative role positions differ')
    # This exact code/cache association was checked by the reviewed reuse
    # registration and remains an explicit dependency, not a selected seed.
    code=read(checked(reuse['code_result']))['result']
    for update in (40960,81920):
        if code['exports'][f'learned32-u{update}.pt']!=reuse['code_exports'][str(update)]:
            raise ValueError('Different inherited own-code state')
    records={}
    for update in (40960,81920):
        name=f'learned32-u{update}';q=np.load(checked(cached['coordinates']['dev'][name]),mmap_mode='r',allow_pickle=False)
        r=np.load(checked(cached['coordinates']['reference_clean'][name]),mmap_mode='r',allow_pickle=False)
        values=np.full((512,4),np.nan,np.float64)
        try:
            for row in range(512):
                if not legal[row]:continue
                start,end=events['target_offsets'][row:row+2]
                positive_rows=events['target_rows'][start:end];negative_rows=events['negative_rows'][row]
                positive=ordered_distances(np.array(q[row:row+1],copy=True),np.array(r[positive_rows],copy=True))[0]
                negative=ordered_distances(np.array(q[row:row+1],copy=True),np.array(r[negative_rows],copy=True))[0]
                weights=events['target_unit_weights'][start:end]
                rank_error=((negative[None,:]<positive[:,None]).astype(np.float64)+.5*(negative[None,:]==positive[:,None])).mean(axis=1)
                logits=np.concatenate((-positive[:,None],np.broadcast_to(-negative,(len(positive),16))),axis=1)
                maximum=logits.max(axis=1)
                softmax=maximum+np.log(np.exp(logits-maximum[:,None]).sum(axis=1))+positive
                values[row]=[np.sum(weights*positive),negative.mean(),np.sum(weights*rank_error),np.sum(weights*softmax)]
            if not np.isfinite(values[legal]).all():raise FloatingPointError('Nonfinite defined own-code statistic')
            result=dict(query_ids=qi,query_families=events['query_families'],values=values,defined=legal,
                endpoints=scoring['code_diagnostics']['unseen']['endpoints'],update=update,
                source_events=events_record['events'],query_map=cached['coordinates']['dev'][name],
                reference_map=cached['coordinates']['reference_clean'][name],model=reuse['code_exports'][str(update)],
                scope='Small fixed unseen query/pair diagnostic, original unit source-target weights and16negative occurrences; no hidden full-reference retrieval or fresh confirmation.')
            path=out/'retained'/f'u{update}.json';write(path,bundle(path.with_suffix('.npz'),result))
            records[str(update)]=dict(profile=bind(path),defined_count=int(legal.sum()),means=values[legal].mean(axis=0).tolist() if legal.all() else None)
        finally:q._mmap.close();r._mmap.close()
    return dict(states=records,source_events=events_record['events'],scientific=spec['scientific'],scoring=spec['scoring'],
        paired_uncertainty='One original four-endpoint full-minus-half block with R1 shared unseen_first512 draws; still pending.',
        fitted_diagnostic='Original fitted first-pack loss/anchor penalties/spectrum remains a separate computation.',
        interpretation='Mechanism diagnostic on an already exposed shared fit. No architecture or promotion claim before independent review.')


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    begun=time.monotonic();guard=threadpool_limits(1)
    try:
        result=evaluate(spec,out)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-begun))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-begun,scientific_rejection=False));raise


if __name__=='__main__':main(sys.argv[1])
