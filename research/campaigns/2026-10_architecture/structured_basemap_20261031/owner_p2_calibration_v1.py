"""Freeze P2's original reserved loss events and source-only negative strata."""
from pathlib import Path
import math
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    begun=time.monotonic();canonical=None
    try:
        np,torch,guard=environment(spec)
        from .p2_events_v4 import RootLaw
        scientific=read(checked(spec['scientific']));graph=read(checked(spec['graph_result']))['result']
        cache_record=read(checked(spec['source_cache_result']));cache=cache_record['result']
        if graph['identity']!=scientific['source_identity'] or read(checked(cache_record['scientific_registration']))['p1_source_identity']!=graph['identity']:
            raise ValueError('P2 source identities differ')
        arrays={key:np.load(checked(value),allow_pickle=False) for key,value in graph['arrays'].items()}
        native=read(checked(spec['native_events_result']))['result']
        if not native['all_event_fields_bitwise']:raise ValueError('Original event parity missing')
        law=RootLaw(arrays['ids'],arrays['a'],arrays['b'],arrays['weights'],identity=graph['identity'],native_library=checked(native['library']))
        if law.bindings!=graph['law_bindings']:raise ValueError('Original graph/event law differs')
        order=arrays['role_order'];ids=np.load(checked(cache['roles']['train_A_1000000']['ids']),allow_pickle=False)
        if not np.array_equal(ids[order],law.ids):raise ValueError('Stable-ID source permutation differs')
        canonical=np.load(checked(cache['canonical']['train_A_1000000']),mmap_mode='r',allow_pickle=False)
        records={};calibration_similarities=[];threshold=None
        for section,offset in [('calibration',0),('validation',16)]:
            packs=[]
            for index in range(16):
                update=2**48+offset+index;pack=law.events(update);similarity=np.empty(14746,np.float64)
                for start in range(0,14746,2048):
                    stop=min(start+2048,14746)
                    a=pack['a'][1638+start:1638+stop];b=pack['b'][1638+start:1638+stop]
                    left=np.array(canonical[order[a]],dtype=np.float64,copy=True)
                    right=np.array(canonical[order[b]],dtype=np.float64,copy=True)
                    dot=np.zeros(stop-start,np.float64)
                    for dimension in range(768):dot=dot+left[:,dimension]*right[:,dimension]
                    similarity[start:stop]=dot
                if not np.isfinite(similarity).all():raise ValueError('Nonfinite canonical source dot')
                if section=='calibration':calibration_similarities.append(similarity.copy())
                packs.append((update,pack,similarity))
            if section=='calibration':
                values=np.concatenate(calibration_similarities);position=math.ceil(.99*(len(values)-1))
                threshold=float(np.partition(values,position)[position])
                write(out/'retained/near-negative-threshold.json',dict(threshold=threshold,sorted_zero_based_index=position,
                    events=len(values),calibration_updates=[2**48,2**48+15],comparison='Strictly greater; ties are other negatives.',
                    arithmetic='Canonical FP32 unit source values promoted toFP64; dot accumulated in ascending768coordinate order; no post-normalization.',
                    frozen_before_validation_events=True,source_cache=spec['source_cache_result'],scientific=spec['scientific']))
            records[section]=[]
            for update,pack,similarity in packs:
                path=out/'retained'/f'{section}-{update}.npz'
                payload={key:value for key,value in pack.items() if isinstance(value,np.ndarray)}
                payload.update(negative_source_similarity=similarity,negative_near=similarity>threshold)
                np.savez_compressed(path,**payload)
                records[section].append(dict(update=update,events=bind(path),event_sha256=pack['event_sha256'],
                    uniform_word_attempts=pack['uniform_word_attempts'],negative_source_neighbor_count=pack['negative_source_neighbor_count'],
                    near_negatives=int((similarity>threshold).sum()),other_negatives=int((similarity<=threshold).sum())))
            del packs
        write(out/'result.json',dict(status='complete',elapsed_seconds=time.monotonic()-begun,result=dict(
            source=spec['graph_result'],source_cache=spec['source_cache_result'],threshold=bind(out/'retained/near-negative-threshold.json'),records=records,
            scope='Training-source-only reserved event identities and threshold; no candidate model, coordinate, scalar selection, development quality or confirmation outcome.')))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False));raise
    finally:
        if canonical is not None:canonical._mmap.close()


if __name__=='__main__':main(sys.argv[1])
