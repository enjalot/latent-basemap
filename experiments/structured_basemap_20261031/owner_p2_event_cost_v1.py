"""Measure P2's original full event generation/commit path beside GPU fitting."""
from pathlib import Path
import sys
import time
import traceback
from .durable_common import checked, read, write


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    begun=time.monotonic()
    try:
        np,torch,guard=environment(spec)
        from .p2_events_v3 import RootLaw,qualify_domain
        from .p2_events_v2 import RootStream
        source=read(checked(spec['graph_result']))['result']
        arrays={k:np.load(checked(v),allow_pickle=False) for k,v in source['arrays'].items() if k!='role_order'}
        law=RootLaw(arrays['ids'],arrays['a'],arrays['b'],arrays['weights'],identity=source['identity'])
        if law.bindings!=source['law_bindings']:raise ValueError('Original source law changed')
        fixture=qualify_domain();stream=RootStream(law);records=[]
        for update in range(16):
            before=time.monotonic();pack=stream.next();generated=time.monotonic();raw=stream.commit(pack);committed=time.monotonic()
            records.append(dict(update=update,event_seconds=generated-before,commit_seconds=committed-generated,
                complete_seconds=committed-before,event_sha256=raw.hex(),negative_source_neighbors=pack['negative_source_neighbor_count'],
                uniform_word_attempts=pack['uniform_word_attempts']))
        average=sum(v['complete_seconds'] for v in records)/len(records)
        result=dict(records=records,mean_complete_event_commit_seconds=average,
            projected_serial_event_seconds={str(u):1.25*u*average for u in (81920,163840)},
            finite_cdf_fixture=fixture,scope='Original source-event computation only. No model or quality outcome. GPU fit measurements remain required; engineering speed is not family quality.')
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-begun))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False));raise


if __name__=='__main__':main(sys.argv[1])
