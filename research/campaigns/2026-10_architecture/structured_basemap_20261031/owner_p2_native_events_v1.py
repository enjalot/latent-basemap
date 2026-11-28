"""Bounded byte-parity and cost test of exact P2 event implementation."""
from pathlib import Path
import json
import subprocess
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    begun=time.monotonic()
    try:
        np,torch,guard=environment(spec)
        from .p2_events_v3 import RootLaw as Original
        from .p2_events_v4 import RootLaw as Native
        from .p2_events_v2 import RootStream
        library=out/'retained/p2_sha_events_v1.so'
        command=['cc','-O3','-shared','-fPIC','-fno-fast-math','-ffp-contract=off',str(checked(spec['sources']['p2_sha_events_v1'])),'-o',str(library),'-lcrypto']
        built=subprocess.run(command,capture_output=True,text=True,check=True)
        write(out/'retained/build.json',dict(command=command,stdout=built.stdout,stderr=built.stderr,library=bind(library),source=spec['sources']['p2_sha_events_v1']))
        source=read(checked(spec['graph_result']))['result']
        arrays={k:np.load(checked(v),allow_pickle=False) for k,v in source['arrays'].items() if k!='role_order'}
        args=(arrays['ids'],arrays['a'],arrays['b'],arrays['weights'])
        old=Original(*args,identity=source['identity']);new=Native(*args,identity=source['identity'],native_library=library)
        if old.bindings!=new.bindings or old.bindings!=source['law_bindings']:raise AssertionError('Source law bytes changed')
        left_stream,right_stream=RootStream(old),RootStream(new);records=[]
        def equal(a,b):
            if set(a)!=set(b):raise AssertionError('Event fields changed')
            for key in a:
                good=np.array_equal(a[key],b[key]) if isinstance(a[key],np.ndarray) else a[key]==b[key]
                if not good:raise AssertionError('Event field changed '+key)
        for update in range(16):
            first=time.monotonic();a=left_stream.next();left_stream.commit(a);middle=time.monotonic()
            b=right_stream.next();right_stream.commit(b);last=time.monotonic();equal(a,b)
            records.append(dict(update=update,event_sha256=a['event_sha256'],reference_seconds=middle-first,native_seconds=last-middle))
        for update in [40959,81919,163839,2**48,2**48+31,2**64-1]:
            equal(old.events(update),new.events(update))
        for key in ['successful_updates','positive_counts','edge_counts','negative_source_neighbor_count','uniform_word_attempts']:
            a,b=getattr(left_stream,key),getattr(right_stream,key)
            if not (np.array_equal(a,b) if isinstance(a,np.ndarray) else a==b):raise AssertionError('Committed counter differs '+key)
        if left_stream.tape_hash.hexdigest()!=right_stream.tape_hash.hexdigest():raise AssertionError('Accepted tape differs')
        # Tiny graph creates many rejected self pairs; CDF plateaus stay intact.
        ids=np.array([17,101,999],np.uint64);a=np.array([0,0,1],np.uint32);b=np.array([1,2,2],np.uint32)
        w=np.array([1.,np.nextafter(np.float32(0),np.float32(1)),1.],np.float32)
        small=Original(ids,a,b,w,identity={'fixture':'tiny'});fast=Native(ids,a,b,w,identity={'fixture':'tiny'},native_library=library)
        for update in [0,1,81919,2**48]:equal(small.events(update),fast.events(update))
        average=sum(v['native_seconds'] for v in records)/len(records);old_average=sum(v['reference_seconds'] for v in records)/len(records)
        write(out/'result.json',dict(status='complete',elapsed_seconds=time.monotonic()-begun,result=dict(
            library=bind(library),records=records,all_event_fields_bitwise=True,committed_exposure_and_tape_exact=True,
            extra_update_witnesses=[40959,81919,163839,2**48,2**48+31,2**64-1],tiny_self_rejection_fixture=True,
            mean_native_event_commit_seconds=average,mean_reference_event_commit_seconds=old_average,speedup=old_average/average,
            projected_serial_event_seconds={str(u):1.25*u*average for u in (81920,163840)},
            scope='Exact sampler implementation and cost only. Model/full-fit rate still unmeasured; no architecture or quality finding.')))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False));raise


if __name__=='__main__':main(sys.argv[1])
