"""Training-prefix-only M2 CPU book construction cost measurement."""
from pathlib import Path
import hashlib
import struct
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_m2_books_v1 import statistics,assign,means,carry,fit_book,route
from .owner_r4_assets_v1 import save_array


def run(spec,out):
    data=read(spec['source_result'])['result'];parents=read(spec['parents_result'])['result']
    n=4096
    h=np.load(checked(parents['features']['train']['g16']),allow_pickle=False)[:n]
    y=np.load(checked(parents['features']['train']['f0_2']),allow_pickle=False)[:n]
    ids=np.load(checked(data['roles']['train']['ids']),allow_pickle=False)[:n]
    hashes=np.array([np.void(hashlib.sha256(b'M2-R2-book-panel-v1\0'+struct.pack('<Q',int(i))).digest()) for i in ids],dtype='V32')
    compile_started=time.monotonic();mh,vh,my,vy,rms=statistics(h[:32],y[:32]);test=np.zeros((16,16),np.float32);cc,dd,mm=assign(h[:32].astype(np.float64),test,True);means(h[:32].astype(np.float64),cc);carry(h[:32].astype(np.float64),test,cc);compile_seconds=time.monotonic()-compile_started
    # Pilot normalization/book state is disposable and never a full-A1M producer.
    mh,vh,my,vy,rms=statistics(h,y);denom=np.maximum(np.sqrt(vh),1e-6*max(1.,np.sqrt(rms)))
    residual=((h.astype(np.float64)-mh)/denom).astype(np.float32).astype(np.float64)
    book,history=fit_book(residual,ids,hashes,'pilot/RQ/0',passes=4)
    # Independent scalar accumulation and the registered inter-stage witness.
    actual,_,_=assign(residual[:32],book)
    expected=[]
    for row in residual[:32]:
        values=[]
        for center in book:
            total=0.
            for j in range(16):
                delta=float(row[j])-float(center[j]);square=delta*delta;total=total+square
            values.append(total)
        expected.append(min(range(16),key=lambda c:values[c]))
    witness=np.zeros((1,16),np.float32);witness[0,0]=1
    witness_books=np.zeros((3,16,16),np.float32);witness_books[0,1,0]=3*2**-26;witness_books[1,1,0]=2-2**-23
    witness_codes=route(witness,witness_books,'shared')[0].tolist()
    if not np.array_equal(actual,expected) or witness_codes!=[[1,1,0]]:
        raise ValueError('Ordered router arithmetic qualification failed')
    steady=max(v['seconds'] for v in history['passes'])
    started=time.monotonic();assign(residual,book,True);route_seconds=time.monotonic()-started
    # Five aggregate full-population book stages: RQ3 plus URT2; only 20
    # passes each, with >=1.25 variable headroom and explicit other work.
    lloyd_forecast=1.5*steady*1000000/n*100
    routing_forecast=1.5*route_seconds/n*(2005120*6)
    forecast=compile_seconds+lloyd_forecast+routing_forecast+300
    return dict(training_rows=n,book=save_array(out/'retained/pilot-book.npy',book),history=history,qualification=dict(ordered_scalar_assignment=True,carried_residual_witness=witness_codes),compile_seconds=compile_seconds,measured_max_pass_seconds=steady,measured_route_seconds=route_seconds,full_cpu_book_forecast_seconds=forecast,parts=dict(lloyd=lloyd_forecast,routing=routing_forecast,other_fixed_and_hash_registry_rho=300),scope='Cost-only prefix and disposable normalization/books. No dev quality, no production fit, no shortened scientific book horizon. Pilot outputs never substituted for full books.')


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);guard=threadpool_limits(1);started=time.monotonic()
    try:
        result=run(spec,out);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
