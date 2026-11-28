"""Canonical-input CPU request timing without corpus access or quality scoring."""
from pathlib import Path
import io,subprocess,sys,time,os
import numpy as np
import torch
from .io import read,write,checked,bind
from .packaging import CoarseMap


def cpu_request_profile(root,roster,spec):
    root=Path(root);ds=spec['dataset'];package=checked(spec['package'])
    assert torch.get_num_threads()==1 and os.getpriority(os.PRIO_PROCESS,0)==19
    affinity=sorted(os.sched_getaffinity(0));assert len(affinity)<=8
    cpu_model=next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),'unknown')
    q=np.load(checked(roster['data'][ds]['query_pack']))['vectors']
    positions=np.asarray(spec['calibration_positions'],np.int64)
    assert np.array_equal(positions,np.arange(5632,5696))
    x=q[positions];mapping=CoarseMap(package,'cpu',spec['routing'])
    for _ in range(spec['warmup_passes']):mapping.place(x[:1]);mapping.place(x)
    times={'singleton':[],'batch64':[]}
    for _ in range(spec['measured_passes']):
        tick=time.monotonic()
        for i in range(64):mapping.place(x[i:i+1])
        times['singleton'].append((time.monotonic()-tick)/64)
        tick=time.monotonic();mapping.place(x)
        times['batch64'].append((time.monotonic()-tick)/64)
    expected=mapping.place(x)
    buffer=io.BytesIO();np.savez(buffer,x=x)
    child=subprocess.run([sys.executable,'-m','basemap.coarse.packaging',str(package),'cpu',spec['routing']],
                         input=buffer.getvalue(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True)
    cold=__import__('json').loads(child.stdout)
    assert np.array_equal(np.asarray(cold['coordinates'],np.float32),expected)
    errors=[];exact=True
    for order in [np.arange(64),np.arange(63,-1,-1),np.array([1,0,1])]+[np.array([i]) for i in range(64)]:
        actual=mapping.place(x[order]);errors.append(float(np.max(np.abs(actual.astype(np.float64)-expected[order]))))
        exact=exact and np.array_equal(actual,expected[order])
        assert np.allclose(actual,expected[order],atol=1e-5,rtol=1e-6)
    cold.pop('coordinates')
    write(root/'serving-cpu'/ds/spec['arm']/'summary.json',dict(
        status='pass',dataset=ds,arm=spec['arm'],package=bind(package),package_bytes=package.stat().st_size,
        canonical_input_bytes_per_point=3072,inference_batch=mapping.batch,
        timings={k:dict(passes_seconds=v,median_seconds=float(np.median(v))) for k,v in times.items()},
        cold=cold,calibration_positions=positions.tolist(),max_abs_same_backend_replay_error=max(errors),
        environment=dict(cpu_model=cpu_model,torch_threads=torch.get_num_threads(),nice=os.getpriority(os.PRIO_PROCESS,0),affinity=affinity),
        fresh_process_same_backend_replay_exact=True,exact_order_and_singleton_replay=exact,
        replay_tolerance=dict(atol=1e-5,rtol=1e-6),spec=spec,
        scope='Single-thread CPU, nice19, fixed padded256 inference, canonical inputs; fresh process permits only the package under /data or /data2. Three warmups and five passes over64 calibration rows. Timing includes input/frame handling but excludes encoder/PCA/runtime. No CPU quality rescore, cross-backend equality claim, confidence interval or causal speed comparison.'))
