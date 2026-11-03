"""Predeclared contiguous-stream cost diagnostic for the unresolved full MONET map."""
from .common import *
from . import capacity_full_corpus as parent, capacity_dimension, density
from .jobs import spec, enqueue
from experiments.universality_capacity_20261028 import sources
import numpy as np
import sys, time

REG=ROOT/'registrations/capacity-full-monet-stream-timing-v1.json'
OUT=ROOT/'capacity-full-corpus/monet/stream-timing-v1.json'
ENROLLED=ROOT/'audits/capacity-full-monet-stream-timing-enrollment-v1.json'
EXPERIMENT='UC-B2-U6-full-MONET-stream-cost-v1'


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    for b in r['inputs'].values():checked(b)
    return r


def run():
    start=time.monotonic();r=registry()
    import torch
    from threadpoolctl import threadpool_limits
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True)
    fit=read(checked(r['inputs']['fit']));model=fit['inference_models']['650874']
    m=ParametricUMAP.load(str(checked({k:model[k] for k in ('path','sha256')})),device='cpu');m.model.eval()
    partial=read(checked(r['inputs']['partial_projection']))
    q=np.load(checked(read(checked(partial['evaluation']))['queries']))
    expected=np.load(checked(partial['queries']))
    source=sources.Source('monet');role=source.role('reference_serving');n=len(role)
    assert n==r['reference_rows'];order=np.argsort(role.rows,kind='stable')
    observations=[]
    with threadpool_limits(limits=8):
        assert np.array_equal(density.forward(m,q['vectors'][:64]),expected[:64])
        assert np.array_equal(density.forward(m,q['vectors'][:64][::-1].copy())[::-1],expected[:64])
        for begin,end in r['segments']:
            load_s=infer_s=0.;source_digest=hashlib.sha256();coordinate_digest=hashlib.sha256();rows=0
            for a in range(begin,end,20000):
                ix=order[a:min(a+20000,end)];tick=time.monotonic();x=role[ix];load_s+=time.monotonic()-tick
                tick=time.monotonic();z=density.forward(m,x);infer_s+=time.monotonic()-tick
                assert z.shape==(len(ix),3) and np.isfinite(z).all()
                source_digest.update(ix.tobytes());source_digest.update(x.tobytes());coordinate_digest.update(z.tobytes());rows+=len(ix)
            observations.append(dict(sorted_stream_begin=begin,sorted_stream_end=end,rows=rows,source_read_seconds=load_s,
                inference_seconds=infer_s,source_stream_sha256=source_digest.hexdigest(),coordinate_sha256=coordinate_digest.hexdigest()))
            write(OUT.with_name('stream-timing-live.json'),dict(status='running',completed_segments=len(observations),observations=observations,updated_utc=now()))
    old=read(checked(r['inputs']['small3d_projection']))
    source_est=max(old['source_read_seconds'],max(v['source_read_seconds']/v['rows']*n for v in observations))
    infer_est=max(v['inference_seconds']/v['rows']*n for v in observations)
    predicted=2*(source_est+infer_est)+600
    immutable(OUT,dict(status='complete',registration=bind(REG),observations=observations,
        predicted_projection_seconds=predicted,unchanged_projection_bound_seconds=21600,
        projection_cost_disposition='admitted_under_new_cost_hypothesis' if predicted<=21600 else 'resource_limited',
        source_read_estimate_seconds=source_est,inference_estimate_seconds=infer_est,
        formula=r['forecast_formula'],canonical_calibration_forward_reverse_exact=True,
        model=model,reference_rows=n,source_pca_verified_rows=source.verified_rows,
        scope='Cost diagnostic only, no quality targets or ranking. Fixed early/middle/late stream segments, worst observed per-row timings and old full source-IO lower floor. Shared host/cache observations; not a latency guarantee or causal speedup estimate. A new full execution needs a separate complete resource/deadline admission.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    source.close()


def register():
    from .scheduler_v3 import admission_lock,campaign_disk_used
    from .operational import contract
    import shutil
    p=parent.registry();ds='monet';n=parent.COUNTS[ds]['serving'];size=1000000
    starts=[0,((n//2-size//2)//20000)*20000,((n-size)//20000)*20000]
    inputs=dict(fit=bind(SECONDARY/'fits'/parent.name(ds)/'fit.json'),
        partial_projection=bind(SECONDARY/'capacity-density'/ds/'complete.json'),
        small3d_projection=p['inherited'][ds]['small3d_projection'],
        original_cost_gate=bind(parent.folder(ds)/'projection-cost.json'),
        unstarted_closure=bind(parent.folder(ds)/'unstarted-cost-closure-v1.json'))
    assert read(checked(inputs['original_cost_gate']))['status']=='resource_limited'
    paths=list(dict.fromkeys([str(__file__),*[b['path'] for b in p['sources']]]))
    draft=dict(id='39-capacity-full-monet-stream-timing',seconds=1200,threads=8,gpu=False)
    with admission_lock(ROOT):
        bounds=capacity_dimension.forecast([draft]);actual=campaign_disk_used(ROOT)/GIB
        assert actual+.21<6
        assert shutil.disk_usage('/data').free/GIB-.01>=60 and shutil.disk_usage('/data2').free/GIB>=60
        assert shutil.disk_usage('/').free/GIB>=20
        assert datetime.now(timezone.utc).timestamp()+1220<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        immutable(REG,dict(status='registered',experiment_id=EXPERIMENT,created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'),parent=bind(parent.REG),inputs=inputs,sources=[bind(p) for p in paths],
            hypothesis='Extrapolating a sparse4M clean prefix overstates the contiguous full-serving read/inference path. Prospectively sampling three large sorted-stream segments can test this cost explanation without changing the map or scientific gates.',
            reference_rows=n,segments=[[a,a+size] for a in starts],segment_selection='First1M, centered1M and last1M rounded down to the original20k chunk boundary; all chosen by stream position, never timing or quality.',
            forecast_formula='2*(max(old measured full source IO, maximum segment source seconds/row * full rows) + maximum segment inference seconds/row * full rows)+600',
            controls='Original canonicalCPU-FP32 fixed4096 padded inference,8threads,source/PCA,20k chunks and sorted serving-row order. Calibration coordinates and reverse request must match retained CPU projection exactly. Only elapsed times and checksums retained; no embeddings or new full coordinates.',
            decision='One1200s diagnostic. Original21600s projection bound and original failed cost gate stay immutable. Failure or a forecast above21600s remains unresolved. Passing permits review of a distinct full-execution identity with all downstream CPU,storage,deadline reservations; does not automatically launch it.',
            roles='Existing serving-role rows used only for timing. No target/quality values, confirmation outcome, new data or fit/draw replication.',
            forecast=dict(**bounds,new_retained_gib_bound=.01,actual_storage_gib=actual,closeout_storage_reserve_gib=.2),
            stage=draft))
        j=spec(draft['id'],MODULE+'.capacity_full_timing',['run'],threads=8,memory=24,seconds=1200,disk=.01,
            outputs=[OUT],card='U6',experiment=EXPERIMENT,registration=REG,sources=paths)
        j['research_phase']='larger_followup'
        enqueue(j,[dict(path=str(ENROLLED),status='complete')])
        immutable(ENROLLED,dict(status='complete',registration=bind(REG),jobs=[draft['id']],forecast=bounds,created_utc=now()))
    print(json.dumps(read(REG)['forecast'],indent=2))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
