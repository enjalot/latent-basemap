"""Frozen original4M neural baseline on the registered fresh primary role."""
from .common import *
from .jobs import enqueue,spec
from . import fresh_primary,fresh_source_lookup,dose_fit
import numpy as np
import sys
import time

REG=ROOT/'registrations/fresh-primary-coarse-neural-v1.json'
OUT=ROOT/'placements/fresh-primary/coarse_neural/receipt.json'


def load(b):return np.load(checked(b),mmap_mode='r')


def register():
    primary=read(fresh_primary.REG);p=read(checked(primary['references']['partition']))
    teacher=read(checked(p['original_teacher']));coarse=read(checked(teacher['coarse_training']))
    fp=coarse['corrected_parent'];fit=read(checked(fp));original=RANK/'specs/oa-4000000-N2-common-v3.json'
    assert fit['binding']['train_rows']==4000000 and fit['status']=='complete'
    immutable(REG,dict(status='registered',source=bind(__file__),primary_contract=bind(fresh_primary.REG),
        source_inputs_registration=bind(fresh_source_lookup.REG),fit=fp,original_spec=bind(original),
        training_core=bind(REPO/'basemap/pumap/parametric_umap/core.py'),normalization_core=bind(dose_fit.__file__),
        model=dict(path=fit['model_path'],sha256=fit['model_sha256']),
        references=dict(coordinates={k:fit['inference_roles']['projection']['coordinates'][k] for k in ['path','sha256']},
            ids=bind(fit['inference_roles']['projection']['ids_path']),selection='first4000000',count=4000000),
        qualification='Fixed8192-row padded forward batches must exactly replay every historical development coordinate and first8192 saved projection coordinates before fresh inference. Fresh single/reversed requests use the same padding and must replay bitwise.',
        scope='Plain original neural forward coordinates, before hierarchy placement. Same primary queries and4M reference identities.',registered_utc=now()))
    enqueue(spec('fresh-primary-coarse-neural-v1',MODULE+'.fresh_coarse',['run'],threads=4,memory=10,
        seconds=600,gpu=True,disk=.01,outputs=[OUT]),dependencies=[{**bind(REG),'status':'registered'},
            dict(path=str(fresh_source_lookup.OUT),status='complete')])


def run():
    from experiments.openalex_windows_20261024.prepare import setup
    from experiments.openalex_scale48_20261024.public_source import Source
    start=time.monotonic();reg=read(REG)
    assert reg['source']==bind(__file__) and reg['normalization_core']==bind(dose_fit.__file__)
    checked(reg['training_core']);checked(reg['primary_contract']);checked(reg['source_inputs_registration'])
    original=read(checked(reg['original_spec']));vendor=Path(original['umap_vendor_site'])
    assert dose_fit.directory_sha(vendor)==original['umap_vendor_site_sha256'];sys.path.insert(0,str(vendor))
    torch=setup()
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    tick=time.monotonic();model=ParametricUMAP.load(str(checked(reg['model'])),device='cuda');model.model.eval()
    fit=read(checked(reg['fit']));assert dose_fit.model_state_sha(model.model)==fit['trained_state_sha256']
    torch.cuda.synchronize();model_load=time.monotonic()-tick
    def forward(x):
        assert 0<len(x)<=8192
        padded=np.asarray(x[np.minimum(np.arange(8192),len(x)-1)],np.float32)
        with torch.inference_mode():value=model.model(torch.from_numpy(padded).cuda()).float().cpu().numpy()
        return value[:len(x)].copy()
    source=Source('openalex-denseon');old=fit['inference_roles']['dev_queries']['coordinates']
    np.testing.assert_array_equal(forward(source.vectors('dev_queries',normalize=True)),np.load(old['path']))
    refs=load(reg['references']['coordinates'])
    np.testing.assert_array_equal(forward(source.vectors('proj_8m',np.arange(8192),normalize=True)),refs[:8192])
    p=read(checked(read(checked(reg['primary_contract']))['references']['partition']))
    np.testing.assert_array_equal(load(reg['references']['ids'])[:4000000],load(p['ids'])[:4000000])
    source.close();inputs=read(fresh_source_lookup.OUT)
    assert inputs['status']=='complete' and inputs['registration']==reg['source_inputs_registration']
    q=load(inputs['arrays']['query_normalized']);tick=time.monotonic();value=forward(q)
    batch_time=time.monotonic()-tick;timings=[]
    for rows in [np.array([0]),np.array([2048]),np.array([4095]),np.array([4095,2048,0])]:
        tick=time.monotonic();observed=forward(q[rows]);elapsed=time.monotonic()-tick
        np.testing.assert_array_equal(observed,value[rows]);timings.append(dict(rows=rows.tolist(),seconds=elapsed))
    OUT.parent.mkdir(parents=True,exist_ok=True);path=OUT.parent/'coordinates.f32.npy';assert not path.exists();np.save(path,value)
    immutable(OUT,dict(status='complete',registration=bind(REG),primary_contract=reg['primary_contract'],
        fit=reg['fit'],source_inputs=bind(fresh_source_lookup.OUT),coordinates=bind(path),references=reg['references'],
        full_development_coordinate_replay=True,first8192_reference_coordinate_replay=True,
        independent_request_replay=True,model_load_seconds=model_load,forward_batch_seconds=batch_time,
        warm_forward_requests=timings,source_read_cost_included=False,evaluation_truth_opened=False,reserve_opened=False,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Fresh coarse neural baseline frozen',flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
