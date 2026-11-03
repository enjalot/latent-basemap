"""Separate fitted surrogate progress, source fidelity and bound saturation."""
from .common import *
from .jobs import enqueue,spec
import sys
import time
import numpy as np

REG=ROOT/'registrations/scale-failure-diagnostic-v1.json'
OUT=ROOT/'reports/scale-failure-diagnostic-v1.json'


def register():
    from . import scale_models as models
    from experiments.benchmark_20261019 import metrics,truth
    immutable(REG,dict(status='registered',experiment_id='BDS-P1-B-failure-diagnostic-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),source=bind(__file__),models=bind(models.__file__),
        result=bind(ROOT/'reports/scale-sharing-screen-v2.json'),original=bind(ROOT/'registrations/scale-sharing-screen-v1.json'),
        hypothesis='Relational fit can improve its trained surrogate while degrading original-space recovery; external failure may also involve limited support/generalization and output saturation.',
        design='Final shared and static models only: score all original256 fit-view0 contexts at their matching learned level, with16 fitted queries and31/255 references. Every fitted reference is in supervised support. Compare normalized pair Huber versus parent and original-space B15 versus parent/teacher. Read saved full-reference output deltas for saturation, without recomputing external quality.',
        qualification='CPU evaluation of residual MLP only. Compare its coordinates on intersecting held-view2 IDs to saved GPU projections; require max abs<=1e-4. Original utility scores/gates stay unchanged.',
        uncertainty='128 context anchors per size;95% descriptive paired context intervals on this selected training roster. No claim that surrogate improvement identifies a unique causal failure.',
        distinguishing='Lower training Huber with worse training source recovery supports surrogate mismatch. Good trained-context recovery but poor unseen-context recovery supports a generalization limitation. Bound saturation is evidence of a constraint, not proof that widening it helps.',
        stopping='One CPU saved-model diagnostic, no optimization or parameter sweep. Maximum240s,4threads,0GPU,0.05GiB.',truth_source=bind(truth.__file__),metric_source=bind(metrics.__file__)))
    enqueue(spec('scale-failure-diagnostic-v1',MODULE+'.scale_failure_diagnostic',['run'],threads=4,memory=6,
        seconds=240,disk=.05,outputs=[OUT],card='P1',experiment='BDS-P1-B-failure-diagnostic-v1',registration=REG,
        sources=[__file__,models.__file__,metrics.__file__,truth.__file__,Path(__file__).with_name('common.py')],category='screen_diagnostic'))


def run():
    import torch
    from scipy.spatial.distance import pdist
    from threadpoolctl import threadpool_limits
    from . import scale_models as models
    from experiments.benchmark_20261019 import metrics,truth
    started=time.monotonic();r=read(REG)
    for key in ['source','models','truth_source','metric_source']:checked(r[key])
    original=read(checked(r['original']));p=read(checked(original['substrate']));t=read(checked(original['teacher']))
    contexts=[a for a in t['records'] if a['role']=='fit' and a['view']==0]
    rows=np.load(checked(p['artifacts']['parent_positions']));x=np.load(checked(p['artifacts']['unit_features']))
    standard=np.load(checked(p['artifacts']['standard_features']));parent=np.load(checked(p['artifacts']['parent_coordinates']))
    control=read(checked(original['parent_projection']));global_parent=np.load(checked(control['maps']['parent']['ref_heldout']))
    torch.set_num_threads(4);results={};summaries={}
    with threadpool_limits(limits=4):
        for arm in ['shared','static']:
            f=read(ROOT/'fits'/('p1b-'+arm+'-v1')/'fit.json');model=models.ResidualLevels(arm,p['bound'])
            model.load_state_dict(torch.load(checked(f['checkpoints']['16384']),map_location='cpu',weights_only=False)['model']);model.eval()
            records=[];saturation={};parity={}
            heldrows=np.load(checked(f['context_positions']))
            for level,size in [(1,256),(2,32)]:
                prediction=parent+models.forward_fixed(model,standard,level)
                common,ix,iy=np.intersect1d(rows,heldrows,return_indices=True)
                saved=np.load(checked(f['context_maps']['16384'][str(level)]));error=float(np.max(np.abs(prediction[ix]-saved[iy])))
                assert error<=1e-4;parity[str(level)]=dict(shared_rows=len(common),max_cpu_gpu_error=error)
                ref=np.load(checked(f['maps']['16384'][str(level)]['ref_heldout']));delta=(ref-global_parent)/p['bound']
                saturation[str(level)]=dict(component_fraction_abs_above_095=float(np.mean(np.abs(delta)>.95)),
                    row_fraction_any_axis_above_095=float(np.mean(np.any(np.abs(delta)>.95,axis=1))))
                for record in [a for a in contexts if a['size']==size]:
                    with np.load(checked(record['arrays'])) as a:
                        parentrows=a['rows'][1:];where=np.searchsorted(rows,parentrows);assert np.array_equal(rows[where],parentrows)
                        ri=a['ids'][1:];selected=a['query_fitted_positions'];qi=ri[selected]
                        z=prediction[where];b=parent[where];original_x=x[where]
                        tr=truth.build_truth(original_x[selected],original_x,qi,ri,'cosine')
                        score=metrics.score_exact(z[selected],z,qi,ri,tr,scaled_fractions=(.0001,.001,.01))
                        target=pdist(a['teacher_reference_coordinates'].astype(np.float64))/p['training_scales']['teacher'][str(size)]
                        errors={}
                        for name,coords in [('student',z),('parent',b)]:
                            err=np.abs(pdist(coords.astype(np.float64))/p['training_scales']['parent'][str(size)]-target)
                            errors[name]=float(np.where(err<=.1,.5*err**2,.1*(err-.05)).mean())
                        records.append(dict(anchor=record['anchor'],size=size,normalized_huber=errors,
                            student_recall=score['recall'].mean(0).tolist(),parent_recall=a['parent.recall'][:16].mean(0).tolist(),
                            teacher_recall=a['teacher.recall'][:16].mean(0).tolist()))
            results[arm]=dict(context_records=records,parity=parity,global_saturation=saturation)
            for size in [32,256]:
                v=[a for a in records if a['size']==size];rng=np.random.default_rng(2026102776)
                ix=rng.integers(len(v),size=(10000,len(v)))
                error=np.array([[a['normalized_huber'][name] for a in v] for name in ['student','parent']])
                reduction=1-error[0,ix].mean(1)/error[1,ix].mean(1)
                delta=np.array([a['student_recall'][0]-a['parent_recall'][0] for a in v])
                summaries[f'{arm}-{size}']=dict(contexts=len(v),parent_huber=float(error[1].mean()),student_huber=float(error[0].mean()),
                    relative_huber_reduction=float(1-error[0].mean()/error[1].mean()),relative_huber_reduction_ci95=np.quantile(reduction,[.025,.975]).tolist(),
                    student_B15=float(np.mean([a['student_recall'][0] for a in v])),
                    parent_B15=float(np.mean([a['parent_recall'][0] for a in v])),teacher_B15=float(np.mean([a['teacher_recall'][0] for a in v])),
                    B15_delta=float(delta.mean()),B15_delta_ci95=np.quantile(delta[ix].mean(1),[.025,.975]).tolist())
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),arms=results,summary=summaries,
        decisions=dict(validity='All supervised context IDs retained; checked CPU/GPU parity and original source truth.',
            mechanism='Fitted surrogate, fitted source recovery, unseen behavior and saturation remain distinct observations.',
            utility='Original sharing/parent utility decisions unchanged.',promotion='not_assessed'),elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
