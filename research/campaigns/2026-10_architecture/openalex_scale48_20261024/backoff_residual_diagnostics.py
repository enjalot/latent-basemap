"""Post-outcome diagnostic of the R50 prediction versus window-selection gap."""
from .common import *
from . import hierarchical_backoff_routing as experiment
from . import backoff_residual_core as core
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
import numpy as np
import sys
import time

QUAL=ROOT/'reports/backoff-residual-diagnostics-qualification-v1.json'
REG=ROOT/'registrations/backoff-residual-diagnostics-v1.json'
OUT=experiment.BASE/'support2m-ref1m/residual-diagnostics.json'
IDENTIFIER='r50-residual-prediction-diagnostics'


def validate():
    experiment.validate();q=read(QUAL)
    assert q['status']=='passed' and q['source']==bind(__file__) and q['core']==bind(core.__file__)
    for b in q['inputs']:assert bind(b['path'])==b


def qualify():
    experiment.validate();c,r=experiment.validated_case(*experiment.CASES[0]);p=read(c['predictive'])
    assert p['status']=='complete' and not read(experiment.BASE/'transfer-admitted.json')['transfer_admitted']
    checks=core.qualify()
    spec=dict(id=IDENTIFIER,argv=[PYTHON,'-m',MODULE+'.backoff_residual_diagnostics','run'],
        gpu=False,is_fit=False,seconds=600,threads=2,memory_gib=8,disk_gib=.03,expected_outputs=[str(OUT)],env={})
    validate_job(spec,read(ROOT/'campaign.json'))
    immutable(QUAL,dict(status='passed',source=bind(__file__),core=bind(core.__file__),checks=checks,job_spec=spec,
        inputs=[bind(v) for v in [experiment.MASTER,experiment.QUAL,c['registration'],c['routes'],c['scores'],c['predictive'],c['global_score'],experiment.BASE/'transfer-admitted.json']],
        source_prediction_and_routes_unchanged=True,no_new_routing_or_selection=True,completed_utc=now()))
    print('Residual diagnostic qualification:',checks,flush=True)


def admit():
    validate();q=read(QUAL)
    immutable(REG,dict(status='registered',source=bind(__file__),core=bind(core.__file__),qualification=bind(QUAL),
        timing='Registered after initial R50 retrieval and global prediction outcomes; before computing these decompositions. Descriptive follow-up only.',
        hypothesis='A global fine-cell prediction gain may be concentrated inside the mandatory owner, where it cannot improve selected-window eligibility.',
        fields=core.FIELDS,definition='Full expected categorical Brier decomposes into inside/outside coordinate contributions. Collapse every inside-owner cell into one category for an additional proper categorical score. Binary outside Brier uses two categories. Conditional outside losses normalize both distributions only when their outside masses are positive; report missingness, never impute zero loss. Outside coverage keeps raw global truth mass as well as a separately labeled conditional fraction.',
        identical_five_frozen_predictions=True,identical_five_frozen_loaded_unions=True,source_support_rows=2000000,
        reference_count=1000000,query_count=4096,primary_gate_changed=False,new_candidate_admitted=False,
        uncertainty=experiment.UNCERTAINTY,registered_utc=now()))
    s=q['job_spec'];job(IDENTIFIER,s['argv'],seconds=s['seconds'],threads=s['threads'],memory=s['memory_gib'],disk=s['disk_gib'],
        outputs=s['expected_outputs'],dependencies=[REG,QUAL,*[b['path'] for b in q['inputs']]],priority=39)
    assert read(ROOT/'specs'/(IDENTIFIER+'.job.json'))==s
    print('Residual prediction diagnostic queued.',flush=True)


def run():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);validate();r=read(REG);assert r['source']==bind(__file__) and r['qualification']==bind(QUAL)
    start=time.monotonic();cpu=time.process_time();c,reg=experiment.validated_case(*experiment.CASES[0]);_,fine=experiment.load_index(c,reg)
    original=read(c['predictive']);route=read(c['routes']);b=reg['inputs'];n=c['count']
    base=read(c['global_score']);assert base['identity']['fit']==b['parent_fit'];truth=base['identity']['truth']
    assert bind(truth['path'])==truth
    meta,ta=experiment.old._load_truth_panel(Path(truth['path']).parent)
    ids=experiment.inputs.array(b['ids']);ri,qi=ids[:n],ids[n:]
    offsets,tids,weights=experiment.metrics._validate_truth({**meta,**ta},qi,ri);assert len(qi)==4096
    order=np.argsort(ri,kind='stable');positions=order[np.searchsorted(ri[order],tids)];np.testing.assert_array_equal(ri[positions],tids)
    cells=fine['reference_cell'][positions];anchors=experiment.inputs.array(b['anchors']);training_owner=experiment.inputs.array(b['training_owner']);owners=experiment.inputs.array(b['owner'])
    arms=experiment.core.PREDICTION_ARMS
    loaded={arm:experiment.inputs.array(route['arms'][arm]['loaded_leaves']) for arm in arms}
    arrays={arm:np.empty((4096,len(core.FIELDS))) for arm in arms};witnesses={}
    def one(row):
        p,h,_=experiment.core.source_context(fine,anchors[row],training_owner,fine['cell_owner'],fine['populations'])
        hist=experiment.core.anchor_histograms(fine,anchors[row],training_owner,fine['cell_owner'],fine['populations'])
        predictions,_=experiment.core.distributions(fine,hist,fine['anchor_degrees'][anchors[row]],training_owner[anchors[row]],p,h)
        a,z=offsets[row:row+2]
        return {arm:core.metrics(pred,cells[a:z],weights[a:z],fine['cell_owner'],int(owners[n+row]),loaded[arm][row]) for arm,pred in predictions.items()}
    for row in range(4096):
        value=one(row)
        for arm in arms:arrays[arm][row]=value[arm]
        if row in [0,2048,4095]:witnesses[row]=value
    for row in [4095,2048,0]:
        for arm,value in one(row).items():np.testing.assert_array_equal(value,witnesses[row][arm])
    groups=experiment.inputs.array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])
    records=[]
    for arm,value in arrays.items():
        old=experiment.inputs.array(original['arrays'][arm])
        np.testing.assert_allclose(value[:,0],old[:,0],rtol=0,atol=3e-14)
        np.testing.assert_allclose(value[:,8],old[:,4],rtol=0,atol=3e-14)
        np.testing.assert_allclose(value[:,1]+value[:,2],value[:,0],rtol=0,atol=2e-15)
        np.testing.assert_allclose(value[:,7],arrays[arms[0]][:,7],rtol=0,atol=2e-15)
        records.append(dict(arm=arm,means={k:float(np.mean(v[np.isfinite(v)])) if np.isfinite(v).any() else None for k,v in zip(core.FIELDS,value.T)},
            eligible_queries={k:int(np.isfinite(v).sum()) for k,v in zip(core.FIELDS,value.T)},
            paired={control:experiment.family_summary(value-arrays[control],groups) for control in ['priced_fine075_replay','posterior_tau2_replay']}))
    saved=experiment.save_arrays(c['folder']/'residual-prediction',arrays)
    immutable(OUT,dict(status='complete',registration=bind(REG),qualification=bind(QUAL),source=bind(__file__),core=bind(core.__file__),
        parent_prediction=bind(c['predictive']),parent_routes=bind(c['routes']),truth=truth,fields=core.FIELDS,arrays=saved,records=records,
        all4096_original_Brier_and_outside_mass_replayed=True,independent_reconstruction_rows=[0,2048,4095],
        query_count=4096,no_selection_change=True,CPU_seconds=time.process_time()-cpu,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Residual diagnostics complete; original4096-query prediction losses replayed.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
