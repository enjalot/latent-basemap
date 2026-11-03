"""Complete missing local fractional budgets; reuse all original fits/global scores."""
from .common import *
from .jobs import enqueue,spec
import inspect
import sys
import time
import numpy as np

REG=ROOT/'registrations/scale-sharing-profile-v2.json'
OUT=ROOT/'reports/scale-sharing-screen-v2.json'


def register():
    from . import scale_screen as original
    from experiments.benchmark_20261019 import metrics,truth
    old=read(original.REG)
    config={**old,'experiment_id':'BDS-P1-B-sharing-profile-v2','created_utc':now(),
        'source':bind(__file__),'original_source':bind(original.__file__),'original_registration':bind(original.REG),
        'repair':'Original local score call omitted explicit scaled_fractions and returned3 budgets, causing report comparison to the retained6-budget teacher to fail. Recompute only local score records with all6 budgets; preserve every fit, global score, roster, objective, gate and bootstrap method.',
        'truth_source':bind(truth.__file__),'metric_source':bind(metrics.__file__),
        'reused_scores':{a:bind(ROOT/'scores/p1b-v1'/a/'summary.json') for a in original.ARMS},
        'forecast':dict(gpu_hours=0,per_arm_cpu_wall_seconds=180,threads=2,total_hard_cpu_core_hours=(5*180+300)*3/3600,storage_gib=.05)}
    immutable(REG,config)
    sources=[__file__,original.__file__,metrics.__file__,truth.__file__,Path(__file__).with_name('common.py')]
    for arm in original.ARMS:
        enqueue(spec('p1b-local-profile-'+arm+'-v2',MODULE+'.scale_profile_repair',['score',arm],threads=2,memory=4,seconds=180,disk=.01,
            outputs=[ROOT/'scores/p1b-v2'/arm/'summary.json'],card='P1',experiment=config['experiment_id'],registration=REG,sources=sources))
    enqueue(spec('p1b-report-v2',MODULE+'.scale_profile_repair',['report'],threads=2,memory=4,seconds=300,disk=.02,
        outputs=[OUT],card='P1',experiment=config['experiment_id'],registration=REG,sources=sources),
        dependencies=[dict(path=str(ROOT/'scores/p1b-v2'/a/'summary.json'),status='complete') for a in original.ARMS])


def score(arm):
    from experiments.benchmark_20261019 import metrics,truth
    from threadpoolctl import threadpool_limits
    started=time.monotonic();r=read(REG)
    for name in ['source','original_source','truth_source','metric_source']:checked(r[name])
    old=read(checked(r['reused_scores'][arm]));f=read(checked(old['fit']))
    v=read(checked(r['parent_contract']));pilot=read(checked(v['pilot']));prep=read(checked(pilot['registration']))
    raw=np.load(checked(prep['gathered_vectors']),mmap_mode='r');positions=np.load(checked(f['context_positions']))
    teacher=read(checked(r['teacher']));held={a['index']:a for a in teacher['records'] if a['view']==2}
    local={};folder=ROOT/'scores/p1b-v2'/arm
    with threadpool_limits(limits=2):
        for step,levels in old['local'].items():
            local[step]={}
            for level,binding in levels.items():
                records=read(checked(binding));cm=np.load(checked(f['context_maps'][step][level]));updated=[]
                for record in records:
                    with np.load(checked(held[record['index']]['arrays'])) as a:
                        rows=a['rows'];ids=a['ids'];selected=a['query_fitted_positions']
                        ri=ids[1:];qi=np.r_[ri[selected],ids[0]]
                        x=np.asarray(raw[rows],np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True)
                        tr=truth.build_truth(np.vstack((x[1:][selected],x[0])),x[1:],qi,ri,'cosine')
                        np.testing.assert_array_equal(tr['cutoff'],a['source_cutoff'])
                        coords=cm[np.searchsorted(positions,rows)];qm=np.vstack((coords[1:][selected],coords[0]))
                        score=metrics.score_exact(qm,coords[1:],qi,ri,tr,scaled_fractions=(.0001,.001,.01))
                        np.testing.assert_array_equal(score['recall'][:16,:3].mean(0),record['fitted_recall'])
                        np.testing.assert_array_equal(score['recall'][16,:3],record['anchor_recall'])
                        updated.append({**record,'fitted_recall':score['recall'][:16].mean(0).tolist(),
                            'anchor_recall':score['recall'][16].tolist(),
                            'actual_budget_fitted':score['actual_budget'][0].tolist(),'actual_budget_anchor':score['actual_budget'][16].tolist()})
                path=folder/step/level/'local-contexts.json';write(path,updated);local[step][level]=bind(path)
    immutable(folder/'summary.json',{**old,'registration':bind(REG),'reused_global_score':r['reused_scores'][arm],
        'local':local,'profile_repair_elapsed_seconds':time.monotonic()-started,'completed_utc':now()})


def report():
    from . import scale_screen as original
    r=read(REG);checked(r['original_source']);checked(r['source'])
    source=inspect.getsource(original.report).replace("'scores/p1b-v1'","'scores/p1b-v2'")
    namespace=dict(original.__dict__);namespace.update(REG=REG,OUT=OUT)
    exec(compile(source,str(Path(__file__))+'::qualified_report_copy','exec'),namespace)
    namespace['report']()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
