"""Separate propagation-target information from its prevalence and fitted map error."""
from .common import *
from .jobs import enqueue,spec
import sys
import time
import numpy as np

REG=ROOT/'registrations/propagation-fit-diagnostic-v1.json'
OUT=ROOT/'reports/propagation-fit-diagnostic-v1.json'
ARMS=['time1_both','average_both','distinct16_1']


def register():
    from . import code_learning_screen,scale_screen
    immutable(REG,dict(status='registered',experiment_id='BDS-P3-fit-diagnostic-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),
        source=bind(__file__),original=bind(ROOT/'registrations/propagation-student-screen-v1.json'),
        result=bind(ROOT/'reports/propagation-student-screen-v1.json'),uncertainty_source=bind(code_learning_screen.__file__),reduction=bind(scale_screen.__file__),
        hypothesis='Changing propagation time changes target prevalence as well as ordering. Distinguish learned pair specificity from moving toward a nearly constant affinity, without changing targets or refitting.',
        panel='All original fit-view0,fit-view2 andvalidation-view2 reference contexts at matching scale, excluding each inserted anchor.512 deterministic nonself pair draws per context using seed2026102737+context_index. Source graph excludes validation anchors but all context references are allowed graph rows.',
        measures='Bernoulli KL between frozen propagation affinity and native map-kernel probability for saved final student, parent, and constant training-mean affinity. The constant is an information diagnostic, not an embeddable2D map or deployment candidate. Target mean/range and map-target Spearman retained by context.',
        calibration='Constant probability is the exact mean of the original immutable sampled training targets for each arm/level. No held-context values choose it. Original time/temperature/normalization unchanged.',
        uncertainty='95% descriptive paired anchor-context intervals and relative KL reduction; one fit seed, training-graph references. No semantic validation or revised utility gate.',
        stopping='One CPU saved-coordinate diagnostic, no optimization/temperature sweep.300s,2threads,.03GiB; P3 initial diagnostic reserve.'))
    enqueue(spec('propagation-fit-diagnostic-v1',MODULE+'.propagation_fit_diagnostic',['run'],threads=2,memory=8,seconds=300,disk=.03,
        outputs=[OUT],card='P3',experiment='BDS-P3-fit-diagnostic-v1',registration=REG,category='screen_diagnostic',
        sources=[__file__,code_learning_screen.__file__,scale_screen.__file__,Path(__file__).with_name('common.py')]))


def affinity(signature,left,right):
    a=np.asarray(signature[left],np.float64);b=np.asarray(signature[right],np.float64)
    a/=np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12);b/=np.maximum(np.linalg.norm(b,axis=1,keepdims=True),1e-12)
    return np.exp(-(1-np.clip(np.sum(a*b,axis=1),-1,1))/.1)


def bernoulli_kl(p,q):
    q=np.clip(q,1e-12,1-1e-12)
    with np.errstate(divide='ignore',invalid='ignore'):
        return np.where(p>0,p*np.log(p/q),0)+np.where(p<1,(1-p)*np.log((1-p)/(1-q)),0)


def run():
    from scipy.stats import spearmanr
    from threadpoolctl import threadpool_limits
    from .code_learning_screen import interval
    from .scale_screen import relative_reduction
    started=time.monotonic();r=read(REG);checked(r['source']);original=read(checked(r['original']));prep=read(checked(original['preparation']))
    graph=read(checked(original['graph']));gpos=np.load(checked(graph['parent_positions']));prop=read(checked(original['propagation']))
    signature={v['time']:np.load(checked(v['signature']),mmap_mode='r') for v in prop['artifacts'] if v['seed']==2026102731}
    targets={int(k[1:]):np.load(checked(v),mmap_mode='r') for k,v in prep['artifacts'].items()}
    teacher=read(checked(original['teacher']));contexts=[a for a in teacher['records'] if a['view']==2 or (a['view']==0 and a['role']=='fit')]
    fits={a:read(ROOT/'fits'/f'propagation-student-{a}-v1'/'fit.json') for a in ARMS};positions=np.load(checked(fits[ARMS[0]]['context_positions']));parent=np.load(checked(fits[ARMS[0]]['context_parent']))
    records=[];constants={}
    for arm in ARMS:
        constants[arm]={}
        for level,offset in [(1,0),(2,1)]:
            constants[arm][str(level)]=float(targets[1][offset::2].mean(dtype=np.float64)) if arm=='time1_both' or (arm=='distinct16_1' and level==2) else float(targets[16][offset::2].mean(dtype=np.float64)) if arm=='distinct16_1' else float(np.mean([targets[t][offset::2].mean(dtype=np.float64) for t in [1,4,16]]))
    with threadpool_limits(limits=2):
        for level,size in [('1',256),('2',32)]:
            maps={a:np.load(checked(f['context_maps']['16384'][level])) for a,f in fits.items()}
            for context in [a for a in contexts if a['size']==size]:
                with np.load(checked(context['arrays'])) as a:rows=a['rows'][1:]
                gi=np.searchsorted(gpos,rows);assert np.array_equal(gpos[gi],rows);ci=np.searchsorted(positions,rows);assert np.array_equal(positions[ci],rows)
                rng=np.random.default_rng(2026102737+context['index']);left=rng.integers(len(rows),size=512);right=rng.integers(len(rows)-1,size=512);right+=right>=left
                probabilities={t:affinity(signature[t],gi[left],gi[right]) for t in [1,4,16]}
                def kernel(z):
                    d2=np.sum((z[ci[left]].astype(np.float64)-z[ci[right]])**2,axis=1)
                    return 1/(1+1.9328083975541204*np.maximum(d2,1e-12)**.7904949734010681)
                parentq=kernel(parent)
                for arm in ARMS:
                    target=probabilities[1] if arm=='time1_both' or (arm=='distinct16_1' and level=='2') else probabilities[16] if arm=='distinct16_1' else sum(probabilities.values())/3
                    q=kernel(maps[arm]);rho=float(spearmanr(target,q).statistic)
                    records.append(dict(arm=arm,level=level,role=context['role'],view=context['view'],anchor=context['anchor'],index=context['index'],
                        target_mean=float(target.mean()),target_quantiles=np.quantile(target,[0,.1,.5,.9,1]).tolist(),map_affinity_mean=float(q.mean()),
                        student_kl=float(bernoulli_kl(target,q).mean()),parent_kl=float(bernoulli_kl(target,parentq).mean()),
                        constant_kl=float(bernoulli_kl(target,constants[arm][level]).mean()),target_map_spearman=rho if np.isfinite(rho) else None))
    summaries={}
    for arm in ARMS:
        for level in ['1','2']:
            for role,view in [('fit',0),('fit',2),('validation',2)]:
                values=[v for v in records if v['arm']==arm and v['level']==level and v['role']==role and v['view']==view];anchors=np.array([v['anchor'] for v in values])
                student=np.array([v['student_kl'] for v in values]);parent=np.array([v['parent_kl'] for v in values]);constant=np.array([v['constant_kl'] for v in values])
                summaries[f'{arm}-level{level}-{role}-view{view}']=dict(contexts=len(values),student_kl=float(student.mean()),parent_kl=float(parent.mean()),constant_kl=float(constant.mean()),
                    relative_kl_reduction_vs_parent=relative_reduction(student,parent),student_minus_constant_kl=interval(student-constant,anchors),
                    target_mean=float(np.mean([v['target_mean'] for v in values])),map_affinity_mean=float(np.mean([v['map_affinity_mean'] for v in values])))
    folder=ROOT/'targets/propagation-fit-diagnostic-v1';folder.mkdir(exist_ok=False);path=folder/'contexts.json';write(path,records)
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),records=bind(path),training_constants=constants,summary=summaries,
        decisions=dict(validity='Saved final models/coordinates, allowed graph references and frozen training-mean constants; no target change.',
            mechanism='Target prevalence and map-specific Bernoulli KL separated; constant predictor is only an information baseline.',
            utility='Original source-recovery profiles and gates unchanged.',promotion='not_assessed'),elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
