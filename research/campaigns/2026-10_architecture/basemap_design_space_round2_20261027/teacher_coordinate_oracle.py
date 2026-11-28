"""Closed-form coordinate-target lower bounds, with explicit mixed-loss limits."""
from .common import *
from .jobs import spec,enqueue
from .substrate import DATASETS
from . import panels
import numpy as np
import sys,time
REG=ROOT/'registrations/teacher-coordinate-oracle-v1.json'


def register():
    immutable(REG,dict(status='registered',experiment_id='BDS-R2-teacher-coordinate-oracle-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),evaluation=bind(panels.__file__),observation='Completed teacher students can reduce coordinate error while losing source retrieval. The existing stitch proxy averages contexts uniformly, but the registered student frame term weights squared errors by inverse native-context RMS squared. A uniform codebook is not the exact minimizer of that term.',question='How much coordinate error is irreducible from overlapping teacher frames, and what fitted source geometry does the exact coordinate-term minimizer produce?',protocol='Using all512 fixed training contexts, compute per-row weighted means with weights1/contextRMS^2, exactly matching the coordinate-term sampling/normalization. Uncovered rows stay native. The unconstrained weighted mean minimizes that coordinate term; clipping each coordinate to native plus/minus the registered residual bound gives its exact box-constrained minimizer. No optimization steps, teacher refits, newcontexts, hyperparameters or seed replications. Compare native, uniform teacher mean, weighted mean, clipped weighted mean and all existing students on the same complete coordinate error. Evaluate the two new coordinate tables on the existing256 fitted queries versus65,536 training references with full profiles.',limits='This is a lower bound for the coordinate MSE component only. Students also optimize relational Huber and parent movement, so excess coordinate error cannot uniquely identify network capacity or optimizer failure. The codebook does not provide unseen-row inference; fitted retrieval is not generalization. Corrects interpretation of uniform-stitch proxy without changing its experiment or original gates.',qualification='Assert weighted normal-equation residual within1e-9 relative tolerance; weighted mean MSE no higher than uniform mean/native; clipped solution respects the box and is no worse in coordinate MSE than registered bounded student maps within1e-5. Exact sampling equivalence derived from two uniform nonself endpoints per context.',forecast=dict(cpu_wall_each=600,threads=2,host_gib=10,new_disk_gib=.03,gpu_h=0),stopping='One closed-form profile completion. No new fitting or weight/bound/teacher selection. Any oracle qualification error blocks interpretation pending explicit repair.'))
    for ds in DATASETS:
        deps=[dict(path=str(ROOT/'scores'/f'teacher-{ds}-{arm}.json'),status='complete') for arm in ['native','relational','frame','anchor','frame_anchor']]+[dict(path=str(ROOT/'scores'/f'growth-{ds}-simultaneous.json'),status='complete')]
        enqueue(spec('25c-teacher-coordinate-oracle-'+ds,MODULE+'.teacher_coordinate_oracle',['run',ds],threads=2,memory=10,seconds=600,disk=.01,outputs=[ROOT/'reports'/f'teacher-coordinate-oracle-{ds}.json'],card='P2A',experiment='BDS-R2-teacher-coordinate-oracle-v1',registration=REG,sources=[__file__,panels.__file__,Path(__file__).with_name('common.py')]),deps)


def run(ds):
    from threadpoolctl import threadpool_limits
    started=time.monotonic();folder=ROOT/'data'/ds;t=read(folder/'teachers.json');n=read(folder/'native.json');a=read(folder/'audit.json');base=np.load(checked(n['maps']['train_2m']));contexts=[np.load(checked(b)) for b in t['contexts'][:512]];rows=np.stack([v['rows'] for v in contexts]);target=np.stack([v['aligned_teacher'] for v in contexts]).astype(np.float64);scales=np.sqrt(np.mean((base[rows]-base[rows].mean(1,keepdims=True))**2,axis=(1,2))).clip(1e-5).astype(np.float64);w=1/scales**2;total=np.zeros(len(base));sums=np.zeros((len(base),2));np.add.at(total,rows.reshape(-1),np.broadcast_to(w[:,None],rows.shape).reshape(-1));np.add.at(sums,rows.reshape(-1),(target*w[:,None,None]).reshape(-1,2));covered=total>0;mean=base.astype(np.float64).copy();mean[covered]=sums[covered]/total[covered,None];residual=float(np.max(np.abs(mean[covered]*total[covered,None]-sums[covered]))/max(1,float(np.abs(sums).max())));assert residual<1e-9
    fit0=read(ROOT/'fits'/f'teacher-{ds}-frame'/'fit.json');bound=fit0['bound'];bounded=np.clip(mean,base-bound,base+bound);uniform=np.load(checked(t['stitch']))['coordinates'];maps={'native':base,'uniform_mean':uniform,'weighted_mean':mean,'weighted_mean_bounded':bounded}
    for arm in ['native','relational','frame','anchor','frame_anchor']:maps['student_'+arm]=np.load(checked(read(ROOT/'fits'/f'teacher-{ds}-{arm}'/'fit.json')['maps']['train_2m']['0']))
    def mse(z):return float(np.mean(((z[rows]-target)/scales[:,None,None])**2))
    errors={key:mse(z) for key,z in maps.items()};assert errors['weighted_mean']<=min(errors['native'],errors['uniform_mean'])+1e-8
    for arm in ['native','relational','frame','anchor','frame_anchor']:
        assert errors['weighted_mean_bounded']<=errors['student_'+arm]+1e-5
        old=read(ROOT/'scores'/f'teacher-{ds}-{arm}.json')['local']['coordinate_fit_mse'];assert abs(errors['student_'+arm]-old)<=1e-5*max(1,abs(old))
    assert np.max(np.abs(bounded-base))<=bound+1e-5
    dest=ROOT/'scores'/f'teacher-coordinate-oracle-{ds}';dest.mkdir(exist_ok=True);profiles={};raw=np.asarray(np.load(checked(a['artifacts']['train_2m']['raw'])),np.float32);entry,truth=panels.load_panel(ds,'train_2m--train_2m');qp=truth['query_positions'];paths={}
    with threadpool_limits(limits=2):
        for key in ['weighted_mean','weighted_mean_bounded']:
            z=maps[key].astype(np.float32);path=dest/(key+'.npy');np.save(path,z);paths[key]=bind(path);profiles[key]=panels.profile(z[qp],z,truth['query_ids'],truth['reference_ids'],truth,truth['query_groups'],dest/(key+'.npz'),baseq=base[qp],baser=base,qraw=raw[qp],rraw=raw)
    immutable(ROOT/'reports'/f'teacher-coordinate-oracle-{ds}.json',dict(status='complete',experiment_id='BDS-R2-teacher-coordinate-oracle-v1',registration=bind(REG),coordinate_mse=errors,normal_equation_relative_error=residual,training_coverage=float(covered.mean()),residual_bound=bound,clipped_coordinate_fraction=float(np.mean(mean!=bounded)),maps=paths,profiles=profiles,scope='Exact coordinate-component lower bound; mixed relational/movement objective may choose higher coordinate error. Fitted training rows only; no unseen-row inference or full-family bootstrap outside the growth study.',elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
