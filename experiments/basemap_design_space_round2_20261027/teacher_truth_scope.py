"""Check whether local teacher panels retain the full-population source top15."""
from .common import *
from .jobs import spec,enqueue
from .substrate import DATASETS,normalized
import numpy as np
import sys,time
REG=ROOT/'registrations/teacher-truth-scope-v1.json'

def register():
    from experiments.benchmark_20261019 import truth
    immutable(REG,dict(status='registered',experiment_id='BDS-R2-teacher-truth-scope-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),truth_source=bind(truth.__file__),question='Source-nearest256 contexts should contain the global source-top15, but local and global reference populations differ. Verify complete source IDs/weights and equal actualB15 before attributing a local-to-globalB15 gap to outside references. Other budgets can saturate locally and must retain their different actual budgets.',protocol='For all640 contexts per dataset, reconstruct canonicalFP32 scalar-row source distances over all65,536 training refs, exactly exclude queryID, compare full/local complete cutoff-tie weighted identities. Reconstruct saved local/global B15 from retained strict ranks/ties and compare. No new layout, neural fit, context, seed or outcome selection.',forecast=dict(cpu_wall_each=600,threads=2,host_gib=10,new_disk_gib=.01),stopping='Identity differences are reported explicitly per context; only a proved equal-truth/equal-budget subset supports an isolated outside-reference ranking effect. No gate changed.'))
    for ds in DATASETS:
        enqueue(spec('18b-teacher-truth-scope-'+ds,MODULE+'.teacher_truth_scope',['run',ds],threads=2,memory=10,seconds=600,disk=.003,outputs=[ROOT/'reports'/f'teacher-truth-scope-{ds}.json'],card='P2A',experiment='BDS-R2-teacher-truth-scope-v1',registration=REG,sources=[__file__,truth.__file__,Path(__file__).with_name('common.py'),Path(__file__).with_name('substrate.py')]),[dict(path=str(ROOT/'data'/ds/'teachers.json'),status='complete')])

def run(ds):
    from experiments.benchmark_20261019.truth import source_distances,array_sha256
    from experiments.basemap_design_space_20261027.code_learning_screen import interval
    from threadpoolctl import threadpool_limits
    started=time.monotonic();folder=ROOT/'data'/ds;a=read(folder/'audit.json');teacher=read(folder/'teachers.json');x=normalized(np.load(checked(a['artifacts']['train_2m']['raw'])));q=normalized(np.load(checked(a['artifacts']['dev_queries']['raw'])));ids=np.load(checked(a['artifacts']['train_2m']['roles']))['ids'];qgroups=np.load(checked(a['artifacts']['dev_queries']['roles']))['components'];results=[];rec=[];group=[]
    with threadpool_limits(limits=2):
        for i,b in enumerate(teacher['contexts']):
            v=np.load(checked(b));qp=int(v['query_position']);dev=bool(v['is_dev']);rows=v['rows'];qx=q[qp] if dev else x[qp];qid=int(v['query_id'][0]);d=source_distances(qx,x,'cosine');d[ids==qid]=np.inf;parts={}
            for name,positions in [('global',np.arange(len(x))),('local',rows)]:
                dd=d[positions];cut=np.partition(dd,14)[14];pos=positions[dd<=cut];weights=np.ones(len(pos));ties=d[pos]==cut;weights[ties]=(15-(dd<cut).sum())/ties.sum();order=np.argsort(ids[pos]);parts[name]=(ids[pos][order],weights[order],pos,weights)
            same=np.array_equal(parts['global'][0],parts['local'][0]) and np.array_equal(parts['global'][1],parts['local'][1]);samebudget=int(v['global_teacher_actual_budget'][0,0])==int(v['local_teacher_actual_budget'][0,0])==15
            observed={}
            for scope in ['local','global']:
                # Saved truth/rank order follows physical reference order, including the context order.
                weights=parts[scope][3];rank=v[scope+'_teacher_rank_strictly_closer'];ties=v[scope+'_teacher_rank_tie_count'];assert len(weights)==len(rank)
                value=float(np.clip((15-rank)/ties,0,1)@weights/15);assert abs(value-v[scope+'_teacher_recall'][0,0])<1e-12;observed[scope]=value
            results.append(dict(context=i,dev=dev,equal_source_ids_and_weights=same,equal_B15_budget=samebudget,local_truth_rows=len(parts['local'][0]),global_truth_rows=len(parts['global'][0]),source_top15_sha256=array_sha256(parts['global'][0]),local_B15=observed['local'],global_B15=observed['global']))
            rec.append(observed['global']-observed['local']);group.append(int(qgroups[qp]) if dev else qid)
    panels={}
    for name,ix in [('fitted',np.arange(512)),('dev',np.arange(512,640))]:
        good=np.array([results[j]['equal_source_ids_and_weights'] and results[j]['equal_B15_budget'] for j in ix]);keep=ix[good];panels[name]=dict(contexts=len(ix),matched_truth_and_budget=int(good.sum()),global_minus_local_B15=interval(np.array(rec)[keep],np.array(group)[keep]) if len(keep) else None)
    immutable(ROOT/'reports'/f'teacher-truth-scope-{ds}.json',dict(status='complete',experiment_id='BDS-R2-teacher-truth-scope-v1',registration=bind(REG),panels=panels,contexts=results,interpretation='Equal source top15 and actualB15 make global-minus-local B15 an outside-reference ranking effect at the same query/context coordinates. It does not identify a unique cause of placement failure. Locally saturated broader budgets and scaled budgets remain distinct.',elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
