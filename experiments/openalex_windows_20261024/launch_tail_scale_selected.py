"""Launch exactly the training-geometry winner of round31, if one qualifies."""
from .common import *
from .launch_round18 import PARENT, queue_job, scorepath
from .jobs import spec
from .queue import enqueue


def run():
    selection_path=ROOT/'registrations/round31-geometry-selection-v1.json'
    selection=read(selection_path)
    report=ROOT/'reports/round31-launch-v1.json'
    if selection['status']!='selected':
        write(report,dict(status='stopped',selection=bind(selection_path),reason='No geometry passes registered coverage/loading gate.',completed_utc=now()))
        return
    partition=selection['chosen']['name'];name=partition+'-children-s42';control=partition+'-coarse-control'
    pf=ROOT/'partitions'/partition/'partition.json';coarse=pf.parent/'coarse-parent.json'
    queue_job('r31-route','scale_nested_tail',['route'],coarse,[pf,selection_path],priority=25,seconds=900,threads=4,memory=12,disk=.14)
    graph=ROOT/'data/local-graphs'/partition/'complete.json'
    queue_job('r31-local-graphs','scale_local_graph',[partition],graph,[pf,selection_path],priority=24,
        gpu=True,seconds=1800,threads=4,memory=12,disk=1.5)
    fit=ROOT/'fits'/name/'fit.json'
    p=spec('r31-tail-fit',MODULE+'.scale_nested_tail_layout',[],outputs=[fit],
        fit=True,seconds=7200,threads=4,memory=10,disk=.06)
    v=read(p);v['argv'][0]='/data/latent-basemap/sandbox/hier-relayout-20261017/env/bin/python'
    v['env']={'NUMBA_CACHE_DIR':str(ROOT/'cache/numba'),'PYTHONDONTWRITEBYTECODE':'1'}
    q=p.with_name(p.stem+'-tsne-env.json');immutable(q,v);enqueue(q,dependencies=[coarse,graph],priority=28)
    queue_job('r31-control','scale_nested_tail_control',[partition],ROOT/'fits'/control/'fit.json',[coarse],priority=20,seconds=600,threads=2,memory=6,disk=.01)
    immutable(ROOT/'registrations/training-support-probe-tail-v1.json',dict(status='registered',created_utc=now(),
        teachers=[name,control],preparation=bind(ROOT/'data/training-probe/complete.json'),methods=['fitted','mean1','mean15'],
        interpretation='Same fitted-node diagnostic; no leave-one-out or unseen claim.',selection=bind(selection_path)))
    candidates={};controls={}
    for i,teacher in enumerate([name,control]):
        f=ROOT/'fits'/teacher/'fit.json'
        for method in ['mean1','mean15']:
            deps=[]
            for role,count in [('dev_queries',4096),('ref_heldout',1000000)]:
                out=ROOT/'placements'/teacher/method/f'{role}.00000000-{count}.json'
                prior=[f]+(deps if method=='world_bce256' else [])
                queue_job(f'r31-place-{i}-{method}-{role}','scale_place_v2',[teacher,method,role,0,count],out,prior,
                    priority=36 if method=='world_bce256' else 29,gpu=method=='world_bce256',seconds=1800,threads=2,memory=12,disk=.015)
                deps.append(out)
            out=scorepath(teacher,method)
            queue_job(f'r31-score-{i}-{method}','scale_score_gpu',[teacher,method,'heldout-1000000'],out,deps,
                priority=16,gpu=True,seconds=600,threads=4,memory=14,disk=.025)
            (candidates if i==0 else controls)[method if i==0 else 'same-owners-'+method]=str(out)
        queue_job(f'r31-probe-{i}','training_probe_tail',[teacher],ROOT/'reports/training-probe'/teacher/'summary.json',
            [f,ROOT/'data/training-probe/complete.json'],priority=18,gpu=True,seconds=900,threads=4,memory=16,disk=.045)
    controls.update({'metis-'+m:str(scorepath(PARENT,m))for m in ['mean1','mean15']})
    controls['original-hierarchy-mean1']=str(scorepath(PARENT+'-nested_uniform-r90-b512-children-s42','mean1'))
    tag='round31-tail'
    immutable(ROOT/'registrations'/f'{tag}-scale-comparison-v1.json',dict(status='registered',created_utc=now(),candidates=candidates,controls=controls))
    queue_job(tag+'-comparison','scale_readout',[tag],ROOT/'reports'/f'{tag}-scale-comparison-v1.json',
        list(candidates.values())+list(controls.values()),priority=20,seconds=180,threads=2,memory=4,disk=.01)
    immutable(ROOT/'registrations'/f'{tag}-probe-comparison-v1.json',dict(status='registered',created_utc=now(),control=PARENT,candidates=[name,control]))
    queue_job(tag+'-probe-comparison','probe_readout',[tag],ROOT/'reports'/f'{tag}-probe-comparison-v1.json',
        [ROOT/'reports/training-probe'/n/'summary.json'for n in [PARENT,name,control]],priority=20,seconds=180,threads=2,memory=4,disk=.01)
    write(report,dict(status='complete',selected_teacher=name,selection=bind(selection_path),source=bind(Path(__file__)),completed_utc=now()))
    print('TAIL SCALE WINNER QUEUED',name,flush=True)


if __name__=='__main__':run()
