"""Independent CPU evaluation; global utility and local fitting stay separate."""
from .common import *
from . import panels
from .substrate import normalized
import numpy as np
import sys,time

def run(kind,ds,arm):
    from experiments.benchmark_20261019 import truth,metrics
    from experiments.basemap_design_space_20261027.code_learning_screen import interval
    from threadpoolctl import threadpool_limits
    started=time.monotonic();folder=ROOT/'data'/ds;fit=read(ROOT/'fits'/f'{kind}-{ds}-{arm}'/'fit.json');native=read(folder/'native.json');a=read(folder/'audit.json');dest=ROOT/'scores'/f'{kind}-{ds}-{arm}';dest.mkdir(exist_ok=True);report={};local={}
    maps={r:{l:np.load(checked(b)) for l,b in levels.items()} for r,levels in fit['maps'].items()};base={r:np.load(checked(b)) for r,b in native['maps'].items()}
    raw={role:np.asarray(np.load(checked(v['raw'])),np.float32) for role,v in a['artifacts'].items()}
    with threadpool_limits(limits=2):
        for name in read(folder/'panels.json')['panels']:
            entry,t=panels.load_panel(ds,name);qr,rr=entry['query_role'],entry['reference_role'];qp=t['query_positions'];report[name]={}
            for level in range(fit['levels']):
                report[name][str(level)]=panels.profile(maps[qr][str(level)][qp],maps[rr][str(level)],t['query_ids'],t['reference_ids'],t,t['query_groups'],dest/(name+'-'+str(level)+'.npz'),baseq=base[qr][qp],baser=base[rr],qraw=raw[qr][qp],rraw=raw[rr],alpha=.005)
        if kind=='teacher':
            targets=read(folder/'teachers.json');ri=np.load(checked(a['artifacts']['train_2m']['roles']))['ids'];qi=np.load(checked(a['artifacts']['dev_queries']['roles']))['ids'];recalls=[];losses=[]
            for index,binding in enumerate(targets['contexts']):
                v=np.load(checked(binding));rows=v['rows'];dev=bool(v['is_dev']);qp=int(v['query_position']);qr='dev_queries' if dev else 'train_2m';qids=qi[qp:qp+1] if dev else ri[qp:qp+1]
                t=truth.build_truth(raw[qr][qp:qp+1],raw['train_2m'][rows],qids,ri[rows],'cosine');s=metrics.score_exact(maps[qr]['0'][qp:qp+1],maps['train_2m']['0'][rows],qids,ri[rows],t,scaled_fractions=metrics.SCALED_FRACTIONS);recalls.append(s['recall'][0])
                z=maps['train_2m']['0'][rows];b=base['train_2m'][rows];target=v['aligned_teacher'];den=max(float(np.sqrt(np.mean((b-b.mean(0))**2))),1e-5);losses.append(float(np.mean(((z-target)/den)**2)))
            recalls=np.asarray(recalls);path=dest/'context-scores.npz';np.savez(path,recall=recalls,coordinate_mse=np.asarray(losses));local=dict(arrays=bind(path),fitted_means=recalls[:512].mean(0).tolist(),dev_idw_teacher_context_student_means=recalls[512:].mean(0).tolist(),coordinate_fit_mse=float(np.mean(losses[:512])),coordinate_dev_context_mse=float(np.mean(losses[512:])))
    disagreement={}
    if fit['levels']==2:
        for role,v in maps.items():disagreement[role]=dict(exact_equal=bool(np.array_equal(v['0'],v['1'])),distance_quantiles=np.quantile(np.linalg.norm(v['0']-v['1'],axis=1),[0,.5,.95,.99,1]).tolist())
    immutable(ROOT/'scores'/f'{kind}-{ds}-{arm}.json',dict(status='complete',experiment_id=fit['experiment_id'],registration=fit['registration'],fit=bind(ROOT/'fits'/f'{kind}-{ds}-{arm}'/'fit.json'),panels=report,local=local,pair_diagnostics=fit['pair_diagnostics'],level_disagreement=disagreement,overview_unchanged=True,elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
