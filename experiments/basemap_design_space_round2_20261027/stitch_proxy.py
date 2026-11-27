"""One fixed non-neural control for averaging incompatible teacher frames."""
from .common import *
from .jobs import spec,enqueue
from .substrate import DATASETS,setup,normalized
from .relations import nearest
from . import panels
import numpy as np
import sys,time
REG=ROOT/'registrations/teacher-stitch-proxy-v1.json'

def register():
    immutable(REG,dict(status='registered',experiment_id='BDS-R2-teacher-stitch-proxy-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),evaluation=bind(panels.__file__),
      observed='Localteacher gains coexist with outside-reference interference andoverlap-coordinateRMS31-37%ofnativeRMS. A neuralstudent failurealonecannot tell whether the averaged teacher coordinate target itself formsausefulglobal map.',
      hypothesis='A singlemap formedbyaveraging aligned teacher coordinates may alreadylose thelocalbenefit; a pointwise neuralfit isnotnecessarytoexpose thatinconsistency.',
      intervention='Two fixedcodebooks onthe same65,536trainingrows: nativeparentcoordinates oraveragealignedteachercoordinatesfromthe512trainingcontexts, leavinguncoveredrowsnative. Fittedtrain coordinates are codebookvalues exactly. Exposeddevandheldoutreference coordinates use identicalsource-IDW15 interpolation fromthatcodebook, withinversemax(cosinedistance,1e-6) weights. No newteacher,coordinatefit,seedorhyperparameter.',
      controls='Same source-neighbor lookup, support, query/reference roles and globaleligibility. Native-IDW controlisolatesteacheraveragingfromtheinterpolationmethod. Crossfitted/unseenquery and referencepanels. This source-awarecodebookprojection is an explanatoryoracle; itslarge sourcecache/searchcost isnot a deployablecompactneuralstudent claim.',
      evaluation_profile='Fullsixbudget/tail/coverage/density/movement/source-excessprofile onfoursharedpanels. Paired95%queryfamily intervals ondev; trainingrowbootstrapnotfullfamilycertified. Descriptive mechanism only,noadditionalpromotiongateandnooriginalgatechange.',
      forecast=dict(projection_gpu_seconds_each=300,score_cpu_seconds_each=600,threads=4,score_threads=2,host_gib=10,new_disk_gib=.08,gpu_h_upper=.25,cpu_h_upper=2.5),stopping='One fixednative-versusaveragedcodebook contrast acrossthreeexistingdatasets. No learnedinterpolation,teacherweightingorcontextselection sweep.'))
    for ds in DATASETS:
        out=ROOT/'data'/ds/'stitch-proxy.json';common=dict(card='P2A',experiment='BDS-R2-teacher-stitch-proxy-v1',registration=REG,sources=[__file__,panels.__file__,Path(__file__).with_name('relations.py'),Path(__file__).with_name('substrate.py'),Path(__file__).with_name('common.py')])
        job=spec('24-stitch-project-'+ds,MODULE+'.stitch_proxy',['project',ds],threads=4,memory=10,seconds=300,disk=.025,gpu=True,outputs=[out],**common);job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'};enqueue(job,[dict(path=str(ROOT/'data'/ds/'teachers.json'),status='complete'),dict(path=str(ROOT/'scores'/f'growth-{ds}-simultaneous.json'),status='complete')])
        enqueue(spec('25-stitch-score-'+ds,MODULE+'.stitch_proxy',['score',ds],threads=2,memory=10,seconds=600,disk=.02,outputs=[ROOT/'scores'/f'stitch-proxy-{ds}.json'],**common),[dict(path=str(out),status='complete')])

def project(ds):
    started=time.monotonic();setup();folder=ROOT/'data'/ds;a=read(folder/'audit.json');native=read(folder/'native.json');teacher=read(folder/'teachers.json');x=normalized(np.load(checked(a['artifacts']['train_2m']['raw'])));ids=np.load(checked(a['artifacts']['train_2m']['roles']))['ids'];book={'native_idw':np.load(checked(native['maps']['train_2m'])),'teacher_mean_idw':np.load(checked(teacher['stitch']))['coordinates']};maps={name:{} for name in book};cost={}
    for role,entry in a['artifacts'].items():
        if role=='train_2m':
            for name,z in book.items():maps[name][role]=native['maps']['train_2m'] if name=='native_idw' else teacher['stitch']
            continue
        q=normalized(np.load(checked(entry['raw'])));tick=time.monotonic();near=nearest(q,x,ids,None,15);elapsed=time.monotonic()-tick;outputs={name:np.empty((len(q),2),np.float32) for name in book}
        for begin in range(0,len(q),2048):
            end=min(begin+2048,len(q));rows=near[begin:end];distance=np.maximum(1-(q[begin:end,None,:]*x[rows]).sum(2),1e-6);weight=1/distance.astype(np.float64);weight/=weight.sum(1,keepdims=True);assert np.isfinite(weight).all()
            for name,z in book.items():outputs[name][begin:end]=np.sum(z[rows]*weight[:,:,None],axis=1)
        for name,z in outputs.items():path=folder/(name+'-'+role+'.npy');np.save(path,z);maps[name][role]=bind(path)
        cost[role]=dict(source_lookup_seconds=elapsed,rows=len(q),neighbors=15)
    immutable(folder/'stitch-proxy.json',dict(status='complete',experiment_id='BDS-R2-teacher-stitch-proxy-v1',registration=bind(REG),maps=maps,source_lookup_cost=cost,source_cache_bytes=int(x.nbytes+ids.nbytes),training_teacher_coverage=teacher['training_coverage'],no_parameter_fitting=True,elapsed_seconds=time.monotonic()-started,completed_utc=now()))

def score(ds):
    from threadpoolctl import threadpool_limits
    from experiments.basemap_design_space_20261027.code_learning_screen import interval
    started=time.monotonic();folder=ROOT/'data'/ds;a=read(folder/'audit.json');n=read(folder/'native.json');p=read(folder/'stitch-proxy.json');base={r:np.load(checked(b)) for r,b in n['maps'].items()};raw={r:np.asarray(np.load(checked(v['raw'])),np.float32) for r,v in a['artifacts'].items()};dest=ROOT/'scores'/('stitch-proxy-'+ds);dest.mkdir(exist_ok=True);profiles={};contrasts={}
    with threadpool_limits(limits=2):
        for name in read(folder/'panels.json')['panels']:
            e,t=panels.load_panel(ds,name);qr,rr=e['query_role'],e['reference_role'];qp=t['query_positions'];profiles[name]={};rec={}
            for arm,entries in p['maps'].items():
                def arr(role):
                    v=np.load(checked(entries[role]));return v['coordinates'] if isinstance(v,np.lib.npyio.NpzFile) else v
                qmap,rmap=arr(qr),arr(rr);out=dest/(name+'-'+arm+'.npz');profiles[name][arm]=panels.profile(qmap[qp],rmap,t['query_ids'],t['reference_ids'],t,t['query_groups'],out,baseq=base[qr][qp],baser=base[rr],qraw=raw[qr][qp],rraw=raw[rr]);rec[arm]=np.load(out)['recall']
            contrasts[name]=interval(rec['teacher_mean_idw']-rec['native_idw'],t['query_groups'])
    immutable(ROOT/'scores'/('stitch-proxy-'+ds+'.json'),dict(status='complete',experiment_id='BDS-R2-teacher-stitch-proxy-v1',registration=bind(REG),projection=bind(folder/'stitch-proxy.json'),profiles=profiles,teacher_minus_native_idw=contrasts,no_parameter_fitting=True,elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
