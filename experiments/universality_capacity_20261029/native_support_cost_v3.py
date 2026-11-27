"""A larger timing pilot measures amortized exhaustive graph construction."""
from .common import *
from . import native_support as study,native_support_fast as fast,hierarchy_math as geometry
from .jobs import enqueue
from .scheduler_v3 import admission_lock,charged_cpu_seconds
import numpy as np
import sys,time

REG=ROOT/'registrations/native-support-monet-amortized-cost-v3.json'
OLD='26-support-graphs-monet-exact-v2'


def register():
    folder=ROOT/'jobs'/OLD;receipt=read(folder/'receipt.json');assert receipt['status']=='failed' and receipt['returncode']==1
    cost=study.directory('monet')/'graph-cost-admission-exact-v2.json';assert read(cost)['status']=='resource_limited'
    completed=study.directory('openalex')/'graphs.json';result=read(completed)
    assert result['status']=='complete' and result['elapsed_seconds']<1800
    inputs=read(ROOT/'queue'/(OLD+'.json'));old=read(checked(inputs['spec']))
    sources=list(dict.fromkeys([str(__file__),*[b['path'] for b in old['source_bindings']]]))
    terminal=set();cpu=gpu=0.
    for p in (ROOT/'jobs').glob('*/receipt.json'):
        j=read(p.parent/'spec.json');v=read(p);terminal.add(j['id']);cpu+=charged_cpu_seconds(v,p.parent);gpu+=v.get('gpu_stage_seconds',0)
    for p in (ROOT/'accounting').glob('*.json'):
        v=read(p)
        if 'cpu_seconds' in v:cpu+=v['cpu_seconds'];gpu+=v.get('gpu_stage_seconds',0)
    for p in (ROOT/'queue').glob('*.json'):
        j=read(checked(read(p)['spec']))
        if j['id'] not in terminal:cpu+=(j['seconds']+20)*(j['threads']+1);gpu+=j['seconds']+20 if j['gpu'] else 0
    assert (cpu+1820*5)/3600<232 and (gpu+1820)/3600<24
    with admission_lock(ROOT):
        immutable(REG,dict(status='registered',experiment_id='UC-B2-H6-amortized-cost-v3',created_utc=now(),
            parent=bind(fast.REG),scientific_registration=bind(study.REG),sources=[bind(p) for p in sources],prior_failure=bind(folder/'receipt.json'),
            prior_cost=bind(cost),matched_completed_graph=bind(completed),
            observation='OpenAlex262k graph completed in58.629s despite its1305.840s forecast. MONET first graph attempt under exact-v2 stopped on2408.832s forecast. A standalone256-query call reloads/sorts/transfers the full support, while a full graph call does that once.',
            hypothesis='Per-call setup is over-amplified when a256-query full-call time is multiplied1024times. A4096-query pilot better amortizes setup while preserving a conservative4x multiplier. Shared-host variation remains a competing runtime influence.',
            change='One reviewed MONET graph continuation under unchanged1800s bound. Time256-query and4096-query cold/warm calls, assert identical overlapping neighbors/distances, forecast4*warm4096*(262144/4096)+120. Reuse4096 pilot rows in the full exact graph. Same qualified top-k backend, distance arithmetic, source rows, targets and scientific gates.',
            stopping='One amortized-pilot continuation for this first MONET graph cost failure. If its cost or validity gate fails, leave the comparison unresolved; no automatic larger bound or approximate graph.',
            forecast=dict(new_cpu_core_hours_bound=1820*5/3600,new_gpu_stage_hours_bound=1820/3600,
                campaign_cpu_core_hours_full_bound=(cpu+1820*5)/3600,campaign_gpu_stage_hours_full_bound=(gpu+1820)/3600)))
        path=ROOT/'queue'/(OLD+'.json');os.replace(path,ROOT/'retired-queue'/path.name)
        j=dict(old,id='26-support-graphs-monet-amortized-v3',registration=bind(REG),source_bindings=[bind(p) for p in sources],
            argv=[PYTHON,'-m',MODULE+'.native_support_cost_v3','run'])
        enqueue(j,inputs['dependencies'])
    print(json.dumps(read(REG)['forecast'],indent=2))


def run():
    start=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    q=read(fast.QUAL);assert q['status']=='passed' and q['registration']==bind(fast.REG)
    source,role,x=study.support('monet');out=study.directory('monet');pre=read(out/'prepare.json')
    assert study.atlas.sha_bytes(x)==pre['support_sha256'];timings={};pilot={}
    for count in (256,4096):
        observations=[]
        for repeat in range(2):
            tick=time.monotonic();nn,dd=fast.nearest(x[:count],x,role.ids[:count],role.ids);observations.append(time.monotonic()-tick)
            if repeat:assert np.array_equal(nn,previous[0]) and np.array_equal(dd,previous[1])
            previous=(nn,dd)
        pilot[count]=(nn,dd);timings[str(count)]=dict(cold_seconds=observations[0],warm_seconds=observations[1])
    assert np.array_equal(pilot[256][0],pilot[4096][0][:256]) and np.array_equal(pilot[256][1],pilot[4096][1][:256])
    forecast=4*timings['4096']['warm_seconds']*study.LARGE/4096+120
    immutable(out/'graph-cost-admission-amortized-v3.json',dict(status='admitted' if forecast<1800-(time.monotonic()-start) else 'resource_limited',
        registration=bind(REG),timings=timings,forecast_remaining_seconds=forecast,
        same_job_256_forecast=4*timings['256']['warm_seconds']*study.LARGE/256+120,created_utc=now()))
    assert forecast<1800-(time.monotonic()-start)
    nn=np.empty((study.LARGE,15),np.int32);dd=np.empty((study.LARGE,15),np.float32)
    nn[:4096],dd[:4096]=pilot[4096];nn[4096:],dd[4096:]=fast.nearest(x[4096:],x,role.ids[4096:],role.ids)
    witness=geometry.check_search(x,x,role.ids,role.ids,nn,dd)
    rn,rd=fast.nearest(x[:32][::-1].copy(),x,role.ids[:32][::-1].copy(),role.ids)
    assert np.array_equal(nn[:32],rn[::-1]) and np.array_equal(dd[:32],rd[::-1])
    path=out/'graphs.npz';np.savez_compressed(path,indices=nn,distances=dd)
    immutable(out/'graphs.json',dict(status='complete',registration=bind(study.REG),execution_registration=bind(REG),dataset='monet',graphs=bind(path),
        preparation=bind(out/'prepare.json'),witness=witness,reverse_exact=True,
        graph_scope='Exact cosine source15 among262144 reserved training rows; same scientific graph contract, qualified exact selection and an amortized timing pilot.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
