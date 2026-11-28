"""Bounded cache retirement when only a smaller exact prefix fits the floor."""
from .common import *
from . import predecessor_density_retirement as parent,capacity_dimension
from .completed_state_retirement import open_consumers
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock,alive,campaign_disk_used
import numpy as np
import sys,time,shutil

REG=ROOT/'registrations/operations-predecessor-full2d-cache-retirement-v2.json'
FOLDER=ROOT/'retentions/completed-predecessor2d-v2'
OUT=FOLDER/'complete.json'
ENROLLED=ROOT/'audits/predecessor-full2d-cache-retirement-enrollment-v2.json'
EXPERIMENT='UC-B2-predecessor-full2d-cache-retirement-v2'


def run():
    start=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    old=read(checked(r['parent']));assert read(checked(old['predecessor_closure']))['status']=='complete'
    for b in old['consumer_receipts']:assert read(checked(b))['status']=='complete'
    proof=[*old['retained_evidence'],r['existing_gpu_clean4m'],r['existing_gpu_projection']]
    for b in proof:checked(b)
    v=read(checked(old['projection']));p=checked(old['original']);stat=p.stat();assert stat.st_nlink==1 and stat.st_size==92722800*8+128;assert not open_consumers([str(p)])
    for q in (ROOT/'queue').glob('*.json'):
        j=read(checked(read(q)['spec']))
        if not (ROOT/'jobs'/j['id']/'receipt.json').exists():assert j['id'].startswith(('49-finer-','50-finer-output-','04-retire-predecessor-full2d-')),j['id']
    FOLDER.mkdir(parents=True,exist_ok=True);mapping=np.load(checked(v['clean_to_serving']),mmap_mode='r')[:1000000];coords=np.load(p,mmap_mode='r');assert coords.shape==(92722800,2) and coords.dtype==np.float32
    target=FOLDER/'clean1m-cpu.npy';a=np.lib.format.open_memmap(target,mode='w+',dtype=np.float32,shape=(1000000,2))
    for begin in range(0,len(mapping),20000):a[begin:begin+20000]=coords[mapping[begin:begin+20000]]
    a.flush();del a;a=np.load(target,mmap_mode='r')
    for begin in range(0,len(mapping),20000):assert np.array_equal(a[begin:begin+20000],coords[mapping[begin:begin+20000]])
    del a,coords,mapping;assert not open_consumers([str(p)])
    item=dict(original=old['original'],bytes=stat.st_size,allocated_bytes=stat.st_blocks*512,projection=old['projection'],retained_exact_cpu_clean1m=bind(target),existing_gpu_clean4m=r['existing_gpu_clean4m'],existing_gpu_scope='SeparateexistingGPUprojection ofsamemodel; NOT asserted byte-identical to originalCPUfullcache.',
        regeneration=dict(wall_seconds_bound=21600,cpu_core_hours_bound=54.05,disk_gib=.70,memory_gib=16,new_replay_authorized=False,recipe='SeparatelyregisteroriginalCPUFP32/fixed4096/8thread inference onretainedmodel/roles/source/PCA intofreshnamespace. Requireoriginalfullcoordinate/query/source-streamSHA andexactretainedCPUclean1Mparity. ExistingGPUclean4M isnotasubstituteforCPUbytes.'))
    intent=FOLDER/'intent.json';immutable(intent,dict(status='verified_ready_for_retirement',registration=bind(REG),item=item,verified_retained_evidence=proof,all_cpu_clean1m_coordinates_exact=True,no_open_consumers=True,created_utc=now()))
    assert bind(p)==old['original'];p.unlink();assert not p.exists()
    immutable(OUT,dict(status='complete',registration=bind(REG),intent=bind(intent),retired_artifacts=[item],verified_retained_evidence=[*proof,bind(target)],lossless_archive=False,original_coordinate_bytes_available=False,
        bytes_reclaimed=stat.st_blocks*512,net_allocated_bytes_reclaimed=stat.st_blocks*512-target.stat().st_blocks*512,
        scope='OneclosedpredecessorMONETwidth2048neural2Dfullservingcache only. ExactCPUclean1Mnewlyretained, existingGPUclean4M separatelyretained, allmodels/querycoords/profiles/truths/sourcebindings preserved. No claim oflosslessfullcachearchive. Originalcostsinherited; regenerationnewcharged.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def register():
    assert not REG.exists();r=parent.registry();oldid=read(parent.ENROLLED)['job'];qpath=ROOT/'queue'/(oldid+'.json');oldq=read(qpath);folder=ROOT/'jobs'/oldid;assert not (folder/'receipt.json').exists();state=read(folder/'state.json');assert state['status']=='deferred' and state['reason']=='/data free-space reserve' and not alive(state.get('child',{}));assert not parent.OUT.exists() and not (parent.FOLDER/'intent.json').exists()
    gp=PREV/'data/monet/projections-n4000000-v1/complete.json';g=read(gp);gm=g['models']['w2048-u650874'];assert gm['model']['sha256']==read(parent.MANIFEST)['models']['n4000000-w2048']['model']['sha256'];gcoords=gm['coordinates']['reference_clean'];a=np.load(checked(gcoords),mmap_mode='r');assert a.shape==(4000000,2);del a
    paths=list(dict.fromkeys([str(__file__),*[b['path'] for b in r['sources']]]));job=dict(id='04-retire-predecessor-full2d-v2',seconds=300,threads=2,gpu=False)
    with admission_lock(ROOT):
        assert not (folder/'receipt.json').exists();state=read(folder/'state.json');assert state['status']=='deferred' and not alive(state.get('child',{}))
        bounds=capacity_dimension.forecast([job]);actual=campaign_disk_used(ROOT)/GIB;pending=[]
        for p in (ROOT/'queue').glob('*.json'):
            j=read(checked(read(p)['spec']))
            if not (ROOT/'jobs'/j['id']/'receipt.json').exists():pending.append(j)
        peak=actual+sum(j['disk_gib'] for j in pending)+.012+.2;assert peak<6;assert shutil.disk_usage('/data').free/GIB-.012>=60
        assert shutil.disk_usage('/data2').free/GIB>=60 and shutil.disk_usage('/').free/GIB>=20
        dest=ROOT/'retired-queue'/qpath.name;assert not dest.exists()
        immutable(REG,dict(status='registered',experiment_id=EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),parent=bind(parent.REG),sources=[bind(p) for p in paths],existing_gpu_projection=bind(gp),existing_gpu_clean4m=gcoords,
            retired_unstarted_job=dict(spec=oldq['spec'],queue=bind(qpath),destination=str(dest),deferred_state=state),
            diagnosis='Originalunstartedretirementrequires.04GiBfornewexactCPUclean4Mcopy. Otherenrolledprojectionoutputsreducedprimaryfreeheadroom belowthatbound. ExistingGPUclean4Mofsamemodelalreadyexistsbutdifferentarithmetic; donotclaimsamebytes.',
            change='Prospectivelyretainone-millionexactCPUcleanprefix(.00746GiB)instead offourmillion, plus thealreadyexistingGPUclean4Mprojection. Alloriginalmodels/querycoords/profiles/sourcebindingsremain. New.012GiBstagefitsunchanged60GiBfloor. No mutationoforiginalretirement; itsunstartedqueueentryretainedashistory.',
            consequence='OriginalfullCPUcache and itsCPUrowsbeyondretained1M requireseparatelychargedhashverifiedregeneration. GPUclean4M isnotCPUbytepreservation. Thisisexplicitly notlosslessarchival.',
            controls='Originalallconsumer/source/model/profileproofsandno-open-descriptorchecks stillmandatory. Verifyallnew1Mbytesbeforeunlink. Noactiveorunfinishedcachedeletion.',
            forecasts=dict(**bounds,new_retained_gib_bound=.012,prospective_storage_with_all_reservations_and_closeout_gib=peak,exact_cpu_prefix_bytes=8000128,original_retirement_bound_still_conservatively_counted_in_forecast=True),
            stopping='One300sCPU2attempt. Anychangedproof,openconsumer,prefixmismatch stopsdeletion. Noauto retryafterpartialintent.',stage=job))
        os.replace(qpath,dest);assert sha(dest)==read(REG)['retired_unstarted_job']['queue']['sha256']
        j=spec(job['id'],MODULE+'.predecessor_density_retirement_v2',['run'],threads=2,memory=3,seconds=300,disk=.012,outputs=[OUT],card='shared',experiment=EXPERIMENT,registration=REG,sources=paths,category='preparation');enqueue(j,[dict(path=str(ENROLLED),status='complete')]);immutable(ENROLLED,dict(status='complete',registration=bind(REG),job=job['id'],forecast=bounds,created_utc=now()))
    print(json.dumps(read(REG)['forecasts'],indent=2))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
