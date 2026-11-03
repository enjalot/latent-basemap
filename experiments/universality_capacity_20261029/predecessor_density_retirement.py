"""Retire one closed predecessor's reproducible full2D cache; keep clean4M."""
from .common import *
from . import capacity_dimension,capacity_full_stream_execution_v2 as consumers
from .completed_state_retirement import open_consumers
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock,campaign_disk_used
from .operational import contract
import numpy as np
import shutil,sys,time

REG=ROOT/'registrations/operations-predecessor-full2d-cache-retirement-v1.json'
FOLDER=ROOT/'retentions/completed-predecessor2d-v1'
OUT=FOLDER/'complete.json'
ENROLLED=ROOT/'audits/predecessor-full2d-cache-retirement-enrollment-v1.json'
MANIFEST=PREV/'data/monet/density-projections-v2-n4000000/complete.json'
EXPERIMENT='UC-B2-predecessor-full2d-cache-retirement-v1'


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def run():
    start=time.monotonic();r=registry();assert read(checked(r['predecessor_closure']))['status']=='complete'
    for b in r['consumer_receipts']:assert read(checked(b))['status']=='complete'
    for b in r['retained_evidence']:checked(b)
    v=read(checked(r['projection']));m=v['models']['n4000000-w2048'];p=checked(r['original']);assert p==checked(m['serving_coordinates']);stat=p.stat();assert stat.st_nlink==1 and stat.st_size==92722800*2*4+128
    assert not open_consumers([str(p)])
    for q in (ROOT/'queue').glob('*.json'):
        j=read(checked(read(q)['spec']))
        if not (ROOT/'jobs'/j['id']/'receipt.json').exists():assert j['id'].startswith(('49-finer-','50-finer-output-','04-retire-predecessor-full2d-')),j['id']
    mapping=np.load(checked(v['clean_to_serving']),mmap_mode='r')[:4000000];coords=np.load(p,mmap_mode='r');assert coords.shape==(92722800,2) and coords.dtype==np.float32
    FOLDER.mkdir(parents=True,exist_ok=True);target=FOLDER/'clean4m.npy';retained=np.lib.format.open_memmap(target,mode='w+',dtype=np.float32,shape=(4000000,2))
    for begin in range(0,len(mapping),20000):retained[begin:begin+20000]=coords[mapping[begin:begin+20000]]
    retained.flush();del retained;test=np.load(target,mmap_mode='r')
    for begin in range(0,len(mapping),20000):assert np.array_equal(test[begin:begin+20000],coords[mapping[begin:begin+20000]])
    del test,coords,mapping
    assert not open_consumers([str(p)])
    item=dict(original=r['original'],bytes=stat.st_size,allocated_bytes=stat.st_blocks*512,projection=r['projection'],retained_clean4m=bind(target),
        regeneration=dict(wall_seconds_bound=21600,cpu_core_hours_bound=54.05,disk_gib=.70,memory_gib=16,new_replay_authorized=False,
            recipe='SeparatelyregisteroriginalCPUFP32/fixed4096/8thread inference onretainedmodel/roles/source/PCA intoafreshnamespace. Requireoriginalcoordinate/query/source-stream SHA andretainedclean4Mexactparity beforeclaimingrestoration. Do notmutateoriginalmanifest.'))
    intent=FOLDER/'intent.json';immutable(intent,dict(status='verified_ready_for_retirement',registration=bind(REG),item=item,verified_retained_evidence=r['retained_evidence'],no_open_consumers=True,all_clean4m_coordinates_exact=True,created_utc=now()))
    assert bind(p)==r['original'];p.unlink();assert not p.exists()
    immutable(OUT,dict(status='complete',registration=bind(REG),intent=bind(intent),retired_artifacts=[item],verified_retained_evidence=[*r['retained_evidence'],bind(target)],lossless_archive=False,original_coordinate_bytes_available=False,
        bytes_reclaimed=stat.st_blocks*512,net_allocated_bytes_reclaimed=stat.st_blocks*512-target.stat().st_blocks*512,
        scope='OnlyclosedpredecessorMONET4Mtrainedwidth2048native2Dfullservingcoordinatecache. Exactclean4Mprefixretainedthroughverifiedclean-to-servingmapping; allmodels/querycoords/profiles/targets/sourceidentitiesremain. No activewindow/source experiment consumesfullcache. Originalspendremainsinherited; anyreplaynewcharged.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def register():
    assert not REG.exists();v=read(MANIFEST);assert v['status']=='complete';m=v['models']['n4000000-w2048'];original=m['serving_coordinates'];p=checked(original);assert p.stat().st_nlink==1 and not open_consumers([str(p)])
    closure=PREV/'reports/resource-closure-v1.json';assert read(closure)['status']=='complete';proof=[bind(MANIFEST),m['fit'],{k:m['model'][k] for k in ('path','sha256')},m['queries'],v['clean_to_serving'],v['evaluation'],v['roles'],bind(closure)]
    for path in (PREV/'density-scores').glob('monet-n4000000-w2048-*.json'):
        record=read(path);assert record['status']=='complete';proof.append(bind(path));assert isinstance(record['per_query'],dict);proof.extend(record['per_query'].values())
    current=ROOT/'capacity-full-corpus/monet/stream-execution-v2'
    for name in ('clean-factorial.json','serving-factorial.json','clean-density-response.json'):
        path=current/name;assert read(path)['status']=='complete';proof.append(bind(path))
    receipts=[bind(ROOT/'jobs'/j['id']/'receipt.json') for j in read(consumers.REG)['stages']]
    for b in receipts:assert read(checked(b))['status']=='complete'
    for b in proof:checked(b)
    sources=list(dict.fromkeys(map(str,[__file__,REPO/'experiments/universality_capacity_20261029/common.py',REPO/'experiments/universality_capacity_20261029/completed_state_retirement.py',capacity_dimension.__file__])))
    job=dict(id='04-retire-predecessor-full2d-v1',seconds=300,threads=2,gpu=False)
    with admission_lock(ROOT):
        bounds=capacity_dimension.forecast([job]);actual=campaign_disk_used(ROOT)/GIB;pending=[]
        for q in (ROOT/'queue').glob('*.json'):
            j=read(checked(read(q)['spec']))
            if not (ROOT/'jobs'/j['id']/'receipt.json').exists():pending.append(j);assert j['id'].startswith(('49-finer-','50-finer-output-'))
        peak=actual+sum(j['disk_gib'] for j in pending)+.04+.2;assert peak<6
        assert shutil.disk_usage('/data').free/GIB-.04>=60 and shutil.disk_usage('/data2').free/GIB>=60 and shutil.disk_usage('/').free/GIB>=20
        assert datetime.now(timezone.utc).timestamp()+320<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        immutable(REG,dict(status='registered',experiment_id=EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in sources],projection=bind(MANIFEST),original=original,predecessor_closure=bind(closure),consumer_receipts=receipts,retained_evidence=list({(b['path'],b['sha256']):b for b in proof}.values()),
            authorization='Ownerrequestedcleanupofrepeatableresearchassets notdirectlyneededincurrentcampaign. Exactsamepolicy ascompletedwide3Dretirement; thisclosedpredecessorfull2Dcachehasnoactiveconsumers andtheoriginal-source/windowrostersdo notneeditsfullcoordinates.',
            reason='Primaryvolumeavailable60.195GiB causedprospectiveH19storageadmissionfailure evenwhilecampaignnewstoragewasbelow6GiB. Restoreheadroomwithoutloweringphysicalfloor orusingpaid/cloudresources.',
            controls='Verifyalloriginalfull2Dprofiles/per-queryarrays,model/query/role/sourcebindings,currentfullpopulationconsumerreceipts andpredecessorclosure. Noopenfileconsumers. Retainandbyteverifyall4Mcleanreferencecoordinatesbeforeunlink. Persistintent; preservealloriginalmanifests andfailedattemptcosts.',
            consequences='Notlosslessarchival: original92,722,800-rowservingcachebecomesunavailableuntilnewchargedhashverifiedregeneration. Clean4Mprefix,model/querycoordinates andallscientificevidence remain. Nofuture replayauthorized.',
            forecasts=dict(**bounds,new_retained_gib_bound=.04,prospective_storage_with_all_reservations_and_closeout_gib=peak,expected_apparent_bytes_reclaimed=p.stat().st_size,clean4m_bytes_retained=32000128),
            stopping='One300secondCPU2 boundedtransaction. Stopbeforedeletionifanyidentity/consumer/cleanprefixcheckfails. Noauto retryafterpartialintent; originalfileprotecteduntilallnewprefixbytesverify.',stage=job))
        j=spec(job['id'],MODULE+'.predecessor_density_retirement',['run'],threads=2,memory=3,seconds=300,disk=.04,outputs=[OUT],card='shared',experiment=EXPERIMENT,registration=REG,sources=sources,category='preparation');enqueue(j,[dict(path=str(ENROLLED),status='complete')])
        immutable(ENROLLED,dict(status='complete',registration=bind(REG),job=job['id'],forecast=bounds,created_utc=now()))
    print(json.dumps(read(REG)['forecasts'],indent=2))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
