"""Prospective atomic-family training streams and fixed evaluation roles."""
from .common import *
from .jobs import spec,enqueue
import numpy as np
import sys,time

REG=ROOT/'registrations/U0-role-allocation-v1.json'
SEED=271028
SIZES=[524288,1000000,2000000,4000000]


def register():
    immutable(REG,dict(status='registered',experiment_id='UC-U0-role-allocation-v1',campaign=bind(ROOT/'campaign.json'),source=bind(__file__),created_utc=now(),
        closure_registration=bind(ROOT/'registrations/U0-population-closure-v1.json'),role_seed=SEED,
        primary_spaces=['openalex','monet'],support_sizes=SIZES,streams=['A','B','C'],
        sampling='Within each independently closed eligible source frame, calibration/dev/alignment/confirmation rows are sequential simple random row samples without replacement; reserve their whole families. Each has its own recorded conditional frame and exact conditional row inclusion probability. Then uniformly permute the remaining complete eligible families, keeping all members together. Allocate sequential mutually disjoint training streams by nearest complete-family prefix to nominal row counts (ties choose shorter prefix). Uniform-family order is a cluster-sampling design, not IID rows; report actual counts, family sizes and source mixture. Training size prefixes never cut a family.',
        query_roles={'calibration':16384,'dev':4096,'alignment_fit':16384,'alignment_check':16384,'confirmation_sealed':4096},
        confirmation='Metadata only; vectors, predictions and outcomes closed throughout batch1. Future opening needs a frozen candidate/contrast ledger and next-batch authority.',
        fitted_queries='Fixed512row sample from each1Mprefix, same IDs under all heads; family bootstrap. These are exposed fitted/unseen rotations, not heldout roles.',
        future_training_union='OpenAlex:A/B/C4M. MONET:A8Mextension+B/C4M+seven additional disjoint1MstreamsD–J. U5coverage/withheld replacements must draw only from this reserved training union. Any later expansion requiring other families gets new evaluation roles; never contaminate the frozen clean ladder.',
        extra_draw_trigger='Future extension toMONETD–J atseed42only if the fullU1crossedblock leaves mean equivalence unresolved or the source-block survey identifies a coverage discrepancy. No outcome-dependent draw replacement.',
        reference_ladders='Freeze random row orders for clean-unseen (excludes allpossibletrainingfamilies+allqueryfamilies) and serving population (training permitted, allquery/protectedfamiliesexcluded). Nested prefixes1M,4M,16Mwhereavailable,then actual eligible maximum. No extrapolation to unavailable rows.',
        density_queries='First1024of frozen dev role; first256cost calibration, no selection on model scores.',
        role_order=['calibration','dev','alignment_fit','alignment_check','confirmation_sealed','training_union','clean_reference','serving_reference'],
        stop='Fail closed if training unions or clean4Mreference cannot be realized; no filling advertised sizes by family leakage. Count differences from nearest-family prefixes enter the model dose calculation.',
        forecast=dict(each_cpu_threads=4,each_wall_seconds=1800,each_ram_gib=24,each_disk_gib=2)))
    for ds in ['openalex','monet']:
        enqueue(spec('02-roles-'+ds,MODULE+'.roles',['build',ds],threads=4,memory=24,seconds=1800,disk=2,
            outputs=[ROOT/'data'/ds/'roles.json'],card='U0',experiment='UC-U0-role-allocation-v1',registration=REG,sources=[__file__],category='preparation'),
            [dict(path=str(ROOT/'data'/ds/'identity-closure.json'),status='complete')])


def nearest_boundary(cumulative,target):
    k=int(np.searchsorted(cumulative,target));candidates=[i for i in [k-1,k] if 0<=i<len(cumulative)]
    best=min(candidates,key=lambda i:(abs(int(cumulative[i])-target),int(cumulative[i])))
    return best+1,int(cumulative[best])


def build(ds):
    t=time.monotonic();r=read(REG);checked(r['source']);folder=ROOT/'data'/ds
    audit=read(folder/'identity-closure.json');assert audit['status']=='complete'
    components=np.load(checked(audit['components']),mmap_mode='r');eligible=np.load(checked(audit['eligible']))
    n=len(components);rng=np.random.default_rng(SEED);claimed=np.zeros(n,dtype=bool)
    source=read(checked(audit['source_manifest']));stable=np.load(source['source']['row_id_path'],mmap_mode='r')
    out=folder/'roles';out.mkdir(exist_ok=True);records={}
    def save(name,rows,**extra):
        rows=np.asarray(rows,dtype=np.uint32);p=out/(name+'.rows.u32.npy');np.save(p,rows)
        ids=out/(name+'.ids.npy');np.save(ids,np.asarray(stable[rows]))
        # Family identities remain in the single full-closure array; query sidecars are compact.
        group=out/(name+'.families.u32.npy')
        if name in r['query_roles'] or name.startswith('fitted_'):np.save(group,np.asarray(components[rows]))
        record=dict(rows=len(rows),selector=bind(p),ids=bind(ids),families=int(len(np.unique(components[rows]))),**extra)
        if group.exists():record['query_families']=bind(group)
        records[name]=record
        return record
    query_records=[]
    for name,count in r['query_roles'].items():
        frame=eligible[~claimed[components[eligible]]]
        selected=frame[rng.choice(len(frame),int(count),replace=False)]
        save(name,selected,role='sealed_metadata_only' if name=='confirmation_sealed' else 'heldout',
             conditional_frame_rows=len(frame),conditional_row_inclusion_probability=count/len(frame))
        claimed[components[selected]]=True;query_records.append(selected)
    train_frame=eligible[~claimed[components[eligible]]]
    family_ids,inverse,counts=np.unique(components[train_frame],return_inverse=True,return_counts=True)
    order=rng.permutation(len(family_ids));priority=np.empty(len(order),np.int64);priority[order]=np.arange(len(order))
    row_order=np.argsort(priority[inverse],kind='stable');ordered_rows=train_frame[row_order]
    ordered_counts=counts[order];cursor=0;row_cursor=0;training=np.zeros(n,dtype=bool)
    requests=[('A',8000000 if ds=='monet' else 4000000),('B',4000000),('C',4000000)]
    if ds=='monet':requests += [(letter,1000000) for letter in 'DEFGHIJ']
    for stream,count in requests:
        remaining=ordered_counts[cursor:];cumulative=np.cumsum(remaining,dtype=np.int64)
        assert cumulative[-1]>=count,(ds,stream,'insufficienteligiblefamilies')
        nf,actual=nearest_boundary(cumulative,count);rows=ordered_rows[row_cursor:row_cursor+actual]
        training[components[rows]]=True
        save('stream_'+stream,rows,role='reserved_training_stream',nominal_rows=count,complete_families=True)
        boundaries=np.cumsum(ordered_counts[cursor:cursor+nf],dtype=np.int64)
        for nominal in SIZES+([8000000] if stream=='A' and ds=='monet' else []):
            if nominal>count:continue
            _,actual_prefix=nearest_boundary(boundaries,nominal)
            # Prefix selectors are small; source vectors are never copied here.
            save(f'train_{stream}_{nominal}',rows[:actual_prefix],role='training_prefix',nominal_rows=nominal,complete_families=True)
            if nominal==1000000 and stream in 'ABC':
                save('fitted_'+stream,rows[rng.choice(actual_prefix,512,replace=False)],role='fitted_rotation',sampling='uniformrowamong1Mprefix')
        cursor+=nf;row_cursor+=actual
    clean=eligible[~claimed[components[eligible]] & ~training[components[eligible]]]
    assert len(clean)>=4000000,(ds,'clean4Mreferenceunavailable',len(clean))
    clean=clean[rng.permutation(len(clean))]
    serving=eligible[~claimed[components[eligible]]];serving=serving[rng.permutation(len(serving))]
    # IDs derive from source row IDs; store each full order once and bind prefixes by count.
    save('reference_clean',clean,role='clean_unseen_reference',all_potential_training_families_excluded=True)
    save('reference_serving',serving,role='serving_reference',training_membership_fraction=float(training[components[serving]].mean()))
    assert not np.any(claimed[components[ordered_rows[:row_cursor]]])
    query_family_union=np.unique(components[np.concatenate(query_records)])
    assert not np.any(training[query_family_union]) and not np.any(training[components[clean]])
    np.save(out/'training-family-union.u32.npy',np.flatnonzero(training).astype(np.uint32))
    # Source-shard provenance is a nonsemantic composition diagnostic.
    mixture={}
    if ds=='monet':
        for name,record in records.items():
            rows=np.load(record['selector']['path'],mmap_mode='r');mixture[name]={'pool20m_fraction':float(np.mean(rows<19344847)),'complement_fraction':float(np.mean(rows>=19344847))}
    immutable(folder/'roles.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),dataset=ds,
        closure=bind(folder/'identity-closure.json'),source_manifest=audit['source_manifest'],seed=SEED,
        available_eligible_rows=len(eligible),records=records,training_family_union=bind(out/'training-family-union.u32.npy'),
        all_training_rows=int(row_cursor),query_families=len(query_family_union),source_shard_mixture=mixture,
        clean_reference_tiers=[v for v in [1000000,4000000,16000000] if v<=len(clean)]+[len(clean)],
        serving_reference_tiers=[v for v in [1000000,4000000,16000000] if v<=len(serving)]+[len(serving)],
        confirmation_status='sealed_metadata_only',role_identity_checks='Trainingstreamsarefullfamilyblocks;queryfamiliesreservedatomically;cleanreferencesexcludeunionofallpossibletrainingandqueryfamilies;inheritedprotectedclosurealreadyremoved.',
        fit_outcomes_obtained=False,elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    print(ds,{k:v['rows'] for k,v in records.items()},flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
