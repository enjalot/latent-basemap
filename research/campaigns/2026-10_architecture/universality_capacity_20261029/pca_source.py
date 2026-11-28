"""H19: original DINO1536 versus frozen PCA768 targets on unchanged maps."""
from .common import *
from . import finer_atlas as fine,finer_atlas_evaluate as ranker
from . import window_population_four_million as windows,capacity_dimension
from .finer_atlas_output_execution import scalars
from .hierarchy_score_ids_v3 import canonical_subtruth
from .window_population_evaluate import add_metadata,groups,pair,feature_names
from .hierarchy_seams import features
from experiments.universality_capacity_20261028 import sources,observed_training,profiles
from experiments.benchmark_20261019 import truth
import numpy as np
import sys,time

REG=ROOT/'registrations/monet-original-source-v1.json'
QUAL=ROOT/'reports/monet-original-source-qualification-v1.json'
ENROLLED=ROOT/'audits/monet-original-source-enrollment-v1.json'
OUT=ROOT/'hierarchy/monet/original-source-v1'
EXPERIMENT='UC-B2-H19-monet-original-source-v1'
MODELS=('overview','owner16_d2','owner16_d3','owner64_d2','owner64_d3')


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r

def record(path,value):immutable(path,scalars(value))

def raw_rows(source,rows):
    a=np.asarray(source.store.read_rows(np.asarray(rows,np.int64),dtype=np.float32),np.float32)
    assert a.shape==(len(rows),1536) and np.isfinite(a).all() and np.all(np.linalg.norm(a,axis=1)>0)
    return a

def role_arrays():
    r=registry();roles=np.load(checked(read(checked(r['inputs']['roles_prepare']))['roles']));q,pos,ev=fine.atlas.query_pack('monet',fine.atlas.registry());assert np.array_equal(q['ids'][pos],roles['query_ids'])
    positions=np.r_[roles['selected_positions'],np.arange(4096,5120)].astype(np.int64)
    assert len(positions)==2048 and len(np.unique(positions))==2048
    return r,roles,q,pos,positions

def qualify():
    from experiments.benchmark_20261019.truth_gpu import build_truth_gpu
    r=registry();rng=np.random.default_rng(301019);x=rng.normal(size=(8192,1536)).astype(np.float32);x[:24]=x[0];ids=np.arange(len(x),dtype=np.int64)*17+9
    tr=build_truth_gpu(x[:64],x,ids[:64],ids,'cosine',max_resident_reference_bytes=0)
    assert np.allclose(np.add.reduceat(tr['weights'],tr['offsets'][:-1]),15,rtol=0,atol=1e-12)
    r,role,q,pos,positions=role_arrays();source=sources.Source('monet');assert source.source_bindings==r['source_bindings'] and bind(source.role_path)==r['inputs']['source_roles'];ix=np.arange(4096,4128);rows=q['source_rows'][pos[ix]];raw=raw_rows(source,rows)
    assert np.array_equal(raw_rows(source,rows[::-1])[::-1],raw) and np.array_equal(raw_rows(source,rows[:1]),raw[:1])
    projected=source.raw_rows(rows).astype(np.float32);projected/=np.linalg.norm(projected,axis=1,keepdims=True)
    assert np.array_equal(projected,q['vectors'][pos[ix]])
    # The independent original source reader and inherited PCA reader must see
    # the same canonical raw rows, not merely compatible vector dimensions.
    assert np.array_equal(raw,source.store.read_rows(rows,dtype=np.float32))
    record(QUAL,dict(status='passed',registration=bind(REG),synthetic_source_truth_audit=tr['cuda_receipt'],raw_source_shape1536=True,raw_reverse_singleton_exact=True,
        canonical_pca_query_bytes_exact=True,source_bindings=source.source_bindings,calibration_rows=32,source_pca_verified_rows=source.verified_rows,
        scope='Existingoriginalsource embedding only; no encoder/PCA refit or sealedrole. QualifiedCUDAFP32sourcearithmetic and independentwitnesses retained.',completed_utc=now()));source.close()

def prepare():
    r,role,q,pos,positions=role_arrays();assert read(QUAL)['status']=='passed';OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/'roles.npz';np.savez_compressed(path,old_positions=positions,query_ids=role['query_ids'][positions],query_families=role['query_families'][positions],source_rows=q['source_rows'][pos[positions]],reference_ids=role['reference_ids'],development_positions=np.arange(1024),calibration_positions=np.arange(1024,2048))
    record(OUT/'prepare.json',dict(status='complete',registration=bind(REG),roles=bind(path),original_roles=read(checked(r['inputs']['roles_prepare']))['roles'],query_role='Exactly1024existingdensitydev +1024existingcalibration; no newfamilyselection',completed_utc=now()))

def source_truth(n):
    from experiments.benchmark_20261019.truth_gpu import build_truth_gpu
    n=int(n);assert n in (1000000,4000000);start=time.monotonic();r,roles,q,pos,positions=role_arrays();assert read(QUAL)['status']=='passed';source=sources.Source('monet');assert source.source_bindings==r['source_bindings'] and bind(source.role_path)==r['inputs']['source_roles'];ref=source.role('reference_clean',n);assert np.array_equal(ref.ids,roles['reference_ids'][:n])
    qi=np.asarray(roles['query_ids'][positions],np.int64);qrows=q['source_rows'][pos[positions]];qx=raw_rows(source,qrows)
    # Validate the inherited PCA identity at precisely the same query rows.
    px=source.raw_rows(qrows).astype(np.float32);px/=np.linalg.norm(px,axis=1,keepdims=True);assert np.array_equal(px,q['vectors'][pos[positions]])
    pilot_n=262144;rx=np.empty((n,1536),np.float32);digest=hashlib.sha256();read_times=[]
    def load(which):
        order=np.asarray(which)[np.argsort(ref.rows[which],kind='stable')];tick=time.monotonic()
        for begin in range(0,len(order),20000):
            ix=order[begin:begin+20000];v=raw_rows(source,ref.rows[ix]);rx[ix]=v;digest.update(ix.tobytes());digest.update(v.tobytes())
        return time.monotonic()-tick
    load_pilot=load(np.arange(pilot_n));cal=np.arange(1024,1280);times=[]
    for repeat in range(2):
        tick=time.monotonic();pt=build_truth_gpu(qx[cal],rx[:pilot_n],qi[cal],ref.ids[:pilot_n],'cosine',max_resident_reference_bytes=0);times.append(time.monotonic()-tick)
        if repeat:
            for k in ('offsets','ids','weights','cutoff','eligible_counts'):assert np.array_equal(pt[k],first[k]),k
        first=pt
    truth.save_truth(pt,OUT/f'pilot-{n}')
    forecast=2*load_pilot*(n-pilot_n)/pilot_n+4*times[-1]*(n/pilot_n)*(len(qx)/len(cal))+180;bound=r['truth_seconds']
    record(OUT/f'{n}-source-cost.json',dict(status='admitted' if forecast<bound-(time.monotonic()-start) else 'resource_limited',registration=bind(REG),pilot_reference_rows=pilot_n,pilot_query_rows=len(cal),load_pilot_seconds=load_pilot,cold_warm_truth_seconds=times,forecast_remaining_seconds=forecast,bound_seconds=bound,
        formula='2*pilotrawload*(n-pilotN)/pilotN+4*warmcal256truth*(n/pilotN)*(2048/256)+180; sameforcedstreamingbackend. Cold/pilot alreadycharged.',created_utc=now()))
    assert forecast<bound-(time.monotonic()-start)
    load_remaining=load(np.arange(pilot_n,n));tick=time.monotonic();value=build_truth_gpu(qx,rx,qi,ref.ids,'cosine',max_resident_reference_bytes=0);truth_s=time.monotonic()-tick;target=OUT/f'truth-{n}';truth.save_truth(value,target)
    original=observed_training.load_truth(checked(r['inputs']['small_truth' if n==1000000 else 'current_truth']).parent);pca=canonical_subtruth(original,positions,qi);pca_dir=OUT/f'pca-truth-{n}';truth.save_truth(pca,pca_dir)
    assert value['reference_ids_sha256']==pca['reference_ids_sha256'] and value['query_ids_sha256']==pca['query_ids_sha256']
    common=np.empty(len(qi),np.float64)
    for i in range(len(qi)):
        a,b=value['offsets'][i:i+2];c,d=pca['offsets'][i:i+2];raw={int(k):float(w) for k,w in zip(value['ids'][a:b],value['weights'][a:b])};common[i]=sum(min(raw.get(int(k),0),float(w)) for k,w in zip(pca['ids'][c:d],pca['weights'][c:d]))/15
    assert np.all((common>=0)&(common<=1+1e-12));path=OUT/f'{n}-source-overlap.npz';np.savez_compressed(path,query_ids=qi,query_families=roles['query_families'][positions],common_fractional_mass=common)
    record(OUT/f'{n}-source.json',dict(status='complete',registration=bind(REG),references=n,queries=len(qi),raw_truth=bind(target/'truth.json'),pca_truth=bind(pca_dir/'truth.json'),per_query=bind(path),source_bindings=source.source_bindings,raw_query_sha256=fine.atlas.sha_bytes(qx),reference_stream_sha256=digest.hexdigest(),
        reference_ids_sha256=truth.array_sha256(np.asarray(ref.ids,np.int64)),query_ids_sha256=truth.array_sha256(qi),raw_dimensions=1536,pca_dimensions=768,source_read_seconds=load_pilot+load_remaining,truth_seconds=truth_s,
        common_mass_development=profiles.mean_intervals(common[:1024,None],roles['query_families'][positions[:1024]]),common_mass_quantiles=np.quantile(common[:1024],[0,.05,.1,.5,.9,.95,1]).tolist(),
        interpretation='Sharedfractional source15targetmass describesneighborhoodchange; notirrecoverableinformationloss, not asemantictruth orupperboundonallPCAtrainedmaps.',
        memory_scope='Rawreferences andqueries inRAMonly; no newembedding cache. Source/PCAqueryverification andduplicatepilot observations arecharged executionvalidation, notresearchreplication.',elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()

def map_data(model):
    r=registry();m=r['maps'][model];path=Path(m['projection_path'])
    if not path.exists():return None
    p=read(path);assert p['status']=='complete';assert p['registration']==m['scientific_registration'];arrays=np.load(checked(p['arrays']));qm=arrays['queries_'+m['key']];rm=arrays['reference_'+m['key']]
    if model=='overview':qo=np.zeros(len(qm),np.uint8);ro=np.zeros(len(rm),np.uint8)
    elif m['owners']=='projection':qo=arrays['query_owner'];ro=arrays['reference_owner']
    else:
        state=np.load(checked(read(m['owner_prepare'])['state']));qo=state['query_owner'];ro=state['reference_owner']
    return qm,rm,qo,ro,bind(path)

def score(n,model):
    n=int(n);start=time.monotonic();r,roles,q,pos,positions=role_arrays();tag=str(n)+'-'+model;loaded=map_data(model);source_record=OUT/f'{n}-source.json'
    if loaded is None or not source_record.exists():
        record(OUT/(tag+'-attempt.json'),dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason='No validregisteredmapprojection orrawsource truth afterterminalattempt',completed_utc=now()));return
    fullqm,fullrm,fullqo,fullro,projection=loaded;qm=fullqm[positions];rm=fullrm[:n];qo=fullqo[positions];ro=fullro[:n];qi=np.asarray(roles['query_ids'][positions],np.int64);ri=np.asarray(roles['reference_ids'][:n],np.int64)
    tr=observed_training.load_truth(checked(read(source_record)['raw_truth']).parent);cal=np.arange(1024,2048);witness=np.asarray([cal[qo[cal]==label][0] for label in np.unique(qo[cal])]);pilot=np.unique(np.r_[np.arange(1024,1280),witness]);tick=time.monotonic();v=ranker.partitioned_score(qm[pilot],rm,qi[pilot],ri,canonical_subtruth(tr,pilot,qi[pilot]),qo[pilot],ro);pilot_s=time.monotonic()-tick
    ix=np.searchsorted(pilot,witness);oracle=ranker.independent_oracle(qm[witness],rm,qi[witness],ri,canonical_subtruth(tr,witness,qi[witness]),qo[witness],ro,profiles.subset(v,ix));forecast=4*pilot_s*1024/len(pilot)+60;bound=600 if n==1000000 else 1800
    record(OUT/(tag+'-cost.json'),dict(status='admitted' if forecast<bound-(time.monotonic()-start) else 'resource_limited',registration=bind(REG),pilot_rows=len(pilot),pilot_seconds=pilot_s,forecast_remaining_seconds=forecast,bound_seconds=bound,independent_fullreference_calibration_oracle=oracle,formula='4*pilotseconds*1024/pilotrows+60',created_utc=now()));assert forecast<bound-(time.monotonic()-start)
    use=canonical_subtruth(tr,np.arange(1024),qi[:1024]);tick=time.monotonic();v=ranker.partitioned_score(qm[:1024],rm,qi[:1024],ri,use,qo[:1024],ro);rank_s=time.monotonic()-tick
    source=sources.Source('monet');assert source.source_bindings==r['source_bindings'] and bind(source.role_path)==r['inputs']['source_roles'];ref=source.role('reference_clean',n);top=v['map_top15_reference_positions'];assert (top>=0).all();selected,inv=np.unique(top,return_inverse=True);rx=raw_rows(source,ref.rows[selected]);qx=raw_rows(source,q['source_rows'][pos[positions[:1024]]]);lookup=inv.reshape(top.shape);excess=np.empty(top.shape,np.float64)
    for i in range(1024):excess[i]=np.maximum(np.asarray(truth.source_distances(qx[i],rx[lookup[i]],'cosine'),np.float64)-float(use['cutoff'][i]),0)
    v.update(top15_source_distance_excess=excess,inverse_budget=profiles.inverse_budgets(v));cohort=np.load(checked(read(checked(r['inputs']['cohort_projection']))['arrays']));add_metadata(v,roles,positions[:1024],cohort);v['eligible_owner']=qo[:1024]
    density=[]
    for label in np.unique(ro):
        z=np.asarray(rm[ro==label],np.float64);_,counts=np.unique(z,axis=0,return_counts=True);density.append(dict(window=int(label),rows=len(z),rms_radius=float(np.sqrt(np.square(z-z.mean(0)).sum(1).mean())),unique_coordinates=len(counts),collision_rows=int(counts[counts>1].sum()),largest_collision=int(counts.max())))
    path=OUT/(tag+'.npz');np.savez_compressed(path,**{k:a for k,a in v.items() if isinstance(a,np.ndarray)})
    record(OUT/(tag+'.json'),dict(status='complete',registration=bind(REG),model=model,references=n,queries=1024,projection=projection,per_query=bind(path),groups=groups(v),density=density,truth_manifest=read(source_record)['raw_truth'],rank_seconds=rank_s,
        validity='Exactregisteredmap/source/query IDs; unchangedcoordinatesandeligibility. Fullreferencecalibrationdenseoracle atrepresentedowners; sameexactFP64maprankkernel.',mechanism='Onlysource-neighbor targetdefinitionchangesfromPCA768tooriginalDINO1536. Mapcoordinates andPCA-basedrouting/insertion remainfrozen.',
        utility='Fullquality/tail/coverage/source-excess/inverse/collision/payloadprofiles. Originalembeddingfidelity isnotsemanticrelevance. No cross-source comparison ofsource-excessscales.',uncertainty='Conditional2000familybootstrap on1024exposedfamilies/fixedmaps; nofit/drawconfirmation.',promotion='Not assessed',elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    record(OUT/(tag+'-attempt.json'),dict(status='complete',scientific_status='complete',registration=bind(REG),profile=bind(OUT/(tag+'.json')),completed_utc=now()));source.close()

def compare(n):
    n=int(n);r=registry();data={};bindings={};missing=[];comparisons=[]
    for model in MODELS:
        for rep,path in [('raw',OUT/(str(n)+'-'+model+'.json')),('pca',Path(r['maps'][model]['pca_profiles'][str(n)]))]:
            if not path.exists():missing.append(dict(model=model,representation=rep));continue
            v=read(path);assert v['status']=='complete';data[rep+'_'+model]=dict(np.load(checked(v['per_query'])));bindings[rep+'_'+model]=bind(path)
    contrasts=[('target_definition_'+m,{'raw_'+m:1,'pca_'+m:-1}) for m in MODELS]
    pairs=[('owner16_d2','owner16_d3','dimension_owner16'),('owner64_d2','owner64_d3','dimension_owner64'),('owner16_d2','owner64_d2','partition_d2'),('owner16_d3','owner64_d3','partition_d3')]
    contrasts += [(rep+'_'+name,{rep+'_'+a:-1,rep+'_'+b:1}) for rep in ('raw','pca') for a,b,name in pairs]
    contrasts += [('target_space_interaction_'+name,{'raw_'+a:-1,'raw_'+b:1,'pca_'+a:1,'pca_'+b:-1}) for a,b,name in pairs]
    for name,coefs in contrasts:
        absent=[key for key in coefs if key not in data]
        if absent:missing.append(dict(contrast=name,missing=absent));continue
        first=data[next(iter(coefs))];cross=len({key.split('_',1)[0] for key in coefs})>1
        for key in coefs:pair(first,data[key],same_truth=not cross,same_coverage=False)
        # Distance-excess scales differ by representation. Omit that feature
        # from cross-space arithmetic instead of implying a common unit.
        names=feature_names(first);keep=np.asarray([i for i,x in enumerate(names) if x!='mean_source_excess'])
        values=sum(c*features(data[k])[:,keep] for k,c in coefs.items());g=profiles.mean_intervals(values,first['query_families']);ci=np.asarray(g['ci95_percentile'])
        comparisons.append(dict(name=name,coefficients=coefs,inputs={k:bindings[k] for k in coefs},feature_names=[names[i] for i in keep],paired=g,
            useful_frontier=None if cross else dict(useful_B15=bool(ci[0,0]>.005),B2000_guard=bool(ci[2,0]>=-.005),zero_B15_guard=bool(ci[6,1]<=.01))))
    record(OUT/f'{n}-contrasts.json',dict(status='complete',registration=bind(REG),references=n,comparisons=comparisons,unavailable=missing,scientific_status='partial' if missing else 'complete',
        scope='Source-targetdefinition andmap-effect sensitivity, not newfit. Currenttargets atbothpopulations; no rawfixed-old-targetcrowding decomposition. Source-excessomittedfromcross-space differences. Conditionalfixedfitfamilyintervals; no promotion.',completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
