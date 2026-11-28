"""Per-checkpoint original event exposure and frozen-prototype responsibility."""
from pathlib import Path
import gc,hashlib,math,sys,time,traceback
from .durable_common import bind,checked,read,write


def cpu(spec,out,np,torch):
    from .owner_r4_assets_v1 import save_array
    from .architecture_tail_profiles_v1 import distribution
    source=read(checked(spec['source_result']))['result'];fit=read(spec['fit_result'])['result'];cohorts=read(spec['cohort_result'])['result'];science=read(checked(spec['scientific']));roles=read(checked(science['source_identity']['roles']));records={}
    def load(b,mmap=None):return np.load(checked(b),mmap_mode=mmap,allow_pickle=False)
    ids=load(source['roles']['ids']);families=load(source['roles']['families']);original=load(roles['records']['train_A_1000000']['ids'])
    if not np.array_equal(ids,original):raise ValueError('Training exposure rows differ from original role/region order')
    regions=load(cohorts['training_regions']);left=load(source['graph_arrays']['left'],'r');right=load(source['graph_arrays']['right'],'r');weight=load(source['graph_arrays']['weight'],'r');incident=np.zeros(1000000,np.bool_);incident[left]=True;incident[right]=True;weight_total=math.fsum(float(v) for v in weight);deciles=np.quantile(weight,[i/10 for i in range(1,10)],method='linear');decile=np.searchsorted(deciles,weight,side='right');family_ids,finverse=np.unique(families,return_inverse=True);parent_weight_mass=np.bincount(decile,weights=weight.astype(np.float64),minlength=10);parent_counts=np.bincount(decile,minlength=10)
    for update in (81920,163840):
        record=read(checked(fit['exports'][str(update)]['exposure']));counts={k:load(v) for k,v in record['arrays'].items()};edge=counts['edge_rows'];seen=edge>0;positive_seen=(counts['positive_left']+counts['positive_right'])>0;fraction_endpoints=float(np.sum(positive_seen&incident)/np.sum(incident));fraction_mass=math.fsum(float(v) for v in weight[seen])/weight_total
        key=(np.minimum(left[seen],right[seen]).astype(np.uint64)<<np.uint64(32))|np.maximum(left[seen],right[seen]).astype(np.uint64);key.sort();unordered=int(1+np.count_nonzero(key[1:]!=key[:-1])) if len(key) else 0;del key
        if int(edge.sum(dtype=np.uint64))!=update*1638 or int(counts['negative_anchor'].sum(dtype=np.uint64))!=update*14746 or int(counts['endpoint_occurrences'].sum(dtype=np.uint64))!=update*32768:raise ValueError('Original accepted event totals differ')
        endpoint={};family_arrays={}
        for name,c in counts.items():
            if name=='edge_rows':continue
            sums=np.zeros(len(family_ids),np.uint64);np.add.at(sums,finverse,c.astype(np.uint64));family_arrays[name]=save_array(out/'retained'/f'u{update}-family-{name}.npy',sums);cohort_sums=np.zeros(64,np.uint64);np.add.at(cohort_sums,regions.astype(np.int64),c.astype(np.uint64));endpoint[name]=dict(repeated_total=int(c.sum(dtype=np.uint64)),ever_seen_rows=int((c>0).sum()),ever_seen_families=int((sums>0).sum()),training_row_count_distribution=distribution(c.astype(np.float64)),source_region_repeated=cohort_sums.tolist(),source_region_seen_rows=np.bincount(regions[c>0],minlength=64).tolist())
        repeated_weight=math.fsum(float(w)*int(c) for w,c in zip(weight,edge));counts_decile=np.zeros(10,np.uint64);np.add.at(counts_decile,decile,edge.astype(np.uint64));weighted_decile=np.bincount(decile,weights=weight.astype(np.float64)*edge,minlength=10)
        records[str(update)]=dict(exposure=fit['exports'][str(update)]['exposure'],attempted_updates=record['attempted'],successful_updates=update,event_chain=record['event_chain'],graph=dict(original_directed_rows=len(edge),seen_directed_rows=int(seen.sum()),seen_unordered_positive_pairs=unordered,ever_seen_original_edge_weight_mass=math.fsum(float(v) for v in weight[seen]),total_original_edge_weight_mass=weight_total,seen_weight_fraction=fraction_mass,repeated_weighted_exposure=repeated_weight,weight_deciles=dict(cutpoints=deciles.tolist(),equality='upperbin; tiedweightsmayleaveemptybins; allbinsretained',original_rows=parent_counts.tolist(),original_weight_mass=parent_weight_mass.tolist(),seen_rows=np.bincount(decile[seen],minlength=10).tolist(),repeated_events=counts_decile.tolist(),repeated_weighted_exposure=weighted_decile.tolist())),positive_incident_rows=int(incident.sum()),positive_ever_seen_incident_rows=int((positive_seen&incident).sum()),positive_incident_fraction=fraction_endpoints,validity_exposure_floors=dict(positive_incident_at_least95pct=fraction_endpoints>=.95,graph_weight_at_least95pct=fraction_mass>=.95),endpoint_counts=endpoint,family_arrays=family_arrays,negative_distinct_pairs=dict(status='unmeasured',reason='Exact distinctnegativepair inventory notpartofboundedroster; repeated counts are not substituted.'))
        write(out/'progress.json',dict(completed_checkpoints=list(records)));del counts;gc.collect()
    # Authenticate the complete accepted tape and retain its first/last witness.
    chain='0'*64;first=last=None;n=0
    import json
    with open(checked(fit['event_tape'])) as f:
        for line in f:
            row=json.loads(line);n+=1;chain=hashlib.sha256(bytes.fromhex(chain)+bytes.fromhex(row['event_sha256'])).hexdigest()
            if row['update']!=n or row['chain']!=chain:raise ValueError('Accepted event chain is not contiguous/authentic')
            if first is None:first=row
            last=row
            if n in (81920,163840) and records[str(n)]['event_chain']!=chain:raise ValueError('Checkpoint event witness differs')
    if n!=163840 or chain!=fit['event_chain']:raise ValueError('Incomplete final tape')
    for m in (left,right,weight):m._mmap.close()
    return dict(dataset=source['dataset'],checkpoints=records,family_ids=save_array(out/'retained/family-IDs.npy',family_ids),fit=bind(spec['fit_result']),source=spec['source_result'],cohorts=bind(spec['cohort_result']),event_tape=dict(binding=fit['event_tape'],accepted_updates=n,first=first,last=last,chain=chain,paired_arms_share_identical_events=True),source_preparation_visits=dict(farthest_first_candidate_pool=16384,temperature_calibration_rows=1024,prototypes=128,source=spec['source_result'],scope='Additional preprocessingvisits withinoriginalA1Munion, notnewindependentexamples. Initializer andqualificationcosts retainedseparately.'),fitting_union=dict(new_direct_source_rows=1000000,neural_teacher=None,upstream_encoder_and_source_PCA_exposure='Inherited/unknown beyond bound source manifest; not claimedindependentunseenvalidation.'),interpretation='Exactwithin-support eventexposure; floors do not certifyconvergence, semanticcoverage or useful maps. No protectedroles ornew relationships.')


def responsibilities(spec,out,np,torch):
    from . import p3_stable_field_v1 as model
    from .owner_r4_assets_v1 import save_array
    source=read(checked(spec['source_result']))['result'];fit=read(spec['fit_result'])['result'];cache=read(checked(spec['source_cache_record']));temperature=torch.from_numpy(np.load(checked(source['source']['temperatures']),allow_pickle=False)).to('cuda:0');distance=np.load(checked(cache['cache']),mmap_mode='r',allow_pickle=False);hist={};records={};started=time.monotonic()
    for update in (81920,163840):
        record=read(checked(fit['exports'][str(update)]['exposure']));hist[update]={k:np.load(checked(record['arrays'][k]),allow_pickle=False) for k in ('forward_unique','endpoint_occurrences')};hist[update]['distinct_ever_forward']=(hist[update]['forward_unique']>0).astype(np.uint32);records[str(update)]={str(m):{name:dict(omega=np.zeros(m,np.float64),fractional_argmax=np.zeros(m,np.float64)) for name in hist[update]} for m in (16,64,128)}
    with torch.no_grad():
        for first in range(0,1000000,4096):
            last=min(first+4096,1000000);d=torch.from_numpy(np.array(distance[first:last],copy=True)).to('cuda:0')
            with model.batch_checks():_,weights=model.source_features(d,d.new_tensor(1.),temperature)
            for m,w in zip((16,64,128),weights):
                wide=w.double();arg=(w==w.max(dim=1,keepdim=True).values).double();arg=arg/arg.sum(1,keepdim=True)
                for update in (81920,163840):
                    names=list(hist[update]);counts=torch.from_numpy(np.column_stack([hist[update][name][first:last] for name in names]).astype(np.float64)).to('cuda:0');om=(wide.T@counts).cpu().numpy();am=(arg.T@counts).cpu().numpy()
                    for col,name in enumerate(names):records[str(update)][str(m)][name]['omega']+=om[:,col];records[str(update)][str(m)][name]['fractional_argmax']+=am[:,col]
            if first%65536==0:write(out/'progress.json',dict(completed_rows=last,required_rows=1000000,elapsed_seconds=time.monotonic()-started))
    distance._mmap.close();saved={}
    for update,levels in records.items():
        saved[update]={}
        for level,views in levels.items():
            saved[update][level]={}
            for name,values in views.items():
                total=int(hist[int(update)][name].sum(dtype=np.uint64));saved[update][level][name]=dict(total_visits=total,arrays={k:save_array(out/'retained'/f'u{update}-m{level}-{name}-{k}.npy',v) for k,v in values.items()},omega_sum=float(values['omega'].sum()),argmax_sum=float(values['fractional_argmax'].sum()),omega_sum_minus_total=float(values['omega'].sum()-total),argmax_sum_minus_total=float(values['fractional_argmax'].sum()-total),omega_values=values['omega'].tolist(),fractional_argmax_values=values['fractional_argmax'].tolist())
    return dict(dataset=source['dataset'],fit=bind(spec['fit_result']),source=spec['source_result'],cache=spec['source_cache_record'],responsibility=saved,arithmetic='ActualfrozenFP32CUDA source_features(distances,temperatures), identicaloriginalcache. Omegaindependentofbeta/modelstate; beta1usedonlyfordiscardeddelta. FP64matrixsumswithin4096chunks, ascendingCPUFP64chunks. ActualFP32argmaxtiesfractionallysplit; no renormalizationofcapturedomega.',counting='forward_unique countsonevisitperrecordperacceptedupdate; endpoint_occurrences countsallrepeatedeventendpoints. distinct_ever_forward isadditionalonce-per-recordsummary. SameorderedtapeappliestobothL/S; do notdoublechargeproducer.',interpretation='Floor mass anddiffuse responsibilityarenotmeaningful-localcoverage guarantees; these areexposurediagnostics, notqualitygates.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);start=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=globals()[spec['mode']](spec,out,np,torch);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
