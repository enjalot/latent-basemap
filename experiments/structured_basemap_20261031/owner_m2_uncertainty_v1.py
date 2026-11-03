"""Frozen M2 shared5000 family draws and separate7-endpoint retention families."""
from pathlib import Path
import sys,time,traceback,hashlib
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_p1_profiles_v1 import unbundle
from .owner_m2_profiles_v1 import cohort_masks


def interval(point,replicates,alpha=.05):
    a=np.asarray(replicates,np.float64);p=np.asarray(point,np.float64)
    valid=np.isfinite(a);ok=valid.all(axis=0);bounds=np.full((2,*p.shape),np.nan)
    if p.ndim==0:
        if bool(ok) and np.isfinite(p):bounds=np.quantile(a,[alpha/2,1-alpha/2],method='linear')
    else:
        if ok.any():bounds[:,ok]=np.quantile(a[:,ok],[alpha/2,1-alpha/2],axis=0,method='linear')
    def clean(x):
        v=np.asarray(x)
        if v.ndim==0:return float(v) if np.isfinite(v) else None
        return [clean(y) for y in v]
    return dict(point=clean(p),lower=clean(bounds[0]),upper=clean(bounds[1]),attempted=len(a),invalid_replicates=clean((~valid).sum(axis=0)),alpha=alpha,quantile='NumPylinear; invalidreplicates leaveaffectedintervalunresolved, neverdrop')


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);start=time.monotonic();guard=threadpool_limits(1)
    try:
        science=read(checked(spec['scientific']));result=read(spec['profiles_result'])['result'];source=read(spec['source_result'])['result'];cohorts=read(spec['cohorts_result'])['result'];truth=unbundle(read(spec['truth_result'])['result']['truth'])
        families=np.load(checked(source['roles']['query']['families']),allow_pickle=False).astype(np.int64)
        if len(families)!=4096 or len(np.unique(families))!=4096:raise ValueError('Frozen4096 onequery/family roster required')
        order=np.argsort(families,kind='stable');rng=np.random.Generator(np.random.PCG64(43));counts=np.zeros((5000,4096),np.uint16);digest=hashlib.sha256()
        for i in range(5000):
            draw=rng.integers(0,4096,size=4096,dtype=np.int64);digest.update(draw.astype('<i8',copy=False).tobytes());counts[i]=np.bincount(draw,minlength=4096)
        np.save(out/'retained/family-counts.npy',counts,allow_pickle=False);weights=counts.astype(np.float64)/4096
        profiles={name:unbundle(record['profile']) for name,record in result['profiles'].items()}
        for name,p in profiles.items():
            for key in ('recall','coverage','eligible_reference_count'):
                if not np.isfinite(p[key]).all():raise ValueError('Nonfinite scoredvalue '+name+'/'+key)
        scalar={};replicates={};points={}
        for name,p in profiles.items():
            values=np.column_stack((p['recall'],p['recall'][:,0]==0,p['coverage'],p['coverage']==0,p['eligible_reference_count']))
            points[name]=values.mean(axis=0);replicates[name]=weights@values[order]
            scalar[name]=interval(points[name],replicates[name]);np.save(out/'retained'/(name+'-replicates.npy'),replicates[name],allow_pickle=False)
        primary={};diagnostics={}
        def contrast(a,b,primary=False):
            point=points[a][:7]-points[b][:7];samples=replicates[a][:,:7]-replicates[b][:,:7]
            record=dict(candidate=a,control=b,endpoints=['R15','R250','R2000','R100','R1000','R10000','zeroR15'],marginal95=interval(point,samples))
            if primary:record['retention7']=interval(point,samples,alpha=.05/7)
            # Ratio of paired means, denominator is comparator eligible-but-missed B15.
            da=points[a][7]-points[a][0];db=points[b][7]-points[b][0]
            ra=replicates[a][:,7]-replicates[a][:,0];rb=replicates[b][:,7]-replicates[b][:,0]
            with np.errstate(divide='ignore',invalid='ignore'):ratio=(rb-ra)/rb
            record['eligible_missed_relative_reduction_B15']=interval((db-da)/db if db>0 else np.nan,ratio)
            return record
        for a,b in science['contrasts']['primary']:
            primary[a+'--minus--'+b]=contrast(a,b,True)
        for kind in ('diagnostic_geometry','learning'):
            for a,b in science['contrasts'][kind]:diagnostics[kind+':'+a+'--minus--'+b]=contrast(a,b)
        for level in (1,2,3):diagnostics[f'rootutility:C-level{level}-final--minus--root-all']=contrast(f'C-level{level}-final','root-all')
        cohort_contrasts={}
        for key,record in primary.items():
            a,b=record['candidate'],record['control'];p=profiles[a];masks=cohort_masks(p,truth,cohorts,'RQ',2);entries={}
            values=np.column_stack((p['recall']-profiles[b]['recall'],(p['recall'][:,0]==0).astype(float)-(profiles[b]['recall'][:,0]==0)))
            for name,mask in masks.items():
                n=int(mask.sum());entry=dict(queries=n,scope='Descriptive marginal95 sharedfamilydraw conditionalcohort; noprimarygate/nojointclaim')
                if n:
                    point=values[mask].mean(axis=0)
                    if n>=32:
                        sortedmask=mask[order];denom=weights@sortedmask.astype(float)
                        with np.errstate(divide='ignore',invalid='ignore'):draws=(weights[:,sortedmask]@values[order[sortedmask]])/denom[:,None]
                        entry['marginal95']=interval(point,draws)
                    else:entry['point']=point.tolist();entry['interval']='N<32 pointonly'
                entries[name]=entry
            cohort_contrasts[key]=entries
        routes={};mapping={**{f'RQ{l}':f'restricted-root-level{l}-final' for l in (1,2,3)},**{f'URT{l}':f'URT-level{l}-root' for l in (1,2,3)},'H0d4':'H0-depth4-root','H0d8':'H0-depth8-root'}
        for left,right in science['contrasts']['routing']:
            a,b=mapping[left],mapping[right];pa,pb=points[a],points[b];ra,rb=replicates[a],replicates[b]
            denominator=1-pb[7]
            with np.errstate(divide='ignore',invalid='ignore'):
                excluded=(ra[:,7]-rb[:,7])/(1-rb[:,7]);payload=ra[:,9]/rb[:,9]
            ratio=(pa[7]-pb[7])/denominator if denominator>0 else np.nan;meanratio=pa[9]/pb[9] if pb[9]>0 else np.nan
            p95a=np.quantile(profiles[a]['eligible_reference_count'],.95,method='linear');p95b=np.quantile(profiles[b]['eligible_reference_count'],.95,method='linear');p95ratio=p95a/p95b if p95b>0 else None
            routes[left+'--minus--'+right]=dict(excluded_mass_relative_reduction=interval(ratio,excluded),mean_payload_ratio=interval(meanratio,payload),zeroC_difference=interval(pa[8]-pb[8],ra[:,8]-rb[:,8]),p95_payload_ratio=p95ratio,
                point_screen_pass=bool(np.isfinite(ratio) and ratio>=.1 and np.isfinite(meanratio) and meanratio<=1.1 and p95ratio is not None and p95ratio<=1.2 and pa[8]-pb[8]<=.005),scope='Separate descriptive routing screen; doesnotveto mandatoryheadcontrasts. p95payload ratio is pointonly.')
        gates={}
        for key,record in primary.items():
            b=record['control'];point=record['marginal95']['point'];lower=record['marginal95']['lower'];ret=record['retention7'];parts={}
            if b.startswith('U-'):
                parts=dict(B15_point_min=point[0]>=.005,B15_lower_positive=lower[0]>0,all6_retention=all(v>=-.005 for v in ret['lower'][:6]),zeroR_retention=ret['upper'][6]<=.01,eligible_missed_reduction=record['eligible_missed_relative_reduction_B15']['point'] is not None and record['eligible_missed_relative_reduction_B15']['point']>=.1)
            elif b.startswith('A-'):
                parts=dict(all6_retention=all(v>-.005 for v in ret['lower'][:6]),zeroR_retention=ret['upper'][6]<=.01,actual_incremental_head_storage='pending complete packed state accounting')
            else:parts=dict(B15_point_min=point[0]>=.005,B15_lower_positive=lower[0]>0,all6_retention=all(v>-.005 for v in ret['lower'][:6]),zeroR_retention=ret['upper'][6]<=.01)
            gates[key]=dict(parts=parts,status='passed' if all(v is True for v in parts.values()) else ('not_met' if any(v is False for v in parts.values()) else 'unresolved'),interpretation='Failed gate is narrow tested comparison, not family rejection or proof ofharm.')
        write(out/'result.json',dict(status='complete',result=dict(scientific=spec['scientific'],profiles=bind(spec['profiles_result']),stream=dict(seed=43,generator='NumPyPCG64',replicates=5000,queries=4096,ordering='sortedfamilyIDs,replicate-major',draw_int64_le_sha256=digest.hexdigest(),counts=bind(out/'retained/family-counts.npy')),statistics_endpoints=['R15','R250','R2000','R100','R1000','R10000','zeroR15','coverage','zeroC','meanpayload'],absolute=scalar,primary=primary,diagnostic=diagnostics,primary_cohorts=cohort_contrasts,routing=routes,gates=gates,scope='Exploratory exposed4096families conditionalonsinglefit/seed/books/support; no protectedconfirmation or seedrobustness. Eachprimaryretentionfamily separately7-endpointBonferroni, all diagnosticintervals marginal.'),elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise
if __name__=='__main__':main(sys.argv[1])
