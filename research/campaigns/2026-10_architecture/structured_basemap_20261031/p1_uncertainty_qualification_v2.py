"""UNEXECUTED synthetic fixtures for fixed P1 bootstrap arithmetic.

No profile/model/source datasets are opened. An admitted caller controls the
whole numerical lifetime; fixture records are not scientific uncertainty.
"""
import json
import math
import time
from pathlib import Path
import numpy as np

from . import p1_uncertainty_v2 as subject
from .durable_common import bind,immutable


def require(condition,message):
    if not condition:raise AssertionError(message)


def panels():
    clean=dict(query_ids=np.arange(2048,dtype=np.int64),families=np.arange(100000,102048,dtype=np.int64))
    fitted=dict(query_ids=np.arange(10000,10512,dtype=np.int64),families=np.arange(200000,200512,dtype=np.int64))
    return dict(clean=clean,fitted=fitted,unseen_fitted={k:v[:512].copy() for k,v in clean.items()})


def prefix(batch_rows):
    stream=subject.FamilyDraws(panels(),batch_rows=batch_rows);iterator=stream.batches();blocks=[]
    for _ in range(512//batch_rows):blocks.append(next(iterator)[1])
    combined={name:np.concatenate([b[name] for b in blocks]) for name in blocks[0]}
    return combined,stream,iterator


def run_fixture_suite(output):
    output=Path(output)
    if output.exists():raise ValueError('Fresh fixture output required')
    output.mkdir(parents=True,exist_ok=False);started=time.monotonic();checks=[]
    one,s1,i1=prefix(256);two,s2,i2=prefix(128)
    for panel,size in [('clean',2048),('unseen_fitted',512),('fitted',512)]:
        require(np.array_equal(one[panel],two[panel]),'Chunk-dependent paired family draws')
        require(np.all(one[panel].sum(1)==size),'Bootstrap panel size changed')
    require(np.array_equal(one['clean'][:,:512],one['unseen_fitted']),'Shared families not paired across panels')
    a=s1.record();b=s2.record()
    require(a['generated_replicates']==b['generated_replicates']==512<subject.RESAMPLES,'Prefix claimed complete resampling')
    require(a['draws_sha256']==b['draws_sha256'] and a['final_state']==b['final_state'],'Draw/state provenance differs')
    try:next(s1.batches())
    except RuntimeError:pass
    else:raise AssertionError('Implicit second draw stream accepted')
    malformed=panels();malformed['fitted']['families'][0]=malformed['clean']['families'][0]
    try:subject.FamilyDraws(malformed,batch_rows=1)
    except ValueError:pass
    else:raise AssertionError('Unexpected family overlap accepted')
    malformed=panels();malformed['unseen_fitted']['query_ids'][0]=99999
    try:subject.FamilyDraws(malformed,batch_rows=1)
    except ValueError:pass
    else:raise AssertionError('Shared identity mismatch accepted')
    checks.append(dict(name='paired_strata_chunk_invariance_and_identity_guards',status='passed',prefix_replicates=512,draws_sha256=a['draws_sha256']))
    del one,two,s1,s2,i1,i2

    coverage=np.asarray([.25,.5,.625,.75])
    fractions=np.asarray([0,.125,.25,.5,.75,1])
    p=dict(coverage=coverage,recall=coverage[:,None]*fractions,eligible_reference_count=np.asarray([1,3,7,11],np.int64))
    counts=np.asarray([[1,1,1,1],[0,0,2,2],[3,1,0,0]],np.int32)
    actual=subject.profile_statistics(p,counts);expected=[]
    for row in counts:
        ids=[j for j,count in enumerate(row) for _ in range(int(count))]
        payload=sorted(int(p['eligible_reference_count'][j]) for j in ids)
        expected.append([sum(float(coverage[j]) for j in ids)/4,
            *[sum(float(p['recall'][j,k]) for j in ids)/4 for k in range(6)],
            *[sum(p['recall'][j,k]==0 for j in ids)/4 for k in range(6)],
            sum(payload)/4,payload[math.ceil(.95*4)-1],payload[math.ceil(.99*4)-1]])
    require(np.array_equal(actual,expected),'Repeated-family scalar statistic oracle differs')
    point=subject.profile_statistics(p)
    require(np.array_equal(point,actual[:1]),'Point estimate differs from unit family weights')
    changed=dict(p,coverage=coverage+.125,recall=(coverage+.125)[:,None]*fractions,
        eligible_reference_count=np.asarray([2,6,14,22],np.int64))
    changed['recall'][0,0]=.03125;changed['recall'][1,1]=0
    candidate=subject.profile_statistics(changed,counts);block=subject.absolute_statistics(candidate,actual)
    require(np.array_equal(block[:,0],np.full(3,.125)),'Coverage contrast sign/order')
    require(np.array_equal(block[:,1],1-actual[:,0]),'Relative denominator is not control excluded mass')
    require(np.array_equal(block[:,14:17],np.full((3,3),2.)),'Payload ratio orientation')
    expected_contrasts=[]
    for row,base in zip(counts,expected):
        ids=[j for j,count in enumerate(row) for _ in range(int(count))]
        payload=sorted(int(changed['eligible_reference_count'][j]) for j in ids)
        cand=[sum(float(changed['coverage'][j]) for j in ids)/4,
            *[sum(float(changed['recall'][j,k]) for j in ids)/4 for k in range(6)],
            *[sum(changed['recall'][j,k]==0 for j in ids)/4 for k in range(6)],
            sum(payload)/4,payload[math.ceil(.95*4)-1],payload[math.ceil(.99*4)-1]]
        expected_contrasts.append([cand[0]-base[0],1-base[0],
            *[cand[j]-base[j] for j in range(1,13)],*[cand[j]/base[j] for j in range(13,16)]])
    require(np.array_equal(block,expected_contrasts),'All17 absolute scalar endpoints differ')
    require(np.any(block[:,2:8]!=0) and np.any(block[:,8:14]!=0),'Recall/zero difference witnesses absent')
    zero=actual.copy();zero[:,13:16]=0
    require(np.isnan(subject.absolute_statistics(candidate,zero)[:,14:17]).all(),'Undefined payload ratio silently filled')
    checks.append(dict(name='expanded_family_statistic_and_payload_ratio_oracles',status='passed'))

    n=subject.RESAMPLES;point=np.asarray([.125,.5,0.]);reps=np.broadcast_to(point,(n,3)).copy()
    signs=np.where(np.arange(n)%2==0,-1.,1.)
    reps[:,0]+=.25*signs;reps[:,1]-=.125*signs
    report=subject.simultaneous_interval(point,reps,block_count=94)
    expected_sd=[math.sqrt(n*.25**2/(n-1)),math.sqrt(n*.125**2/(n-1)),0.]
    require(report['status']=='computed' and np.allclose(report['sd'],expected_sd,rtol=0,atol=1e-15),'Sample ddof1 oracle')
    require(np.allclose(report['lower'],[-.125,.375,0],rtol=0,atol=1e-15),'Centered max-standardized lower oracle')
    require(np.allclose(report['upper'],[.375,.625,0],rtol=0,atol=1e-15),'Centered max-standardized upper oracle')
    require(report['critical_order_zero_based']==math.ceil((1-.025/94)*n)-1,'Prospective critical quantile changed')
    require(report['constant_endpoints']==[False,False,True] and report['lower'][0]<0,'Constant or no-clipping rule')
    bad=np.zeros((n,1));bad[:,0]=.5
    require(subject.simultaneous_interval(np.asarray([.25]),bad,block_count=94)['status']=='unresolved','Constant non-point replicas accepted')
    bad=reps.copy();bad[19,0]=np.nan
    missing=subject.simultaneous_interval(point,bad,block_count=94)
    require(missing['status']=='unresolved' and missing['nonfinite_replicate_count']==1,'Nonfinite replicate discarded')
    nonfinite_point=point.copy();nonfinite_point[0]=np.nan
    missing_point=subject.simultaneous_interval(nonfinite_point,reps,block_count=94)
    require(missing_point['status']=='unresolved' and missing_point['point'][0] is None,'Nonfinite point persistence')
    json.dumps(missing_point,allow_nan=False);json.dumps(missing,allow_nan=False)
    checks.append(dict(name='fixed_simultaneous_max_statistic_and_degeneracy',status='passed'))

    index=np.arange(n,dtype=np.int64);hetero_point=np.asarray([.125,.25,-.5])
    hetero=np.column_stack((.125+.125*(index%7-2)+index/2**20,
        .25+.0625*(index%11-3),-.5+.015625*(index%13-8))).astype(np.float64)
    means=[math.fsum(float(v) for v in hetero[:,j])/n for j in range(3)]
    sds=[math.sqrt(math.fsum((float(v)-means[j])**2 for v in hetero[:,j])/(n-1)) for j in range(3)]
    maxima=sorted(max(abs(float(hetero[i,j])-float(hetero_point[j]))/sds[j] for j in range(3)) for i in range(n))
    critical=maxima[math.ceil((1-.025/94)*n)-1]
    report=subject.simultaneous_interval(hetero_point,hetero,block_count=94)
    require(report['status']=='computed' and abs(report['critical']-critical)<1e-12,'Heterogeneous explicit max/sorted quantile oracle')
    lower=[float(hetero_point[j])-critical*sds[j] for j in range(3)]
    upper=[float(hetero_point[j])+critical*sds[j] for j in range(3)]
    require(np.allclose(report['lower'],lower,rtol=0,atol=1e-12) and np.allclose(report['upper'],upper,rtol=0,atol=1e-12),
        'Heterogeneous biased point-centered interval oracle')
    require(max(abs(means[j]-hetero_point[j]) for j in range(3))>.05,'Biased-centering witness absent')
    require(maxima[math.ceil(.95*n)-1]!=critical,'Wrong-quantile witness absent')
    checks.append(dict(name='heterogeneous_biased_max_statistic_oracle',status='passed'))
    layouts=[np.asfortranarray(hetero),np.ascontiguousarray(hetero.T).T]
    for layout in layouts:
        alternate=subject.simultaneous_interval(hetero_point,layout,block_count=94)
        require(alternate==report,'Canonical endpoint reduction depends on array layout')
    checks.append(dict(name='canonical_endpoint_reduction_layout_invariance',status='passed'))

    point=np.zeros(17,np.float64);point[:2]=[.05,.2];point[14:17]=1
    reps=np.broadcast_to(point,(n,17)).copy();reps[:,0]+=.025*signs
    absolute=subject.simultaneous_interval(point,reps,block_count=94)
    relative=subject.relative_interval(point,reps,absolute,block_count=18,absolute_block_count=94)
    require(relative['status']=='computed' and relative['qualification']['all_attempted_ratios_qualified'],'Qualified relative interval failed')
    require(abs(relative['point'][0]-.25)<1e-15,'Relative point definition changed')
    broken=reps.copy();broken[7,1]=0
    broken_absolute=subject.simultaneous_interval(point,broken,block_count=94)
    failed=subject.relative_interval(point,broken,broken_absolute,block_count=18,absolute_block_count=94)
    require(failed['status']=='unresolved' and failed['qualification']['invalid_denominator_or_numerator_count']==1,'Bad ratio replicate was discarded')
    failed=subject.relative_interval(point,reps,dict(absolute,status='unresolved'),block_count=18,absolute_block_count=94)
    require(failed['status']=='unresolved' and not failed['qualification']['simultaneous_denominator_qualified'],'Missing absolute interval bypassed')
    altered=dict(absolute,replicates_sha256='different')
    require(subject.relative_interval(point,reps,altered,block_count=18,absolute_block_count=94)['status']=='unresolved','Unmatched denominator interval accepted')
    wrong_allocation=subject.simultaneous_interval(point,reps,block_count=45)
    require(subject.relative_interval(point,reps,wrong_allocation,block_count=18,absolute_block_count=94)['status']=='unresolved',
        'Wrong absolute multiplicity allocation accepted')
    for key,value in [('alpha_block',.025),('endpoints',1),('attempted_resamples',n-1)]:
        altered=dict(absolute);altered[key]=value
        require(subject.relative_interval(point,reps,altered,block_count=18,absolute_block_count=94)['status']=='unresolved',
            'Wrong absolute interval metadata accepted: '+key)
    for value in (float('inf'),float('nan')):
        altered=dict(absolute,lower=list(absolute['lower']));altered['lower'][1]=value
        require(subject.relative_interval(point,reps,altered,block_count=18,absolute_block_count=94)['status']=='unresolved',
            'Nonfinite simultaneous denominator bound accepted')

    low_point=point.copy();low_point[1]=.01
    low_reps=reps.copy();low_reps[:,1]=np.where(index%2==0,.1,.3)
    low_absolute=subject.simultaneous_interval(low_point,low_reps,block_count=94)
    low=subject.relative_interval(low_point,low_reps,low_absolute,block_count=18,absolute_block_count=94)
    require(low_absolute['status']=='computed' and low_absolute['lower'][1]<1e-8,'Low lower-bound witness absent')
    require(low['status']=='unresolved' and low['qualification']['point_denominator_qualified'] and
        low['qualification']['all_attempted_ratios_qualified'] and not low['qualification']['simultaneous_denominator_qualified'],
        'Positive ratios bypassed simultaneous lower gate')
    for denominator in (1e-8,.5e-8):
        tiny_point=point.copy();tiny_point[1]=denominator
        tiny_reps=reps.copy();tiny_reps[:,1]=denominator
        tiny_absolute=subject.simultaneous_interval(tiny_point,tiny_reps,block_count=94)
        tiny=subject.relative_interval(tiny_point,tiny_reps,tiny_absolute,block_count=18,absolute_block_count=94)
        require(tiny['status']=='unresolved' and not tiny['qualification']['point_denominator_qualified'],
            'Point denominator at/below1e-8 accepted')
    overflow=reps.copy();overflow[7,0]=1.;overflow[7,1]=np.nextafter(0.,1.)
    overflow_absolute=subject.simultaneous_interval(point,overflow,block_count=94)
    overflow_result=subject.relative_interval(point,overflow,overflow_absolute,block_count=18,absolute_block_count=94)
    q=overflow_result['qualification']
    require(overflow_result['status']=='unresolved' and q['point_denominator_qualified'] and q['simultaneous_denominator_qualified'] and
        q['invalid_denominator_or_numerator_count']==0 and q['nonfinite_ratio_count']==1,'Finite positive ratio overflow was hidden')
    checks.append(dict(name='all_ratio_and_simultaneous_denominator_gates',status='passed'))
    result=dict(schema='p1-uncertainty-fixture-v2',status='passed',checks=checks,fixture_groups=len(checks),
        elapsed_seconds=time.monotonic()-started,sources=[bind(subject.__file__),bind(__file__)],
        scope='Synthetic arithmetic and512-replicate draw-prefix checks only; no complete all-card draw/roster/scoring runtime, exact loaded-profile joins, statistical coverage guarantee, scientific outcome or measured admission.')
    immutable(output/'report.json',result)
    return result
