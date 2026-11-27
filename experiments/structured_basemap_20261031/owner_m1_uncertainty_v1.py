"""Original M1 five-primary family bootstrap and descriptive paired tails."""
from pathlib import Path
import sys,time,traceback,math,hashlib
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_m1_cohorts_v1 import array
from .owner_p1_profiles_v1 import unbundle
from .owner_r4_truth_v1 import bundle


def interval(point,draws):
    valid=np.isfinite(draws);finite=np.sort(draws[valid]);complete=bool(np.isfinite(point) and valid.all())
    return dict(point=None if not np.isfinite(point) else float(point),valid=complete,attempts=len(draws),invalid_replicates=int((~valid).sum()),interval99=None if not complete else [float(finite[327]),float(finite[65208])],rule='Inverse empirical CDF99%, sortedindices327,65208 of65536; no redraw/drop/epsilon',constant_all_estimates_equal_point=bool(complete and np.all(draws==point)))

def quantile(x,p):return float(np.sort(x)[math.ceil(len(x)*p)-1])

def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);start=time.monotonic();guard=threadpool_limits(1)
    try:
        if np.__version__!='2.4.4':raise ValueError('FrozenNumPy2.4.4 required')
        science=read(checked(spec['scientific']));result=read(spec['profile_result'])['result'];source=read(spec['evaluation_source_result'])['result'];qf=array(source['roles']['dev']['families']);n=len(qf)
        if n!=4096 or len(np.unique(qf))!=4096:raise ValueError('Original4096 onequery/family required')
        profiles={k:unbundle(v['profile']) for k,v in result['profiles'].items()};routes={k:unbundle(v['profile']) for k,v in result['routing_profiles'].items()};columns=[];labels=[];layout=[]
        for contrast in science['primary_contrasts']:
            if contrast['kind']=='routing':
                a,b=routes[contrast['candidate']],routes[contrast['control']];indices={}
                for name,values in [('candidate_C',a['coverage']),('control_C',b['coverage']),('candidate_payload',a['eligible_reference_count']),('control_payload',b['eligible_reference_count'])]:indices[name]=len(columns);columns.append(values.astype(np.float64));labels.append(contrast['id']+'/'+name)
                layout.append(dict(contrast=contrast,indices=indices,candidate=a,control=b))
            else:
                a,b=profiles[contrast['candidate']],profiles[contrast['control']];indices={}
                for metric in ('recall','zero_recovery'):
                    indices[metric]=[]
                    for j in range(6):indices[metric].append(len(columns));columns.append(a[metric][:,j].astype(np.float64)-b[metric][:,j].astype(np.float64));labels.append(contrast['id']+'/'+metric+f'/{j}')
                layout.append(dict(contrast=contrast,indices=indices))
        matrix=np.column_stack(columns);point=np.array([math.fsum(v)/n for v in columns]);constant=np.all(matrix==matrix[:1],axis=0);rng=np.random.Generator(np.random.PCG64(27310051));initial=rng.bit_generator.state;drawhash=hashlib.sha256(b'M1-primary-family-bootstrap-v1\0');estimates=np.empty((65536,len(columns)),np.float64);quantile_draws={};sorted_payload={};oracle_errors=[]
        for row in layout:
            if row['contrast']['kind']!='routing':continue
            name=row['contrast']['id'];quantile_draws[name]=np.empty((65536,4));sorted_payload[name]={}
            for side in ('candidate','control'):
                x=row[side]['eligible_reference_count'];order=np.argsort(x,kind='stable');sorted_payload[name][side]=(order,x[order])
        for first in range(0,65536,256):
            draws=rng.integers(0,n,size=(256,n),dtype=np.int64);drawhash.update(draws.astype('<i8',copy=False).tobytes(order='C'));counts=np.stack([np.bincount(x,minlength=n) for x in draws]);values=counts.astype(np.float64)@matrix/n;values[:,constant]=matrix[0,constant];estimates[first:first+256]=values
            if first==0:
                for rep in (0,1):
                    for j in range(len(columns)):
                        expected=math.fsum(matrix[draws[rep],j])/n;error=abs(values[rep,j]-expected);oracle_errors.append(error)
                        if error>1e-12+1e-12*abs(expected):raise AssertionError('Bootstrap mean disagrees withscalarfsum oracle')
            for name,sides in sorted_payload.items():
                for si,side in enumerate(('candidate','control')):
                    order,x=sides[side];cumulative=np.cumsum(counts[:,order],axis=1)
                    for pi,p in enumerate((.95,.99)):index=np.argmax(cumulative>=math.ceil(n*p),axis=1);quantile_draws[name][first:first+256,2*si+pi]=x[index]
        records={};draw_exports={}
        for row in layout:
            c=row['contrast'];name=c['id'];ix=row['indices'];values={};primary=None
            if c['kind']=='routing':
                ca,cb=ix['candidate_C'],ix['control_C'];den=1-estimates[:,cb];g=np.full(65536,np.nan);valid=np.isfinite(den)&(den>0);g[valid]=(estimates[valid,ca]-estimates[valid,cb])/den[valid];pden=1-point[cb];pg=(point[ca]-point[cb])/pden if np.isfinite(pden) and pden>0 else np.nan;primary=interval(pg,g);values['primary_relative_excluded_mass_gain']=g;secondary={'coverage_difference':interval(point[ca]-point[cb],estimates[:,ca]-estimates[:,cb])};values['coverage_difference']=estimates[:,ca]-estimates[:,cb];pa,pb=ix['candidate_payload'],ix['control_payload'];payload_ratios={}
                for label,a,b,ap,bp in [('mean',estimates[:,pa],estimates[:,pb],point[pa],point[pb]),('p95',quantile_draws[name][:,0],quantile_draws[name][:,2],quantile(row['candidate']['eligible_reference_count'],.95),quantile(row['control']['eligible_reference_count'],.95)),('p99',quantile_draws[name][:,1],quantile_draws[name][:,3],quantile(row['candidate']['eligible_reference_count'],.99),quantile(row['control']['eligible_reference_count'],.99))]:
                    ratio=np.full(65536,np.nan);good=b>0;ratio[good]=a[good]/b[good];p=ap/bp if bp>0 else np.nan;secondary['payload_'+label+'_ratio']=interval(p,ratio);secondary['payload_'+label+'_difference']=interval(ap-bp,a-b);values['payload_'+label+'_ratio']=ratio;values['payload_'+label+'_difference']=a-b;payload_ratios[label]=None if not np.isfinite(p) else float(p)
                guards=dict(point_planning_gain_at_least_10pct=bool(np.isfinite(pg) and pg>=.10),supported_positive_gain=bool(primary['valid'] and primary['interval99'][0]>0),payload_mean_and_p95_each_within_0_9_to_1_1=all(payload_ratios[k] is not None and .9<=payload_ratios[k]<=1.1 for k in ('mean','p95')),payload_ratios=payload_ratios)
            else:
                primary=interval(point[ix['recall'][0]],estimates[:,ix['recall'][0]]);secondary={metric:[interval(point[j],estimates[:,j]) for j in indices] for metric,indices in ix.items()};values.update({metric:estimates[:,indices] for metric,indices in ix.items()});guards=dict(point_B15_planning_margin_at_least_0_005=bool(primary['point']>=.005),supported_positive_B15=bool(primary['valid'] and primary['interval99'][0]>0),broad_harm=[])
                for j,margin in [(1,.01),(2,.02)]:
                    value=secondary['recall'][j];lo,hi=value['interval99'];guards['broad_harm'].append(dict(budget=[15,250,2000,100,1000,10000][j],margin=margin,point_no_material_harm=value['point']>=-margin,interval_retained_fidelity=lo>-margin,interval_supported_material_harm=hi<-margin,scope='Descriptive99% individual interval outsidefive-primaryfamily; neither failedretention norobservedharm iswholefamily rejection.'))
            f=out/'retained'/name;f.mkdir();write(f/'draws.json',bundle(f/'draws.npz',values));draw_exports[name]=bind(f/'draws.json');records[name]=dict(definition=c,primary=primary,secondary=secondary,planning_and_uncertainty_separate=guards)
        write(out/'result.json',dict(status='complete',result=dict(contrasts=records,draws=draw_exports,draw_hash=drawhash.hexdigest(),initial_rng_state=initial,final_rng_state=rng.bit_generator.state,numpy_version=np.__version__,seed=27310051,resamples=65536,query_family_binding=source['roles']['dev']['families'],bootstrap_mean_oracle_maximum_absolute_error=max(oracle_errors),bootstrap_mean_oracle_cells=len(oracle_errors),constant_columns=int(constant.sum()),scientific=spec['scientific'],profiles=bind(spec['profile_result']),scope='Fiveoriginal99%primaryintervals nominalBonferroni95%family; bootstrapconditionalonfixedfit/seed/partition/exposed4096families. Sixbudgetzero/recall andpayloadtails descriptive99%individual only. Notpromotion; noinvaliddrawremoved orredrawn.'),elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise
if __name__=='__main__':main(sys.argv[1])
