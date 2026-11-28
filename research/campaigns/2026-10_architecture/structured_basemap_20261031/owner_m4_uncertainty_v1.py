"""M4 frozen2000 shared-family draws and five-coordinate simultaneous gate."""
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_r4_profiles_v1 import unbundle
from .owner_r4_assets_v1 import save_array


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic();guard=threadpool_limits(1)
    try:
        science=read(checked(spec['scientific']));g=science['scoring']['gates']
        if g['replicates']!=2000 or g['seed']!=2026103043 or g['query_families']!=4096:raise ValueError('Frozen family bootstrap required')
        source=read(checked(spec['source_result']))['result'];families=np.load(checked(source['roles']['query']['families']),allow_pickle=False)
        if len(np.unique(families))!=4096:raise ValueError('Full4096distinct query families required')
        draws=np.random.Generator(np.random.PCG64(2026103043)).integers(0,4096,size=(2000,4096),dtype=np.int64)
        draw_binding=save_array(out/'retained/shared-query-family-draws.npy',draws.astype(np.int32));counts=np.stack([np.bincount(row,minlength=4096) for row in draws]).astype(np.float64);del draws
        records={};profiles={};gates={};relative={}
        for panel,path in spec['profile_results'].items():
            result=read(path)['result'];profiles[panel]={name:unbundle(v['profile']) for name,v in result['profiles'].items()};rows=profiles[panel];means={};intervals={}
            for name,profile in rows.items():
                endpoint=np.c_[profile['utility'],profile['recall'],profile['coverage'],profile['recall'][:,0]==0]
                point=endpoint.mean(axis=0);bootstrap=counts@endpoint/4096;means[name]=dict(point=point.tolist(),percentile95=np.quantile(bootstrap,[.025,.975],axis=0,method='higher').tolist(),endpoint_names=['U','B15','B250','B2000','fraction0.01pct','fraction0.1pct','fraction1pct','coverage','zeroB15'])
            contrasts=[('D-MLP','D-fixed'),('D-MLP','I-MLP'),('D-MLP','W-released'),('I-MLP','I-fixed'),('D-MLP','D-linear'),('I-MLP','I-linear'),('D-U-oracle','D-MLP'),('I-U-oracle','I-MLP'),('W+','W0')]
            for a,b in contrasts:
                endpoint=np.c_[rows[a]['utility']-rows[b]['utility'],rows[a]['recall']-rows[b]['recall'],(rows[a]['recall'][:,0]==0).astype(float)-(rows[b]['recall'][:,0]==0)]
                point=endpoint.mean(axis=0);bootstrap=counts@endpoint/4096;label=a+'--minus--'+b
                intervals[label]=dict(point=point.tolist(),percentile95=np.quantile(bootstrap,[.025,.975],axis=0,method='higher').tolist(),scope='Paired descriptive percentile intervals, not additional promotion tests; fixedprimary max-statistic gate below.',endpoint_names=['U','B15','B250','B2000','fraction0.01pct','fraction0.1pct','fraction1pct','zeroB15'])
                ratios=[]
                for col in range(5):
                    x=rows[a]['inverse_budgets'][:,col];y=rows[b]['inverse_budgets'][:,col];joint=np.isfinite(x)&np.isfinite(y);count=int(joint.sum());value=None if not count else float(np.sort(x[joint]/y[joint])[int(np.ceil(.9*count))-1])
                    ratios.append(dict(joint_queries=count,p90_paired_ratio=value,candidate_unreachable_fraction=float(np.isposinf(x).mean()),control_unreachable_fraction=float(np.isposinf(y).mean()),both_unreachable_fraction=float((np.isposinf(x)&np.isposinf(y)).mean()),discordant_unreachable_fraction=float((np.isposinf(x)^np.isposinf(y)).mean()),scope='Exact descriptive pairedratio on jointly attainable population; empty joint set unresolved.'))
                relative[panel+'/'+label]=ratios
            d=rows['D-MLP'];w=rows['W-released'];vector=np.c_[d['utility']-rows['D-fixed']['utility'],d['utility']-rows['I-MLP']['utility'],d['utility']-w['utility'],d['recall'][:,0]-w['recall'][:,0],-((d['recall'][:,0]==0).astype(float)-(w['recall'][:,0]==0))]
            point=vector.mean(axis=0);bootstrap=counts@vector/4096;se=bootstrap.std(axis=0,ddof=1);positive=se>0
            multiplier=float(np.quantile(np.max((point[positive]-bootstrap[:,positive])/se[positive],axis=1),.95,method='higher')) if positive.any() else 0.;lower=point-multiplier*se;threshold=np.asarray([.005,.005,.005,-.005,-.01]);passed=np.r_[lower[:3]>.005,lower[3:]>=threshold[3:]]
            gates[panel]=dict(point=point.tolist(),bootstrap_se=se.tolist(),simultaneous_one_sided_lower=lower.tolist(),multiplier=multiplier,threshold=threshold.tolist(),strict=[True,True,True,False,False],passed_coordinates=passed.tolist(),all_passed=bool(passed.all()),zero_se=~positive,coordinate_names=g['oriented_coordinates'],replicates=save_array(out/'retained'/f'{panel}-gate-replicates.npy',bootstrap),scope='Primary gate only forcurrent262144; current65536densityreplication, fixedoriginaldiagnostic cannot selectprimary.')
            gates[panel]['zero_se']=gates[panel]['zero_se'].tolist();records[panel]=dict(profiles=means,paired_contrasts=intervals,source=bind(path))
        write(out/'result.json',dict(status='complete',result=dict(scientific=spec['scientific'],draws=draw_binding,draw_count=2000,seed=2026103043,query_families=4096,panels=records,gates=gates,paired_inverse_ratios=relative,scope='Conditional exposed development uncertainty for one trained seed/support; no training-seed uncertainty, protected confirmation or direction-wide rejection. Allpanels shareexactfamilydraws.'),elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
