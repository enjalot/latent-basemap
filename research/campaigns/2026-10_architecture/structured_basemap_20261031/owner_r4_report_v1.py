"""Assemble frozen matched-update R4 evidence and a reviewable figure."""
from pathlib import Path
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def compact_interval(value):
    return {k:value[k] for k in ('status','point','lower','upper','reason','qualification','scope') if k in value}


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    begun=time.monotonic()
    try:
        from threadpoolctl import threadpool_limits
        guard=threadpool_limits(1)
        datasets={}
        for ds,paths in spec['datasets'].items():
            uncertainty=read(checked(paths['uncertainty']))['result']
            scoring=read(checked(paths['scoring']))
            if uncertainty['draws']['generated_replicates']!=65536:raise ValueError('Incomplete registered resampling')
            profiles={}
            for panel,p in paths['profiles'].items():
                value=read(checked(p))['result']
                for name,item in value['profiles'].items():
                    profiles[name]=dict(point_statistics=uncertainty['profile_statistics'][name]['point'],
                        full_tail_cohort_report=item['summary'],arrays=item['profile'])
            absolute={name:compact_interval(v) for name,v in uncertainty['absolute'].items()}
            relative={name:compact_interval(v) for name,v in uncertainty['relative'].items()}
            primary=absolute['routing-width-full--clean'];hidden=absolute['hidden-width-u81920--clean']
            gain=relative['relative-routing-width-full--clean']
            if any(v['status']!='computed' for v in [primary,hidden,gain]):raise ValueError('Matched primary intervals incomplete')
            payload=primary['point'][14:17]
            payload_pass=.95<=payload[0]<=1.05 and payload[1]<=1.10 and payload[2]<=1.10
            primary_decision=('supports_registered_worthwhile_gain' if gain['lower'][0]>=.10 else
                'excludes_registered_worthwhile_gain_at_this_horizon' if gain['upper'][0]<.10 else 'unresolved_crosses_registered_margin')
            if not payload_pass:primary_decision='coverage_payload_tradeoff'
            hidden_pass=hidden['point'][2]>=.005 and hidden['lower'][2]>0 and min(hidden['lower'][3:5])>-.005
            learning={}
            for name,index in [('hidden2-learning',2),('hidden32-learning',2),('router2-learning',0),('router32-learning',0)]:
                v=absolute[name+'--clean']
                learning[name]=dict(endpoint='B15' if index==2 else 'coverage',interval=v,
                    optimization_limited_flag=v['status']=='computed' and v['point'][index]>=.005 and v['lower'][index]>0)
            collision_result=read(checked(paths['collisions']))['result'];collision_metadata={}
            for name,item in collision_result['collisions'].items():
                collision_metadata[name]={view:read(checked(record))['metadata'] for view,record in item['views'].items()}
            datasets[ds]=dict(inputs=paths,primary_decision=primary_decision,hidden_metric_gate_met=hidden_pass,
                actual_payload_gate_met=payload_pass,profiles=profiles,absolute_intervals=absolute,relative_intervals=relative,
                learning=learning,collision_metadata=collision_metadata,draw_record=uncertainty['draws'],
                unresolved_profiles=uncertainty['unresolved_profiles'],
                scientific_scope='Fixed paired seed, registered81920updates and40960checkpoint, existing source/graph, exposed development families. Full trained1M and clean1M references are distinct. No unseen-encoder or independent training replication claim.')
        report=dict(status='draft_for_independent_scientific_review',datasets=datasets,
            profile_statistics_order=['coverage','B15','B250','B2000','fraction_0.01pct','fraction_0.1pct','fraction_1pct',
                'zero_B15','zero_B250','zero_B2000','zero_fraction_0.01pct','zero_fraction_0.1pct','zero_fraction_1pct','mean_payload','p95_payload','p99_payload'],
            absolute_endpoint_order=['coverage_difference','control_excluded_mass',
                'delta_B15','delta_B250','delta_B2000','delta_fraction_0.01pct','delta_fraction_0.1pct','delta_fraction_1pct',
                'delta_zero_B15','delta_zero_B250','delta_zero_B2000','delta_zero_fraction_0.01pct','delta_zero_fraction_0.1pct','delta_zero_fraction_1pct',
                'mean_payload_ratio','p95_payload_ratio','p99_payload_ratio'],
            validity='Both learned-code and router dimensions completed81920 on both datasets; all half/full full1M router checks passed. Full primary profiles and registered uncertainty computed; production-serving cost checks remain queued. This is a partial completion record, not campaign closeout.',
            mechanism='The hidden32 metric substantially outperforms hidden2 at this matched recipe/horizon on both datasets. That gain does not by itself establish displayed2D fidelity or superior chart coverage.',
            utility='Frozen native2D overview plus top-one16-chart filtering: OpenAlex coverage improves but the primary worthwhile-gain interval crosses its margin. MONET coverage and the primary gain remain unresolved. Tight-budget displayed ranking gains do not follow the hidden metric gains.',
            promotion='Not ready: exploratory exposed-data comparison, equal-time unresolved, full serving/cost pending. Do not reject a whole architecture or routing family.',
            remaining_explanations=['Higher-dimensional code preserves source neighbors but a balanced16-way top-one linear router may fail to exploit that information.','Even better eligible-neighbor coverage can leave neighbors badly ordered by unchanged2D overview coordinates.','Optimization and initialization dependence remain scoped to the frozen seed/horizon; report half-to-full learning flags instead of inferring asymptotic limits.'],
            distinguishing_observations=['Separate routing coverage from conditional2D ranking in the saved full profiles; compare half/full without selecting a better checkpoint.','Registered P1 local-head and P4 joint/control fits can test whether learned displayed coordinates convert available information into2D/3D utility.','A prospective overlap/router-capacity comparison at matched actual payload would distinguish hard top-one partition limits; it is not silently added to this initial card.'],
            limitations=['Equal-time states unresolved because required complete per-arm preparation/cache clocks are missing; no imputation or redistributed multiplicity.','Uncertainty is conditional on these fixed fitted maps and exposed development families, with original45absolute/9relative block allocation per dataset.','The hidden2 arm is a fresh81920update model, not the inherited4M2D overview. Their results must not be conflated.'])
        write(out/'retained/findings.json',report)
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt
        fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
        budgets=[15,100,250,1000,2000,10000];order=[1,4,2,5,3,6]
        for row,ds in enumerate(('openalex','monet')):
            profiles=datasets[ds]['profiles']
            for name,label,color in [('hidden2-u81920','Learned2D metric','#cc6677'),('hidden32-u81920','Learned32D metric','#4477aa')]:
                values=profiles[name+'--clean']['point_statistics']
                axes[row,0].plot(budgets,[values[j] for j in order],marker='o',label=label,color=color)
            for name,label,color in [('root-all','Unfiltered2D overview','#888888'),('root-width2-full','2D-code routing','#cc6677'),('root-width32-full','32D-code routing','#4477aa')]:
                values=profiles[name+'--clean']['point_statistics']
                axes[row,1].plot(budgets,[values[j] for j in order],marker='o',label=label,color=color)
            for col in (0,1):
                axes[row,col].set(xscale='log',ylim=(0,1),xlabel='Displayed / metric retrieval budget',ylabel='Source-top15 mass recovered',title=ds.title()+(' · hidden metric' if col==0 else ' · unchanged2D coordinates'))
                axes[row,col].grid(alpha=.2);axes[row,col].legend(fontsize=8)
        fig.suptitle('R4 matched81920updates · 2048 exposed development queries / clean1M references\nDescriptive curves; registered simultaneous contrast intervals are in findings.json',fontsize=11)
        fig.savefig(out/'retained/r4-matched-update-profiles.png',dpi=180)
        fig.savefig(out/'retained/r4-matched-update-profiles.pdf')
        plt.close(fig)
        write(out/'result.json',dict(status='complete',result=dict(findings=bind(out/'retained/findings.json'),
            figure=bind(out/'retained/r4-matched-update-profiles.png'),pdf=bind(out/'retained/r4-matched-update-profiles.pdf'),
            scientific_review='pending',scope='Matched-update comparison; equal-time and complete serving/cost remain incomplete.'),elapsed_seconds=time.monotonic()-begun))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc()));raise


if __name__=='__main__':main(sys.argv[1])
