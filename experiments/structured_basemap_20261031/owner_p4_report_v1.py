"""Assemble P4's full saved comparison and training mechanism evidence."""
from pathlib import Path
import sys
import time
import traceback
from .durable_common import bind,checked,read,write


def report(spec,out,np,torch):
    fit=read(checked(spec['fit_result']))['result']
    scoring=read(checked(spec['scoring']))
    projected=read(checked(spec['projection_result']))['result']
    serving=read(checked(spec['serving_result']))
    uncertainty=read(checked(spec['uncertainty_result']))['result']
    if fit['warm']['successful_updates']!=1024 or fit['residual']['successful_updates']!=161551:
        raise ValueError('Complete fixed fit horizons required')
    if len(uncertainty['blocks'])!=20 or uncertainty['shared_draws']['generated']!=65536:
        raise ValueError('Complete original uncertainty allocation required')
    if not all(v['passed'] for v in projected['validity'].values()) or serving['status']!='complete':
        raise ValueError('Complete saved-map and production-serving checks required')
    observer_binding=fit['residual']['observer'];observer=torch.load(checked(observer_binding),map_location='cpu',weights_only=False)
    if observer['successful_updates']!=161551 or set(observer['checkpoints'])!={'0','80000','161551'}:
        raise ValueError('Original full observer checkpoint roster required')
    def portable(value):
        if isinstance(value,torch.Tensor):
            if value.numel()>64:return dict(shape=list(value.shape),dtype=str(value.dtype),retained_in=observer_binding)
            return value.tolist()
        if isinstance(value,np.ndarray):
            if value.size>64:return dict(shape=list(value.shape),dtype=str(value.dtype),retained_in=observer_binding)
            return value.tolist()
        if isinstance(value,np.generic):return value.item()
        if isinstance(value,dict):return {k:portable(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [portable(v) for v in value]
        return value
    mechanisms={}
    for update,checkpoint in observer['checkpoints'].items():
        arms={}
        for arm,data in checkpoint['arms'].items():
            omit={'coordinates','code','component_utilization','norm_utilization','raw_T'}
            arms[arm]=portable({k:v for k,v in data.items() if k not in omit})
        mechanisms[update]=dict(arms=arms,flags=checkpoint['flags'],cap_certified_inversions=checkpoint['cap_certified_inversions'],
            state_invariance_sha256=checkpoint['state_invariance_sha256'],source_population=checkpoint['source_population'])
    mechanism=dict(checkpoints=mechanisms,windows=observer['windows'],gradient_norms=observer['gradient_norms'],
        actual_steps=observer['actual_steps'],static_inversions=observer['static_inversions'],
        source=observer_binding,scope='Original training observer evidence, no new numerical experiment or threshold choice. Large diagnostic arrays remain in the bound observer.')
    write(out/'retained/mechanism.json',portable(mechanism))
    records={}
    for binding in spec['profile_results']:
        records.update(read(checked(binding))['result']['profiles'])
    if set(records)!={v['profile_id'] for v in scoring['profiles']}:raise ValueError('All14originalprofiles required')
    summaries={name:read(checked(record['summary'])) for name,record in records.items()}
    final=[]
    for block in uncertainty['blocks']:
        if block['update']!=161551:continue
        absolute=block['absolute'];relative=block['relative']
        final.append(dict(reference_count=block['reference_count'],contrast=block['contrast']['id'],
            candidate=block['candidate'],control=block['control'],absolute=absolute,relative=relative,
            original_B15_planning_signal_met=absolute.get('point',[None])[0] is not None and absolute['point'][0]>=.005,
            original_relation_planning_signal_met=relative.get('status')=='computed' and relative['point'][0]<=-.10,
            interpretation='These are the original separate planning signals, not a composite promotion decision.'))
    findings=dict(scientific=spec['scientific'],scoring=spec['scoring'],fit=spec['fit_result'],projection=spec['projection_result'],
        serving=spec['serving_result'],uncertainty=spec['uncertainty_result'],profiles=records,summaries=summaries,
        mechanism=bind(out/'retained/mechanism.json'),final_contrasts=final,half_and_full_points=uncertainty['points'],
        implementation=dict(full_registered_horizons=True,canonical_point_parity=projected['validity'],production_serving_complete=True,
            caveat='This verifies completed registered computation. Mechanistic informativeness still depends on the observed gradients, utilization and exposure.'),
        population='MONET; fixed4096exposed development query families; nested clean65536/262144 references; inherited4M parent and new1M fitting support. Not a1M/4M density result.',
        mechanism_scope='J/C differ only in the display-to-code gradient path after the shared warm start. R_HX is the full-input bypass control. A near-parent or inactive residual does not test all possible feedback designs.',
        utility_scope='Report every quality/tail/movement/collision/cost profile. Primary application tier is262144; other tier and half checkpoint remain visible.',
        promotion='Unassessed exploratory single-fit comparison; confirmation/protected reserve unopened.',
        independent_review='Pending. Preserve raw checkpoints, gradients, actual update deltas and all profiles for objection-driven diagnosis.')
    write(out/'retained/findings.json',findings)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13.8,4.1),layout='constrained')
    styles={'parent':('#777777','-'),'J':('#0072B2','--'),'C':('#D55E00',':'),'R_HX':('#009E73','-')}
    for ax,n in zip(axes[:2],(65536,262144)):
        budgets=np.array([15,250,2000,int(np.ceil(.0001*n)),int(np.ceil(.001*n)),int(np.ceil(.01*n))]);order=np.argsort(budgets)
        for arm,(color,style) in styles.items():
            name=f'P4-{arm}-u{650874 if arm=="parent" else 161551}-clean{n}'
            ax.plot(budgets[order],np.array(uncertainty['points'][name][:6])[order],color=color,linestyle=style,marker='o',markersize=4,label=arm)
        ax.set(xscale='log',ylim=(0,1),xlabel='Inspected references',ylabel='Source-top15 recovery',title=f'MONET · {n:,} references')
        ax.grid(alpha=.2);ax.legend(frameon=False)
    index=0;labels=[]
    for n in (65536,262144):
        for contrast in ('J-minus-C','R_HX-minus-parent'):
            block=next(v for v in final if v['reference_count']==n and v['contrast']==contrast);a=block['absolute']
            if a['status']=='computed':
                point=a['point'][0]*100;lo=a['lower'][0]*100;hi=a['upper'][0]*100
                axes[2].errorbar(point,index,xerr=[[point-lo],[hi-point]],fmt='o',color='#0072B2' if contrast=='J-minus-C' else '#009E73',capsize=3)
            labels.append(f'{n//1024}K · {contrast}');index+=1
    axes[2].axvline(0,color='#777777',linewidth=1);axes[2].set(yticks=range(index),yticklabels=labels,xlabel='B15 difference (percentage points)',title='Fixed simultaneous intervals')
    axes[2].grid(axis='x',alpha=.2);fig.suptitle('P4 · complete161,551-update fits · exposed development families')
    png=out/'retained/p4-complete-profiles.png';pdf=out/'retained/p4-complete-profiles.pdf';fig.savefig(png,dpi=150);fig.savefig(pdf);plt.close(fig)
    return dict(findings=bind(out/'retained/findings.json'),mechanism=bind(out/'retained/mechanism.json'),figures=[bind(png),bind(pdf)],
        complete_profiles=14,complete_intervals=20,independent_claim_review='pending')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    begun=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=report(spec,out,np,torch)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-begun))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-begun,scientific_rejection=False));raise


if __name__=='__main__':main(sys.argv[1])
