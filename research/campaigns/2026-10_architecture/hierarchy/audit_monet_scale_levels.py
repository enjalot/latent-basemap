"""Independent scale-policy budgets, new placements/ranks and all family arithmetic."""
import itertools,time
import numba
import numpy as np
from scipy.linalg import orthogonal_procrustes
from threadpoolctl import threadpool_limits
from hierarchy_common import H,read,write,now,sha
import audit_comparisons as a
from audit_monet_followups import distances
from monet_followup_common import data,case_reference,WINDOWS
from monet_pinned_core import fuzzy_graph
from monet_scale_graphs import array_sha
from umap_frozen_transform import wrapper_single

OUT=H/'monet-scale-levels-audit-v1'
STUDY=H/'monet-scale-levels-v1'
CASES=['full_unit','whole250_restart','whole250_long','two_levels','three_levels']
WITNESSES=[3,13,23,33,43,53,67,77,87,97,107,117]
def load(p):a.bind(p);return np.load(p)

def run():
    tick=time.monotonic();intent=read(H/'monet-scale-levels-audit-intent-v1.json');write(OUT/'contract.json',intent)
    for path,digest in intent['input_sha256'].items():a.bind(path,digest)
    while not (STUDY/'terminal.json').exists():a.check();time.sleep(5)
    s=a.terminal(STUDY);a.terminal(H/'monet-expanded-global-audit-v1');groot=H/'monet-expanded-global-truth-v1';gs=a.terminal(groot)
    for n,digest in gs['files'].items():a.bind(groot/n,digest)
    gids=load(groot/'truth-indices.u32.npy');gmass=load(groot/'truth-weights.f64.npy');gptr=load(groot/'truth-indptr.u32.npy');gq=load(groot/'query-fullpos.u32.npy');glookup={int(q):i for i,q in enumerate(gq)}
    source=load(H/'monet-identity-metadata-v1/source.u8.npy');names=read(H/'monet-identity-metadata-v1/summary.json')['source_names'];values={2:{},3:{}};labels={2:[],3:[]};public=0;rank=0;transition=0;costs=[]
    for d in [2,3]:
        for w in WINDOWS:
            ctx=data(d,w);folder=STUDY/ctx['key'];r=a.receipt(folder)
            for path,digest in r['input_bindings'].items():a.bind(path,digest)
            a.receipt(ctx['graph']);a.receipt(ctx['fit']);a.receipt(ctx['old'])
            for p in [H/'monet-full-context-fits-v1'/ctx['key']/'whole100',H/'monet-scale-fits200k-v1'/ctx['key']]:a.receipt(p)
            n=len(ctx['ids']['1m']);n200=len(ctx['ids']['200k']);n48=len(ctx['ids']['48k']);assert n==1000000 and n200==200000
            assert r['rows']=={k:len(v) for k,v in ctx['ids'].items()} and not r['query_features_used_in_fit']
            for case,rows,placements in [('two_levels',n+n48,2),('three_levels',n+n200+n48,3)]:
                c=r['costs'][case];assert c=={'row_epochs':200*rows,'coordinate_payload_bytes':4*d*rows,'identity_payload_bytes':4*rows,'query_placements':placements,'slack_vs_flat250':250*n-200*rows} and c['slack_vs_flat250']>=0
            costs.append({'dimension':d,'window':w,'costs':r['costs']})
            graph,_,_=fuzzy_graph(load(ctx['graph']/'neighbors-with-self.i32.npy'),load(ctx['graph']/'cosdist-with-self.f32.npy'),ctx['fr']['fit_seed'])
            assert {k:array_sha(getattr(graph,k)) for k in ['indptr','indices','data']}==r['graph_unpruned_array_sha256']
            nn=load(ctx['graph']/'development-nearest.i32.npy');cos=load(ctx['graph']/'development-cosine.f64.npy');labels[d].append(source[ctx['qids']])
            values[d][w]={p:{case:load(folder/f'{case}-{p}-recall.f64.npy') for case in CASES} for p in ['regional1m','global']}
            for panel in ['regional1m','global']:
                components={}
                for case in ['oldwhole100','whole200k','full_unit']:
                    path=ctx['old']/f'{case}-free-{panel}-recall.f64.npy' if panel=='regional1m' else H/'monet-expanded-global-scores-v1'/ctx['key']/f'{case}-free-recall.f64.npy';components[case]=load(path)
                np.testing.assert_array_equal(values[d][w][panel]['full_unit'],components['full_unit'])
                for case,levels in [('two_levels',['oldwhole100','full_unit','full_unit']),('three_levels',['oldwhole100','whole200k','full_unit'])]:
                    for k,level in enumerate(levels):np.testing.assert_array_equal(values[d][w][panel][case][:,k],components[level][:,k])
            lookup={int(row):i for i,row in enumerate(ctx['ids']['1m'])};globalpairs=[]
            for q in ctx['qids']:
                qi=glookup[int(q)];lo,hi=gptr[qi:qi+2];pairs=[(lookup[int(row)],float(m)) for row,m in zip(gids[lo:hi],gmass[lo:hi]) if int(row) in lookup];globalpairs.append((np.array([p[0] for p in pairs],int),np.array([p[1] for p in pairs])))
            ptr=load(ctx['graph']/'truth-indptr.u32.npy');truth=load(ctx['graph']/'truth-indices.u32.npy');mass=load(ctx['graph']/'truth-weights.f64.npy')
            alignment=ctx['fr']['cases']['parent100']['alignment'];assert alignment==r['alignment'];a.close(ctx['center'],r['canonical_center']);assert ctx['scale']==r['canonical_scale']
            for case,initial,epochs,seed in [('whole250_restart','full_unit',50,2026102321+100*d+w),('whole250_long','parent100',150,2026102321+100*d+w+100000)]:
                rec=r['fits'][case];fit=rec['fit'];raw=load(folder/f'{case}-reference-raw.f32.npy');q=load(folder/f'{case}-query-raw.f32.npy')
                assert rec['initial_path']==str(ctx['fit']/f'{initial}-local.f32.npy') and rec['seed']==seed and rec['total_row_epochs']==250*n
                assert fit['epochs']==epochs and fit['rows']==n and fit['negative_selection_range']==n and fit['negative_sample_scale']==1. and fit['negative_sample_scale_adaptation_samples']==0 and fit['kernel_restored'] and fit['pinned_rows']==0
                expected_edges=int((graph.data>=graph.data.max()/epochs).sum());assert fit['pruned_directed_graph_edges']==expected_edges
                assert rec['placement_updates']==100 and rec['placement_negative_sample_rate']==60 and rec['placement_seed']==42 and rec['fixed_reference_unchanged']
                rotation=np.array(alignment['rotation']);offset=np.array(alignment['offset']);ref=(alignment['scale']*raw.astype(float)@rotation+offset-ctx['center'])*ctx['scale'];free=(alignment['scale']*q.astype(float)@rotation+offset-ctx['center'])*ctx['scale']
                assert array_sha(ref)==rec['reference_array_sha256'] and array_sha(free)==rec['free_query_array_sha256'];np.testing.assert_array_equal(free,load(folder/f'{case}-query-free.f64.npy'))
                for row in [29,79,123]:np.testing.assert_array_equal(wrapper_single(raw,nn[[row]],cos[[row]]),q[[row]]);public+=1
                for row in WITNESSES:
                    lo,hi=ptr[row:row+2];a.close(distances(ref,free[row],truth[lo:hi],mass[lo:hi]),values[d][w]['regional1m'][case][row]);rank+=1
                    a.close(distances(ref,free[row],*globalpairs[row]),values[d][w]['global'][case][row]);rank+=1
            geos={pop:case_reference(ctx,case)[0] for pop,case in [('48k','oldwhole100'),('200k','whole200k'),('1m','full_unit')]}
            for rec,(fine,coarse) in zip(r['transitions'],[('48k','200k'),('200k','1m')]):
                lookup={int(row):i for i,row in enumerate(ctx['ids'][coarse])};pairs=[(i,lookup[int(row)]) for i,row in enumerate(ctx['ids'][fine]) if int(row) in lookup];pairs=np.array(pairs);x=geos[fine][pairs[:,0]];y=geos[coarse][pairs[:,1]]
                assert len(pairs)==rec['shared_training_rows'] and rec['fine']==fine and rec['coarse']==coarse
                xm=x.mean(0);ym=y.mean(0);rotation,trace=orthogonal_procrustes(x-xm,y-ym);scale=trace/np.sum((x-xm)**2);aligned=scale*(x-xm)@rotation+ym
                tr=rec['transform'];np.testing.assert_allclose(tr['scale']*x@np.array(tr['rotation'])+tr['offset'],aligned,atol=1e-9,rtol=1e-10)
                large=geos[coarse];radius=np.sqrt(np.mean(np.sum((large-large.mean(0))**2,axis=1)));a.close(radius,rec['coarse_RMS_radius']);disp=np.linalg.norm(aligned-y,axis=1)/radius
                np.testing.assert_allclose([np.sqrt(np.mean(disp**2)),np.median(disp),np.quantile(disp,.95),disp.max()],[rec['normalized_displacement'][k] for k in ['rms','median','p95','max']],atol=1e-11,rtol=0);transition+=1
            write(OUT/'progress.json',{'status':'independent_scale_level_checks','utc':now(),'region':ctx['key'],'public':public,'distance':rank})
        labels[d]=np.concatenate(labels[d])
    design=read(H/'monet-scale-levels-prespec-v1.json')['family']['specifications'];chunks=[];full=[]
    for spec,item in zip(design,s['comparisons']):
        for k,v in spec.items():assert item[k]==v
        rows=[values[spec['dimension']][w][spec['panel']][spec['candidate']]-values[spec['dimension']][w][spec['panel']][spec['control']] for w in WINDOWS];chunks.append(np.stack([r.mean(0) for r in rows]));full.append(np.concatenate(rows))
    assert len(chunks)==24;delta=np.concatenate(chunks,axis=1);np.testing.assert_array_equal(delta,load(STUDY/'regional-differences.f64.npy'));draws=np.indices((4,4,4,4)).reshape(4,-1).T;np.testing.assert_array_equal(draws,load(STUDY/'bootstrap-draws.u8.npy'));boot=load(STUDY/'bootstrap-exact-regional.f64.npy')
    for i,take in enumerate(draws):a.close(sum(delta[j] for j in take)/4,boot[i])
    ci=np.quantile(boot,[.025/72,1-.025/72],axis=0).T;outcomes=[]
    for i,item in enumerate(s['comparisons']):
        mean=chunks[i].mean(0);interval=ci[3*i:3*i+3];a.close(mean,item['difference']);a.close(interval,item['family95_intervals']);lab=labels[item['dimension']];cohorts=[];keys=[]
        for k in np.unique(lab):
            take=lab==k
            if take.sum()<20:continue
            key=names[int(k)];keys.append(key);value=full[i][take].mean(0);cohorts.append(value);assert item['source_cohorts'][key]['n']==int(take.sum());a.close(value,item['source_cohorts'][key]['difference'])
        assert set(keys)==set(item['source_cohorts']);macro=np.mean(cohorts,axis=0) if cohorts else None
        if cohorts:a.close(macro,item['source_macro_difference'])
        else:assert item['source_macro_difference'] is None
        count=int((chunks[i][:,0]>=0).sum());tight=bool(mean[0]>=.01 and interval[0,0]>0);keep=bool(cohorts and min(mean[1:])>=-.01 and min(macro)>=-.02 and count>=3)
        assert item['nonnegative_regions']==count and item['tight_gain_passed']==tight and item['retention_passed']==keep and item['screen_passed']==(tight and keep);outcomes.append(tight and keep)
    leads={str(d):all(outcomes[i] for i,x in enumerate(design) if x['dimension']==d and x['candidate']=='three_levels' and x['control']!='full_unit') for d in [2,3]};assert leads==s['primary_dimension_lead']
    for d in [2,3]:
        for p in ['regional1m','global']:
            for c in CASES:a.close(np.concatenate([values[d][w][p][c] for w in WINDOWS]).mean(0),s['means'][str(d)][p][c])
    assert public==48 and rank==384 and transition==16
    write(OUT/'bindings.json',a.BINDINGS);write(OUT/'cost-ledger.json',costs)
    write(OUT/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,'study_summary_sha256':sha(STUDY/'summary.json'),'bindings_sha256':sha(OUT/'bindings.json'),'cost_ledger_sha256':sha(OUT/'cost-ledger.json'),'all72metrics_and256draws_reproduced':True,'all_gates_reproduced':True,'public_placement_witnesses':public,'new_full_distance_witnesses':rank,'training_transitions':transition,'primary_dimension_lead':leads,'maximum_arithmetic_error':a.MAX_ERROR,'confirmation_opened':False,'production_promotion':False,'scope':'Independent source-ID remap,new distance/public placement witnesses,fit budget/pruning metadata,training transitions and family decisions. Upstream qualified sourcegraphs reused; no independent refit of full optimizer trajectories.'})

if __name__=='__main__':
    numba.set_num_threads(1)
    with threadpool_limits(limits=4):run()
