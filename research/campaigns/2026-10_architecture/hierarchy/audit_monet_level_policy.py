"""Independent paired arithmetic, distance, public placement and transition audit."""
import time
import numba
import numpy as np
from scipy.linalg import orthogonal_procrustes
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha
import audit_comparisons as audit
from audit_monet_followups import distances
from umap_frozen_transform import wrapper_single

OUT=H/'monet-level-policy-audit-v1'
STUDY=H/'monet-level-policy-v1'
OLD=H/'monet-free-zoom-scores-v1'
CASES=['coarse200','whole300_restart','whole300_long','source_levels','parent_levels']

def load(p): audit.bind(p); return np.load(p)

def run():
    tick=time.monotonic(); intent=read(H/'monet-level-policy-audit-intent-v1.json'); write(OUT/'contract.json',intent)
    for p,digest in intent['input_sha256'].items(): audit.bind(p,digest)
    while not (STUDY/'terminal.json').exists(): audit.check(); time.sleep(5)
    summary=audit.terminal(STUDY); previous=audit.terminal(H/'monet-free-zoom-audit-v1')
    assert summary['family_size']==72 and summary['bootstrap_draws']==100000 and not summary['confirmation_opened']
    globalroot=H/'monet-global-coverage-v1'; gs=audit.terminal(globalroot)
    for n,digest in gs['files'].items(): audit.bind(globalroot/n,digest)
    gids=load(globalroot/'truth-indices.u32.npy'); gmass=load(globalroot/'truth-weights.f64.npy'); gptr=load(globalroot/'truth-indptr.u32.npy'); gq=load(globalroot/'query-fullpos.u32.npy')
    glookup={int(q):i for i,q in enumerate(gq)}
    source=load(H/'monet-identity-metadata-v1/source.u8.npy'); names=read(H/'monet-identity-metadata-v1/summary.json')['source_names']
    values={2:{},3:{}}; labels={2:{},3:{}}; witness_count=0; public_count=0; transition_count=0; budgets=[]
    for d in [2,3]:
        for w in range(16):
            audit.check(); key=f'{d}d-w{w:02d}'; folder=STUDY/key; r=audit.receipt(folder)
            for p,digest in r['input_bindings'].items(): audit.bind(p,digest)
            root=H/'monet-local-graphs-v1'/key; audit.receipt(root)
            roles=H/'monet-regional-roles-v1'/key; ids=load(roles/'reference-fullpos.u32.npy'); qids=load(roles/'development-fullpos.u32.npy'); n=len(ids)
            parent=H/'monet-parent-fits-v1'/key; pr=audit.receipt(parent)
            coarsepath=H/'monet-full-context-fits-v1'/key/'whole100'; wr=audit.receipt(coarsepath)
            coarse=load(coarsepath/'local.f32.npy'); prefix=load(parent/'parent100-local.f32.npy')
            childrows=0; childepochs=0
            radius=np.sqrt(np.mean(np.sum((coarse.astype(float)-coarse.mean(0,dtype=float))**2,axis=1))); audit.close(radius,r['coarse_RMS_radius'])
            for j in range(4):
                child=H/'monet-hierarchy-fits-v1'/key/f'child{j}'; cr=audit.receipt(child)
                raw=load(child/'local.f32.npy').astype(float); rows=load(H/'monet-child-graphs-v2'/key/f'child{j}/parent-indices.u32.npy')
                assert cr['epochs']==71 and cr['rows']==len(rows)==len(raw) and not cr['query_features_used_in_fit']
                childrows+=len(rows); childepochs+=len(rows)*71
                target=coarse[rows].astype(float); x=raw-raw.mean(0); y=target-target.mean(0)
                rotation,trace=orthogonal_procrustes(x,y); scale=trace/np.sum(x*x); aligned=scale*x@rotation+target.mean(0)
                saved=r['transition'][j]; transform=saved['transform']
                reconstructed=transform['scale']*raw@np.asarray(transform['rotation'])+transform['offset']
                np.testing.assert_allclose(reconstructed,aligned,atol=2e-9,rtol=1e-11)
                disp=np.linalg.norm(aligned-target,axis=1)/radius
                expected=[np.sqrt(np.mean(disp**2)),np.median(disp),np.quantile(disp,.95),disp.max()]
                np.testing.assert_allclose(expected,[saved['normalized_displacement'][k] for k in ['rms','median','p95','max']],atol=1e-11,rtol=0); transition_count+=1
            assert r['rows']==n and r['child_rows_including_overlap']==childrows and r['child_row_epochs']==childepochs
            assert r['hierarchy_row_epochs']==200*n+childepochs <= r['flat_row_epochs']==300*n
            assert r['budget_slack_row_epochs']==100*n-childepochs >= 0
            assert r['coordinate_payload_bytes']==4*d*(n+childrows) and r['identity_payload_bytes']==4*(n+childrows) and r['query_placements_for_both_levels']==2
            assert not r['query_features_used_in_fit']; budgets.append({k:r[k] for k in ['dimension','window','rows','hierarchy_row_epochs','flat_row_epochs','budget_slack_row_epochs','coordinate_payload_bytes','identity_payload_bytes']})
            local=load(OLD/key/'global-development-local.u32.npy'); lookup={int(row):i for i,row in enumerate(ids)}
            gpairs=[]
            for qid in qids[local]:
                qi=glookup[int(qid)]; lo,hi=gptr[qi:qi+2]; pairs=[(lookup[int(row)],float(m)) for row,m in zip(gids[lo:hi],gmass[lo:hi]) if int(row) in lookup]
                gpairs.append((np.array([p[0] for p in pairs],int),np.array([p[1] for p in pairs])))
            ptr=load(root/'truth-indptr.u32.npy'); truth=load(root/'truth-indices.u32.npy'); mass=load(root/'truth-weights.f64.npy')
            nn=load(root/'development-nearest.i32.npy'); cos=load(root/'development-cosine.f64.npy')
            values[d][w]={p:{case:load(folder/f'{case}-{p}-recall.f64.npy') for case in CASES} for p in ['regional','global']}
            labels[d][w]={'regional':source[qids],'global':source[qids[local]]}
            for panel in ['regional','global']:
                val=values[d][w][panel]; np.testing.assert_array_equal(val['coarse200'],load(OLD/key/f'whole100-{panel}-recall.f64.npy'))
                for case,oldcase in [('source_levels','source_zoom1'),('parent_levels','parent_zoom1')]:
                    old=load(OLD/key/f'{oldcase}-{panel}-recall.f64.npy')
                    np.testing.assert_array_equal(val[case][:,0],old[:,0]); np.testing.assert_array_equal(val[case][:,1:],val['coarse200'][:,1:])
            for case,epochs,seed,initial in [('whole300_restart',100,2026102111+100*d+w,coarsepath/'local.f32.npy'),('whole300_long',200,2026102111+100*d+w+100000,parent/'parent100-local.f32.npy')]:
                raw=load(folder/f'{case}-reference.f32.npy'); q=load(folder/f'{case}-queries.f32.npy'); rec=r['fits'][case]; fit=rec['fit']
                assert raw.shape==(n,d) and q.shape==(128,d) and np.isfinite(raw).all() and np.isfinite(q).all()
                assert rec['seed']==seed and rec['initial_path']==str(initial) and rec['total_row_epochs']==300*n
                assert fit['epochs']==epochs and fit['rows']==n and fit['kernel_restored'] and fit['direct_raw_parent_initialization'] and fit['pinned_rows']==0
                assert fit['negative_selection_range']==200000 and fit['negative_sample_scale'] is None and fit['negative_sample_scale_adaptation_samples']==128
                assert rec['query_updates']==100 and rec['query_negative_sample_rate']==60 and rec['query_seed']==42 and rec['fixed_reference_unchanged']
                for row in [7,59,117]:
                    np.testing.assert_array_equal(wrapper_single(raw,nn[[row]],cos[[row]]),q[[row]]); public_count+=1
                for row in [7,23,59,67,101,117]:
                    lo,hi=ptr[row:row+2]; audit.close(distances(raw,q[row],truth[lo:hi],mass[lo:hi]),values[d][w]['regional'][case][row]); witness_count+=1
                for row in [1,4,7,8,11,14]:
                    audit.close(distances(raw,q[local[row]],*gpairs[row]),values[d][w]['global'][case][row]); witness_count+=1
            write(OUT/'progress.json',{'status':'independent_region_checks','utc':now(),'region':key,'distance_witnesses':witness_count,'public_placement_witnesses':public_count})
    design=read(H/'monet-level-policy-prespec-v1.json')['family']['specifications']; chunks=[]; full=[]
    assert len(design)==len(summary['comparisons'])==24
    for spec,item in zip(design,summary['comparisons']):
        for k,v in spec.items(): assert item[k]==v
        d=spec['dimension']; panel=spec['panel']; rows=[values[d][w][panel][spec['candidate']]-values[d][w][panel][spec['control']] for w in range(16)]
        chunks.append(np.stack([r.mean(0) for r in rows])); full.append(np.concatenate(rows))
    delta=np.concatenate(chunks,axis=1); np.testing.assert_array_equal(delta,load(STUDY/'regional-differences.f64.npy')); boot=load(STUDY/'bootstrap-regional-differences.f64.npy'); assert boot.shape==(100000,72)
    rng=np.random.default_rng(2026102011)
    for start in range(0,100000,250):
        audit.check(); take=rng.integers(0,16,size=(250,16)); explicit=delta[take].mean(1); audit.close(explicit,boot[start:start+250])
    ci=np.quantile(boot,[.025/72,1-.025/72],axis=0).T; outcomes=[]
    for i,item in enumerate(summary['comparisons']):
        mean=chunks[i].mean(0); interval=ci[3*i:3*i+3]; audit.close(mean,item['difference']); audit.close(interval,item['family95_intervals'])
        lab=np.concatenate([labels[item['dimension']][w][item['panel']] for w in range(16)]); minimum=20 if item['panel']=='regional' else 8; cohort=[]; keys=[]
        for k in np.unique(lab):
            take=lab==k
            if take.sum()<minimum: continue
            key=names[int(k)]; keys.append(key); expected=full[i][take].mean(0); saved=item['source_cohorts'][key]
            assert saved['n']==int(take.sum()); audit.close(expected,saved['difference']); cohort.append(expected)
        assert set(keys)==set(item['source_cohorts']); macro=np.mean(cohort,axis=0) if cohort else None
        if cohort: audit.close(macro,item['source_macro_difference'])
        else: assert item['source_macro_difference'] is None
        nonnegative=int((chunks[i][:,0]>=0).sum()); tight=bool(mean[0]>=.01 and interval[0,0]>0)
        retain=bool(cohort and min(mean[1:])>=-.01 and min(macro)>=-.02 and nonnegative>=12)
        assert item['nonnegative_regions']==nonnegative and item['cohort_minimum_rows']==minimum
        assert item['tight_gain_passed']==tight and item['retention_passed']==retain and item['screen_passed']==(tight and retain); outcomes.append(tight and retain)
    leads={str(d):all(outcomes[i] for i,x in enumerate(design) if x['dimension']==d and x['candidate']=='source_levels' and x['control']!='coarse200') for d in [2,3]}
    assert leads==summary['primary_dimension_lead']
    for d in [2,3]:
        for panel in ['regional','global']:
            for case in CASES: audit.close(np.concatenate([values[d][w][panel][case] for w in range(16)]).mean(0),summary['means'][str(d)][panel][case])
    assert witness_count==768 and public_count==192 and transition_count==128
    write(OUT/'bindings.json',audit.BINDINGS); write(OUT/'budget-ledger.json',budgets)
    write(OUT/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,'study_summary_sha256':sha(STUDY/'summary.json'),'input_bindings_sha256':sha(OUT/'bindings.json'),'budget_ledger_sha256':sha(OUT/'budget-ledger.json'),'new_full_distance_witnesses':witness_count,'public_placement_witnesses':public_count,'training_similarity_transforms':transition_count,'family_metrics':72,'all100000_explicit_draws_reproduced':True,'all_gates_reproduced':True,'primary_dimension_lead':leads,'maximum_arithmetic_error':audit.MAX_ERROR,'confirmation_opened':False,'production_promotion':False,'scope':'Reused upstream qualified graphs and old fine/coarse scores with exact hashes/parity; independently checked new flat distance witnesses, public insertion, budget arithmetic, training transition geometry and all family draws. No whole new optimizer trajectory independently refit.'})

if __name__=='__main__':
    numba.set_num_threads(1)
    with threadpool_limits(limits=4): run()
