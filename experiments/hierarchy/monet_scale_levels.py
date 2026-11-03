"""Exploratory scale-separated zoom endpoints, with two 250N whole controls."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import itertools,time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H,read,write,now,sha,checked
from monet_followup_common import data,check,case_reference,WINDOWS
from monet_zoom_scores import bound_record,map_recall,exhaustive
from monet_pinned_core import fuzzy_graph,continue_layout,align
from monet_scale_scores import remap_truth
from monet_fit_canary import similarity
from umap_frozen_transform import insert,VENDOR

OUT=H/'monet-scale-levels-v1'
GLOBAL=H/'monet-expanded-global-truth-v1'
EXPANDED=H/'monet-expanded-global-scores-v1'
CASES=['full_unit','whole250_restart','whole250_long','two_levels','three_levels']
PANELS=['regional1m','global']

def region(d,w):
    numba.set_num_threads(4)
    with threadpool_limits(limits=4):return region_impl(d,w)

def region_impl(d,w):
    tick=time.monotonic();ctx=data(d,w);key=ctx['key'];folder=OUT/key;folder.mkdir();bindings={}
    def load(path):bindings[str(path)]=sha(path);return np.load(path)
    def record(path):bindings[str(path/'complete.json')]=sha(path/'complete.json');return bound_record(path)
    record(ctx['graph']);record(ctx['fit']);record(ctx['old']);record(EXPANDED/key)
    small=record(H/'monet-full-context-fits-v1'/key/'whole100');medium=record(H/'monet-scale-fits200k-v1'/key)
    n=len(ctx['ids']['1m']);n200=len(ctx['ids']['200k']);n48=len(ctx['ids']['48k']);assert n==1000000 and n200==200000
    assert medium['cases']['whole100']['total_row_epochs']==200*n200 and ctx['fr']['cases']['full_unit']['total_row_epochs']==200*n
    assert 200*(n+n200+n48)<=250*n
    values={p:{} for p in PANELS};components={p:{} for p in PANELS}
    for panel in PANELS:
        for case in ['oldwhole100','whole200k','full_unit']:
            path=ctx['old']/f'{case}-free-{panel}-recall.f64.npy' if panel=='regional1m' else EXPANDED/key/f'{case}-free-recall.f64.npy'
            components[panel][case]=load(path)
        values[panel]['full_unit']=components[panel]['full_unit']
        for case,levels in [('two_levels',['oldwhole100','full_unit','full_unit']),('three_levels',['oldwhole100','whole200k','full_unit'])]:
            values[panel][case]=np.column_stack([components[panel][level][:,k] for k,level in enumerate(levels)])
    gq=load(GLOBAL/'query-fullpos.u32.npy');ql={int(q):i for i,q in enumerate(gq)};select=np.array([ql[int(q)] for q in ctx['qids']]);assert len(select)==128
    gt,coverage=remap_truth(ctx['ids']['1m'],load(GLOBAL/'truth-indices.u32.npy'),load(GLOBAL/'truth-weights.f64.npy'),load(GLOBAL/'truth-indptr.u32.npy'),select)
    nn=load(ctx['graph']/'development-nearest.i32.npy');cos=load(ctx['graph']/'development-cosine.f64.npy')
    graph,_,_=fuzzy_graph(load(ctx['graph']/'neighbors-with-self.i32.npy'),load(ctx['graph']/'cosdist-with-self.f32.npy'),ctx['fr']['fit_seed'])
    from monet_scale_graphs import array_sha
    graphhash={k:array_sha(getattr(graph,k)) for k in ['indptr','indices','data']};fits={};a=ctx['fr']['cases']['parent100']['alignment']
    for case,initialname,epochs,seed in [('whole250_restart','full_unit',50,2026102321+100*d+w),('whole250_long','parent100',150,2026102321+100*d+w+100000)]:
        initialpath=ctx['fit']/f'{initialname}-local.f32.npy';initial=load(initialpath);numba.set_num_threads(4)
        raw,fit=continue_layout(initial,graph,epochs,seed,None,check,negative_range=n,negative_scale=1.,adaptation_samples=0)
        numba.set_num_threads(1);q,ins=insert(raw,nn,cos,check=check);assert ins['fixed_reference_unchanged']
        ref=(align(raw,a)-ctx['center'])*ctx['scale'];free=(align(q,a)-ctx['center'])*ctx['scale']
        np.save(folder/f'{case}-reference-raw.f32.npy',raw);np.save(folder/f'{case}-query-raw.f32.npy',q);np.save(folder/f'{case}-query-free.f64.npy',free)
        for panel,truth in [('regional1m',ctx['source']['regional1m']['1m']),('global',gt)]:
            values[panel][case],_=map_recall(ref,free,*truth,15,[15,250,2000]);np.testing.assert_allclose(values[panel][case],exhaustive(ref,free,*truth),atol=1e-14,rtol=0)
        fits[case]={'seed':seed,'initial_path':str(initialpath),'fit':fit,'total_row_epochs':250*n,'placement_updates':100,'placement_negative_sample_rate':60,'placement_seed':42,'fixed_reference_unchanged':True,'reference_array_sha256':array_sha(ref),'free_query_array_sha256':array_sha(free)}
        write(folder/'progress.json',{'status':'250N_control_fitted_and_scored','utc':now(),'case':case})
    transitions=[];geos={pop:case_reference(ctx,case)[0] for pop,case in [('48k','oldwhole100'),('200k','whole200k'),('1m','full_unit')]}
    for fine,coarse in [('48k','200k'),('200k','1m')]:
        common,fi,ci=np.intersect1d(ctx['ids'][fine],ctx['ids'][coarse],return_indices=True);assert len(common)>1024
        target=geos[coarse];radius=np.sqrt(np.mean(np.sum((target-target.mean(0))**2,axis=1)))
        moved,t=similarity(geos[fine][fi],target[ci],np.ones(len(common)));displacement=np.linalg.norm(moved-target[ci],axis=1)/radius
        transitions.append({'fine':fine,'coarse':coarse,'shared_training_rows':len(common),'transform':t,'coarse_RMS_radius':float(radius),'normalized_displacement':{'rms':float(np.sqrt(np.mean(displacement**2))),'median':float(np.median(displacement)),'p95':float(np.quantile(displacement,.95)),'max':float(displacement.max())}})
    for panel in PANELS:
        for case in CASES:np.save(folder/f'{case}-{panel}-recall.f64.npy',values[panel][case])
    costs={case:{'row_epochs':200*rows,'coordinate_payload_bytes':4*d*rows,'identity_payload_bytes':4*rows,'query_placements':placements,'slack_vs_flat250':250*n-200*rows} for case,rows,placements in [('two_levels',n+n48,2),('three_levels',n+n200+n48,3)]}
    receipt={'status':'complete','utc':now(),'dimension':d,'window':w,'rows':{k:len(v) for k,v in ctx['ids'].items()},'costs':costs,'fits':fits,'graph_unpruned_array_sha256':graphhash,'alignment':a,'canonical_center':ctx['center'].tolist(),'canonical_scale':ctx['scale'],'transitions':transitions,'input_bindings':bindings,'files':{p.name:sha(p) for p in folder.glob('*.npy')},'seconds':time.monotonic()-tick,'query_features_used_in_fit':False,'confirmation_opened':False}
    write(folder/'complete.json',receipt);return d,w,values,receipt

def analyze(values):
    specs=read(H/'monet-scale-levels-prespec-v1.json')['family']['specifications'];chunks=[];full=[]
    for s in specs:
        rows=[values[s['dimension']][w][s['panel']][s['candidate']]-values[s['dimension']][w][s['panel']][s['control']] for w in WINDOWS];chunks.append(np.stack([r.mean(0) for r in rows]));full.append(np.concatenate(rows))
    delta=np.concatenate(chunks,axis=1);assert delta.shape==(4,72);draws=np.array(list(itertools.product(range(4),repeat=4)),np.uint8);boot=delta[draws].mean(1);ci=np.quantile(boot,[.025/72,1-.025/72],axis=0).T
    for name,v in [('regional-differences.f64.npy',delta),('bootstrap-draws.u8.npy',draws),('bootstrap-exact-regional.f64.npy',boot)]:np.save(OUT/name,v)
    source=np.load(H/'monet-identity-metadata-v1/source.u8.npy',mmap_mode='r');names=read(H/'monet-identity-metadata-v1/summary.json')['source_names'];labels={d:np.concatenate([source[np.load(H/'monet-regional-roles-v1'/f'{d}d-w{w:02d}'/'development-fullpos.u32.npy')] for w in WINDOWS]) for d in [2,3]};results=[]
    for i,s in enumerate(specs):
        lab=labels[s['dimension']];cohorts={names[int(k)]:{'n':int((lab==k).sum()),'difference':full[i][lab==k].mean(0).tolist()} for k in np.unique(lab) if (lab==k).sum()>=20};macro=np.mean([x['difference'] for x in cohorts.values()],axis=0) if cohorts else None
        mean=chunks[i].mean(0);interval=ci[3*i:3*i+3];count=int((chunks[i][:,0]>=0).sum());tight=bool(mean[0]>=.01 and interval[0,0]>0);keep=bool(cohorts and min(mean[1:])>=-.01 and min(macro)>=-.02 and count>=3)
        results.append({**s,'difference':mean.tolist(),'family95_intervals':interval.tolist(),'source_cohorts':cohorts,'source_macro_difference':None if macro is None else macro.tolist(),'nonnegative_regions':count,'tight_gain_passed':tight,'retention_passed':keep,'screen_passed':tight and keep})
    leads={str(d):all(x['screen_passed'] for x in results if x['dimension']==d and x['candidate']=='three_levels' and x['control']!='full_unit') for d in [2,3]}
    return {'family_size':72,'regional_resamples':256,'comparisons':results,'primary_dimension_lead':leads,'means':{str(d):{p:{c:np.concatenate([values[d][w][p][c] for w in WINDOWS]).mean(0).tolist() for c in CASES} for p in PANELS} for d in [2,3]}}

def run():
    tick=time.monotonic();intent=read(H/'monet-scale-levels-intent-v1.json');write(OUT/'contract.json',intent)
    for path,digest in intent['input_sha256'].items():checked(path,digest)
    for n,digest in read(VENDOR/'manifest.json').items():checked(VENDOR/n,digest)
    values={2:{},3:{}};records=[]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(region,d,w) for d in [2,3] for w in WINDOWS]
        for future in as_completed(futures):
            d,w,v,r=future.result();values[d][w]=v;records.append(r);write(OUT/'progress.json',{'status':'scale_level_controls_and_endpoints','utc':now(),'completed_regions':len(records),'total_regions':8})
    result=analyze(values)
    write(OUT/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,**result,'regions':sorted(records,key=lambda r:(r['dimension'],r['window'])),'files':{p.name:sha(p) for p in OUT.glob('*.npy')},'confirmation_opened':False,'production_promotion':False,'scope':'Exploratory fixed-level regional zoom recipe on exposeddevelopment. Old level optimizers differ; not hierarchy-only causality, one staticmap, nestedranklist or freshconfirmation.'})

if __name__=='__main__':
    with threadpool_limits(limits=4):run()
