"""H40: population growth for three frozen learned chart functions."""
from .common import *
from . import chart_piecewise as piece, finer_atlas_evaluate as exact
from . import full_window_population as full
from .window_population_evaluate import groups,add_metadata,pair,feature_names
from .hierarchy_score_ids_v3 import canonical_subtruth
from .hierarchy_seams import features
from .window_population_partition_score_v2 import identical_arrays
from experiments.universality_capacity_20261028 import profiles,observed_training,sources
from experiments.benchmark_20261019 import truth,metrics
import numpy as np
import sys
import time

REG=ROOT/'registrations/hierarchy-chart-population-v1.json'
QUAL=ROOT/'reports/hierarchy-chart-population-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-chart-population-enrollment-v1.json'
EXPERIMENT='UC-B2-H40-chart-population-v1'
CELLS=('baseline','depth','piecewise')
POPULATIONS=('4000000','4000000-fixed1000000')
COUNT=4000000
BOUND=2400
parent=piece.parent


def directory(ds):return ROOT/'hierarchy'/ds/'chart-population-v1'
def raw_sha(v):return hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    assert r['cells']==list(CELLS) and r['populations']==list(POPULATIONS)
    return r


def qualify():
    start=time.monotonic();registry();rng=np.random.default_rng(30103140);records=[]
    for kind in ('random','duplicates','all_tied'):
        ids=(rng.permutation(2048)*17+5).astype(np.int64);ro=np.arange(2048)%16;qi=ids[:64];qo=ro[:64]
        x=rng.normal(size=(2048,19)).astype(np.float32);rm=rng.normal(size=(2048,3)).astype(np.float32)
        if kind=='duplicates':x[:32]=x[0];rm[:96]=0
        if kind=='all_tied':rm[:]=0
        qm=rm[:64].copy();small=truth.build_truth(x[:64],x[:1024],qi,ids[:1024],'cosine')
        current=truth.build_truth(x[:64],x,qi,ids,'cosine')
        fixed=dict(small,reference_ids_sha256=truth.array_sha256(ids),reference_ids_set_sha256=truth.array_sha256(np.sort(ids)))
        values={}
        for label,count,tr in [('small',1024,small),('current',2048,current),('fixed',2048,fixed)]:
            v=exact.partitioned_score(qm,rm[:count],qi,ids[:count],tr,qo,ro[:count])
            oracle=exact.independent_oracle(qm,rm[:count],qi,ids[:count],tr,qo,ro[:count],v)
            pools=[ids[:count][ro[:count]==owner] for owner in qo]
            kw=dict(eligible_offsets=np.r_[0,np.cumsum([len(p) for p in pools])],eligible_ids=np.concatenate(pools))
            dense=metrics.score_exact(qm,rm[:count],qi,ids[:count],tr,scaled_fractions=(.0001,.001,.01),**kw)
            for k in ('recall','coverage','rank_strictly_closer','rank_tie_count'):assert np.array_equal(v[k],dense[k]),k
            ix=np.r_[63:0:-1,0,7];sub=canonical_subtruth(tr,ix,qi[ix])
            reordered=exact.partitioned_score(qm[ix],rm[:count],qi[ix],ids[:count],sub,qo[ix],ro[:count])
            identical_arrays(reordered,profiles.subset(v,ix));values[label]=v
            records.append(dict(kind=kind,readout=label,oracle=oracle,reorder_duplicate_exact=True))
        a,b=values['small'],values['fixed']
        assert np.all(b['rank_strictly_closer']>=a['rank_strictly_closer'])
        assert np.all(b['rank_tie_count']>=a['rank_tie_count'])
        assert np.all(b['recall'][:,:3]<=a['recall'][:,:3]+1e-12)
    immutable(QUAL,dict(status='passed',registration=bind(REG),fixtures=records,
        inherited_inference='Exact frozen H25/H37/H39 canonical prediction functions; real fullprefix and all5120queries must match original outcomes exactly.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def request(models,x,parent_owner,fine_owner):
    result={}
    for cell,(model,mean,scale) in models.items():
        result[cell]=piece.predict(model,x,fine_owner,mean,scale) if cell=='piecewise' else parent.predict(model,x,parent_owner,mean,scale)
    return result


def run(ds):
    start=time.monotonic();r=registry();out=directory(ds);out.mkdir(parents=True,exist_ok=True)
    def finish(status,reason,**extra):
        immutable(out/'attempt.json',dict(status='complete',scientific_status=status,reason=reason,registration=bind(REG),
            elapsed_seconds=time.monotonic()-start,completed_utc=now(),**extra))
    if not QUAL.exists() or read(QUAL)['status']!='passed':finish('unresolved','Numerical qualification unavailable');return
    inp=r['inputs'][ds];pre=read(checked(inp['support_prepare']));role=np.load(checked(pre['roles']))
    rp=np.load(checked(read(checked(inp['root_projection']))['arrays']))
    cohort=np.load(checked(read(checked(inp['cohort_projection']))['arrays']))
    fine=np.load(checked(r['fine_states'][ds]));source=sources.Source(ds)
    assert bind(source.role_path)==r['source_roles'][ds] and source.source_bindings==pre['source_bindings']
    ref=source.role('reference_clean',COUNT);ri=np.asarray(ref.ids,np.int64);qi=np.asarray(role['query_ids'],np.int64)
    assert np.array_equal(ri,role['reference_ids']) and len(qi)==5120
    q,pos,_=parent.atlas.query_pack(ds,parent.atlas.registry());qx=q['vectors'][pos];assert np.array_equal(q['ids'][pos],qi)
    qo,ro=rp['query_owner'],rp['reference_owner'];fq,fr=fine['query_owner'],fine['reference_owner']
    assert len(ro)==COUNT and len(fr)==COUNT and np.array_equal(fq//4,qo) and np.array_equal(fr//4,ro)
    assert np.array_equal(parent.spatial.route(rp['queries_global'],fine,6)-64,fq)
    assert np.array_equal(parent.spatial.route(rp['reference_global'],fine,6)-64,fr)
    models={c:piece.load_model(checked(r['fits'][ds][c])) for c in CELLS}
    bulk=np.tile(np.arange(4096,5120),16);times=[]
    for repeat in range(2):
        tick=time.monotonic();z=request(models,qx[bulk],qo[bulk],fq[bulk]);times.append(time.monotonic()-tick)
        if repeat:
            for c in CELLS:assert np.array_equal(z[c],old[c])
        old=z
    io_old=read(checked(inp['root_projection']))['source_read_seconds']
    forecast=4*times[-1]*(COUNT+len(qi))/len(bulk)+2*io_old+600
    remaining=BOUND-(time.monotonic()-start)
    cp=out/'projection-cost.json';immutable(cp,dict(status='admitted' if forecast<remaining else 'resource_limited',
        registration=bind(REG),cold_warm_seconds=times,inherited4m_source_seconds=io_old,
        forecast_remaining_seconds=forecast,available_seconds=remaining,
        formula='4*warm16384allthree*(4M+5120)/16384+2*old4MsourceIO+600 for exactprefix, calibration, sixprofiles and output.',created_utc=now()))
    if forecast>=remaining:source.close();finish('unresolved','Registered projection cost gate',cost=bind(cp));return
    qz=request(models,qx,qo,fq)
    for c in CELLS:
        with np.load(checked(r['one_million'][ds][c]['queries'])) as old:assert np.array_equal(qz[c],old['queries_d3'])
    for ix in (np.array([0]),np.arange(31,-1,-1),np.r_[32:64,0:32,0]):
        z=request(models,qx[ix],qo[ix],fq[ix])
        for c in CELLS:assert np.array_equal(z[c],qz[c][ix])
    rm={c:np.empty((COUNT,3),np.float32) for c in CELLS};order=np.argsort(ref.rows,kind='stable')
    load_s=predict_s=0.;digest=hashlib.sha256()
    for begin in range(0,COUNT,20000):
        ix=order[begin:begin+20000];tick=time.monotonic();v=ref[ix];load_s+=time.monotonic()-tick
        digest.update(ix.tobytes());digest.update(v.tobytes());tick=time.monotonic();z=request(models,v,ro[ix],fr[ix]);predict_s+=time.monotonic()-tick
        for c in CELLS:rm[c][ix]=z[c]
        if begin%200000==0:write(out/'live.json',dict(status='running',phase='projection',rows=begin+len(ix),source_seconds=load_s,prediction_seconds=predict_s,updated_utc=now()))
    ix=np.array([0,999999,1000000,COUNT-1,0]);z=request(models,ref[ix],ro[ix],fr[ix])
    identities={}
    for c in CELLS:
        assert np.array_equal(z[c],rm[c][ix]);sha1m=raw_sha(rm[c][:1000000])
        assert sha1m==r['one_million'][ds][c]['reference_array_sha256'],c
        identities[c]=dict(full_reference_sha256=raw_sha(rm[c]),prefix1m_sha256=sha1m,queries_sha256=raw_sha(qz[c]))
    path=out/'queries.npz';np.savez_compressed(path,**{c:qz[c] for c in CELLS})
    projection=out/'projection.json';immutable(projection,dict(status='complete',registration=bind(REG),dataset=ds,queries=bind(path),
        fits=r['fits'][ds],identities=identities,query_ids_sha256=truth.array_sha256(qi),reference_ids_sha256=truth.array_sha256(ri),
        source_stream_sha256=digest.hexdigest(),source_read_seconds=load_s,prediction_seconds=predict_s,source_pca_verified_rows=source.verified_rows,
        old1m_coordinates_all5120queries_exact=True,reverse_singleton_duplicate_reference_witness_exact=True,
        visibility='Same16parentowners andexactoverview/finerouter; finerouter changes internalfunction only.',
        retention='Full4M coordinates exist onlyinRAM; allthreeoriginal1Mprefix hashes exact. Smallqueries andsufficientstatistics retained. Reconstructionisnewcost.',completed_utc=now()))
    truths={p:observed_training.load_truth(checked(inp['current_truth' if p=='4000000' else 'fixed_truth']).parent) for p in POPULATIONS}
    for tr in truths.values():assert tr['query_ids_sha256']==truth.array_sha256(qi) and tr['reference_ids_sha256']==truth.array_sha256(ri)
    cal=np.arange(4096,5120);witness=np.array([cal[qo[cal]==i][0] for i in range(16)],np.int64)
    pilot=np.unique(np.r_[np.arange(4096,4352),witness]);selected=role['selected_positions'];calibration=[];elapsed=0.
    for c in CELLS:
        for p,tr in truths.items():
            tick=time.monotonic();sub=canonical_subtruth(tr,pilot,qi[pilot]);v=exact.partitioned_score(qz[c][pilot],rm[c],qi[pilot],ri,sub,qo[pilot],ro);seconds=time.monotonic()-tick;elapsed+=seconds
            ix=np.searchsorted(pilot,witness);oracle=exact.independent_oracle(qz[c][witness],rm[c],qi[witness],ri,canonical_subtruth(tr,witness,qi[witness]),qo[witness],ro,profiles.subset(v,ix))
            calibration.append(dict(cell=c,population=p,pilot_seconds=seconds,oracle=oracle))
    forecast=4*elapsed*len(selected)/len(pilot)+180;remaining=BOUND-(time.monotonic()-start)
    cp=out/'score-cost.json';immutable(cp,dict(status='admitted' if forecast<remaining else 'resource_limited',registration=bind(REG),
        calibration=calibration,pilot_rows=len(pilot),forecast_remaining_seconds=forecast,available_seconds=remaining,
        formula='4*sum(all6 full4M calibration rank times)*1024/pilotrows+180; only calibration role before gate.',created_utc=now()))
    if forecast>=remaining:source.close();finish('unresolved','Registered full-reference score cost gate',projection=bind(projection),cost=bind(cp));return
    results=[]
    for c in CELLS:
        density=full.density(rm[c],ro);previous=None;source_dist=None
        for p,tr in truths.items():
            tick=time.monotonic();use=canonical_subtruth(tr,selected,qi[selected]);v=exact.partitioned_score(qz[c][selected],rm[c],qi[selected],ri,use,qo[selected],ro);rank_s=time.monotonic()-tick
            top=v['map_top15_reference_positions'];assert (top>=0).all()
            if previous is None:
                unique,inverse=np.unique(top,return_inverse=True);x=ref[unique];lookup=inverse.reshape(top.shape);source_dist=np.empty(top.shape,np.float64)
                for i in range(len(selected)):source_dist[i]=truth.source_distances(qx[selected[i]],x[lookup[i]],'cosine')
            else:assert np.array_equal(top,previous['map_top15_reference_positions'])
            v.update(top15_source_distance_excess=np.maximum(source_dist-use['cutoff'][:,None],0),inverse_budget=profiles.inverse_budgets(v))
            add_metadata(v,role,selected,cohort);assert np.array_equal(v['query_owner'],qo[selected])
            teacher=read(checked(r['teacher_profiles'][ds][p]));old=dict(np.load(checked(teacher['per_query'])))
            pair(old,v);assert np.array_equal(old['eligible_reference_count'],v['eligible_reference_count'])
            npz=out/f'{p}-{c}.npz';np.savez_compressed(npz,**{k:a for k,a in v.items() if isinstance(a,np.ndarray)})
            prof=out/f'{p}-{c}.json';oracle=next(x['oracle'] for x in calibration if x['cell']==c and x['population']==p)
            immutable(prof,dict(status='complete',registration=bind(REG),dataset=ds,cell=c,population=p,references=COUNT,queries=len(selected),
                per_query=bind(npz),projection=bind(projection),truth_manifest=inp['current_truth' if p=='4000000' else 'fixed_truth'],
                groups=groups(v),density=density,calibration_oracle=oracle,rank_seconds=rank_s,
                validity='Exactall1Mprefix/queries/frozenfunctions/roles andall16ownerfull4MFP64oracles. Coverage andeligiblecounts equalnative16windowteacher.',
                mechanism='Frozenlearnedmap populationcompetition, changed source targets andmodelinteractions; no refit ornewteacher.',
                utility='Fullsixbudgets/tails/zero/coverage/inversereachability/sourceexcess/density/ownerboundarycohorts.',
                uncertainty='Conditionalfixedfits/exposed1024families only; nofit/drawreplication/simultaneousintervals/confirmation.',promotion='Not assessed',completed_utc=now()))
            results.append(bind(prof));previous=v
    source.close();finish('complete','All three frozen functions and both target readouts qualified',projection=bind(projection),profiles=results)


def cohorts(v):
    g=dict(all=np.arange(len(v['query_ids'])),original_source_boundary=np.flatnonzero(v['boundary']),original_source_interior=np.flatnonzero(~v['boundary']),
        overview_boundary=np.flatnonzero(v['overview_boundary']),overview_interior=np.flatnonzero(~v['overview_boundary']))
    g.update({f'overview_window_{i}':np.flatnonzero(v['query_owner']==i) for i in range(16)})
    return g


def compare(ds):
    r=registry();out=directory(ds);out.mkdir(parents=True,exist_ok=True);data={};bindings={}
    for c in ('teacher',*CELLS):
        for p in ('1000000',*POPULATIONS):
            path=Path(r['teacher_profiles'][ds][p]['path']) if c=='teacher' else Path(r['one_million'][ds][c]['profile']['path']) if p=='1000000' else out/f'{p}-{c}.json'
            if not path.exists():continue
            if c=='teacher':checked(r['teacher_profiles'][ds][p])
            elif p=='1000000':checked(r['one_million'][ds][c]['profile'])
            v=read(path);key=(p,c);data[key]=dict(np.load(checked(v['per_query'])));bindings[key]=bind(path)
    comparisons=[];density=[];interactions=[];unavailable=[]
    def summarize(delta,base):return {name:profiles.mean_intervals(delta[ix],base['query_families'][ix]) for name,ix in cohorts(base).items() if len(ix)>=30}
    for p in POPULATIONS:
        for c,control in [(c,'baseline') for c in ('depth','piecewise')]+[(c,'teacher') for c in CELLS]:
            a,b=(p,control),(p,c);name=p+'-'+c+'_minus_'+control
            if a not in data or b not in data:unavailable.append(name);continue
            va,vb=data[a],data[b];pair(va,vb);g=summarize(features(vb)-features(va),vb);ci=np.asarray(g['all']['ci95_percentile'])
            gates=dict(useful_B15=bool(ci[0,0]>.005),B2000_guard=bool(ci[2,0]>=-.005),zero_B15_guard=bool(ci[6,1]<=.01)) if control=='baseline' else dict(B15_noninferiority=bool(ci[0,0]>=-.005),B250_noninferiority=bool(ci[1,0]>=-.005),B2000_noninferiority=bool(ci[2,0]>=-.005),zero_B15_guard=bool(ci[6,1]<=.01))
            comparisons.append(dict(name=name,population=p,cell=c,control=control,primary=p=='4000000',before=bindings[a],after=bindings[b],groups=g,registered_utility=gates))
    for c in ('teacher',*CELLS):
        keys=[('1000000',c),('4000000-fixed1000000',c),('4000000',c)]
        if not all(k in data for k in keys):unavailable.append('density-'+c);continue
        small,fixed,current=[data[k] for k in keys];pair(small,fixed,same_budgets=False);pair(fixed,current,same_truth=False,same_coverage=False)
        assert np.all(fixed['rank_strictly_closer']>=small['rank_strictly_closer']) and np.all(fixed['rank_tie_count']>=small['rank_tie_count'])
        assert np.all(fixed['recall'][:,:3]<=small['recall'][:,:3]+1e-12)
        for a,b,label in [(0,1,'fixed1m_target_competition'),(1,2,'changed_source_targets'),(0,2,'total_population_change')]:
            va,vb=data[keys[a]],data[keys[b]];density.append(dict(cell=c,name=label,before=bindings[keys[a]],after=bindings[keys[b]],groups=summarize(features(vb)-features(va),vb)))
    for c in ('depth','piecewise'):
        for p in POPULATIONS:
            keys=[(p,c),(p,'baseline'),('1000000',c),('1000000','baseline')]
            if not all(k in data for k in keys):unavailable.append('interaction-'+p+'-'+c);continue
            a,b,sa,sb=[data[k] for k in keys];pair(a,b);pair(sa,sb);pair(sb,b,same_truth=p.endswith('fixed1000000'),same_coverage=p.endswith('fixed1000000'),same_budgets=False)
            delta=features(a)-features(b)-features(sa)+features(sb)
            interactions.append(dict(cell=c,population=p,definition='(candidate-minus-H25 at4M)-(candidate-minus-H25 at1M)',inputs=[bindings[k] for k in keys],groups=summarize(delta,a),new_gate=None))
    immutable(out/'contrasts.json',dict(status='complete',registration=bind(REG),dataset=ds,scientific_status='partial' if unavailable else 'complete',
        comparisons=comparisons,density=density,interactions=interactions,unavailable=unavailable,
        feature_names=feature_names(next(iter(data.values()))),scope='Exact paired functions/windows at1M/4M. Conditionalfamilyintervals; no fitreplication,transfer,learnedscalesharing orpromotion. Resource-limited outcomes stay unresolved.',completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
