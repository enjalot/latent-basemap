"""UNADMITTED synthetic numerical qualification; no CLI or corpus discovery.

Only a separately admitted, supervised phase-B stage may call these functions.
The exact R1 overlap fixture is reconstructed independently of its old script,
which has executable top-level code. This module has not been numerically run.
"""
from __future__ import annotations

import copy
from fractions import Fraction as F
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch

from . import p1_assets as assets
from . import p1_components as components
from . import p1_events as events
from . import p1_training as training


def require(condition, message):
    if not bool(condition):raise AssertionError(message)


def tensor_graph(csr,device):
    values={key:torch.as_tensor(csr[key],device=device) for key in ('offsets','targets','row_cdf','row_mass')}
    return events.CSR(**values,maximum_degree=csr['maximum_degree'])


def synthetic_case(*,empty=False,asymmetric=False):
    """Independent exact-arithmetic source law, including incoming positives."""
    if empty:
        member={0:{0},1:{0}};families=[0,1];undirected=[(0,1,1)]
    else:
        member={0:{0},1:{0,1},2:{0,1},3:{1},4:{1},5:{0},6:{0,1},7:{0}}
        families=[0,1,2,3,4,0,6,7]
        undirected=[(0,1,1),(1,2,2),(2,3,3),(3,4,1),(4,0,4),(5,3,2),(6,4,1)]
    edges={(i,j):F(w) for i,j,w in undirected}
    if not asymmetric:edges.update({(j,i):F(w) for i,j,w in undirected})
    return case_from_law(member,families,edges)


def case_from_law(member,families,edges):
    n=len(member);charts=max(set.union(*member.values()))+1
    families=np.asarray(families,np.int64)
    legal={(i,j):w for (i,j),w in edges.items() if i!=j and families[i]!=families[j]}
    shared={(i,j):member[i]&member[j] for i,j in legal}
    alpha={(c,i,j):w/len(shared[i,j]) for (i,j),w in legal.items() for c in shared[i,j]}
    members={c:[i for i in range(n) if c in member[i]] for c in range(charts)}
    degrees={(c,i):sum((w for (d,a,_),w in alpha.items() if d==c and a==i),F(0))
             for c in members for i in members[c]}
    chart_mass={c:sum((v for (d,_),v in degrees.items() if c==d),F(0)) for c in members}
    mass=sum(chart_mass.values(),F(0));positive_count=sum(v>0 for v in degrees.values())
    allowed_global={i:[j for j in range(n) if i!=j and families[i]!=families[j]
                       and (i,j) not in legal and (j,i) not in legal] for i in range(n)}
    allowed={(c,i):[j for j in members[c] if j in allowed_global[i]] for c in members for i in members[c]}
    positive_target={key:value/mass for key,value in alpha.items()}
    negative_target={};empty_mass=F(0);zero_degree_mass=F(0)
    for c in members:
        for i in members[c]:
            prob=chart_mass[c]/mass/len(members[c]);choices=allowed[c,i]
            if not choices:empty_mass+=prob
            else:
                for j in choices:negative_target[c,i,j]=prob/len(choices)
                if not degrees[c,i]:zero_degree_mass+=prob
    positive_mean=sum((p*(F(1,7)+c+F((i+1)*(j+2),13)) for (c,i,j),p in positive_target.items()),F(0))
    negative_mean=5*sum((p*F(3*c+2*i+j+1,11) for (c,i,j),p in negative_target.items()),F(0))
    ordered=sorted(legal)
    a=np.asarray([i for i,j in ordered],np.int32);b=np.asarray([j for i,j in ordered],np.int32)
    w=np.asarray([float(legal[key]) for key in ordered],np.float32)
    membership=np.asarray([[c in member[i] for c in range(charts)] for i in range(n)],bool)
    return dict(n=n,charts=charts,member=member,members=members,families=families,a=a,b=b,w=w,
                membership=membership,alpha=alpha,degrees=degrees,chart_mass=chart_mass,mass=mass,
                positive_count=positive_count,positive_target=positive_target,negative_target=negative_target,
                allowed_global=allowed_global,allowed=allowed,empty_mass=empty_mass,
                zero_degree_mass=zero_degree_mass,positive_mean=positive_mean,negative_mean=negative_mean)


def prepare_fixture(case,device,*,compact=False):
    a,b,w,filter_record=assets.canonical_edges(case['a'],case['b'],case['w'],case['n'],case['families'])
    original=tensor_graph(assets.csr_from_sorted(a,b,w,case['n']),device)
    local_data=assets.local_incidence_graph(a,b,w,case['membership'],allow_overlap_fixture=not compact)
    local=tensor_graph(local_data['csr'],device)
    allowed=np.zeros((case['charts'],case['n']),np.int64)
    postings=[];offsets=[0]
    for c in range(case['charts']):
        postings.extend(case['members'][c]);offsets.append(len(postings))
        for i in case['members'][c]:allowed[c,i]=len(case['allowed'][c,i])
    family=torch.as_tensor(case['families'],device=device)
    if compact:
        membership=np.asarray([next(iter(case['member'][i])) for i in range(case['n'])],np.int32)
        union=assets.bidirectional_positive_union(a,b,case['n'])
        produced=assets.complement_counts(case['families'],*union,membership=membership,charts=case['charts'])
        require(np.array_equal(produced['allowed_counts'],[allowed[membership[i],i] for i in range(case['n'])]),'Compact top-one complement counts differ from enumerated sets')
        require(np.array_equal(produced['posting_offsets'],offsets) and np.array_equal(produced['posting_rows'],postings),'Compact top-one postings differ from declared memberships')
        complement=events.Complement(original,family,torch.as_tensor(produced['allowed_counts'],device=device),
            memberships=torch.as_tensor(produced['membership'],device=device),
            posting_offsets=torch.as_tensor(produced['posting_offsets'],device=device),
            posting_rows=torch.as_tensor(produced['posting_rows'],device=device))
    else:
        complement=events.Complement(original,family,torch.as_tensor(allowed,device=device),
            posting_offsets=torch.tensor(offsets,device=device,dtype=torch.int64),
            posting_rows=torch.tensor(postings,device=device,dtype=torch.int32))
    identity={k:'synthetic-fixture-v1' for k in ('positive_graph','original_exclusion_graph','ordered_source_rows',
              'families','memberships','event_implementation','rng_implementation')}
    stream=events.LocalStream(local,complement,
        torch.as_tensor(local_data['incidence_rows'],device=device),
        torch.as_tensor(local_data['incidence_charts'],device=device),
        torch.as_tensor(local_data['chart_mass'],device=device),identity=identity)
    return original,local_data,stream,identity


class ExposureOracle:
    """Independent histograms from actual accepted endpoints, not counter totals."""
    def __init__(self,stream):
        self.local=isinstance(stream,events.LocalStream)
        names=['anchor_counts','source_positive_counts','uniform_row_counts','edge_counts',
               'negative_anchor_counts','negative_endpoint_counts','empty_negative_anchor_counts']
        if self.local:names+=['positive_endpoint_incidence_counts','chart_positive_counts','chart_negative_counts',
                             'chart_empty_negative_counts','chart_negative_attempts']
        self.counts={name:np.zeros(tuple(getattr(stream,name).shape),np.int64) for name in names}
        self.incidence=None
        if self.local:
            rows=stream.incidence_rows.cpu().tolist();charts=stream.incidence_charts.cpu().tolist()
            self.incidence={(int(c),int(i)):position for position,(c,i) in enumerate(zip(charts,rows))}
        offsets=stream.graph.offsets.cpu().tolist();targets=stream.graph.targets.cpu().tolist()
        self.edge={(row,int(targets[e])):e for row in range(len(offsets)-1) for e in range(offsets[row],offsets[row+1])}
        self.attempts=0;self.empty=0

    def positions(self,rows,charts):
        if not self.local:return rows
        return np.asarray([self.incidence[int(c),int(i)] for c,i in zip(charts.ravel(),rows.ravel())],np.int64).reshape(rows.shape)

    def observe(self,pack,statistics):
        a=pack.anchor.cpu().numpy();p=pack.positive.cpu().numpy()
        pc=pack.positive_chart.cpu().numpy() if self.local else None
        na=pack.negative_anchor.cpu().numpy();ne=pack.negative.cpu().numpy()
        nc=pack.negative_chart.cpu().numpy() if self.local else None
        present=pack.negative_present.cpu().numpy();apos=self.positions(a,pc)
        npos=self.positions(na,nc);epos=self.positions(ne,nc)
        def add(name,indices,values=1):np.add.at(self.counts[name],np.asarray(indices).ravel(),np.asarray(values).ravel() if np.ndim(values) else values)
        add('anchor_counts',apos);add('source_positive_counts',a);add('source_positive_counts',p)
        add('edge_counts',[self.edge[int(i),int(j)] for i,j in zip(apos,p)])
        add('negative_anchor_counts',npos);add('negative_endpoint_counts',epos[present]);add('empty_negative_anchor_counts',npos[~present])
        if pack.uniform_rows is not None:add('uniform_row_counts',pack.uniform_rows.cpu().numpy())
        if self.local:
            add('positive_endpoint_incidence_counts',apos);add('positive_endpoint_incidence_counts',self.positions(p,pc))
            add('chart_positive_counts',pc);add('chart_negative_counts',nc);add('chart_empty_negative_counts',nc[~present])
            add('chart_negative_attempts',nc,statistics['attempts_by_event'].cpu().numpy())
        self.attempts+=int(statistics['negative_attempts']);self.empty+=int((~present).sum())

    def compare(self,stream):
        for name,expected in self.counts.items():
            require(np.array_equal(getattr(stream,name).cpu().numpy(),expected),'Wrong scientific exposure indexing: '+name)
        require(stream.negative_attempts==self.attempts and stream.empty_negative_events==self.empty,'Wrong aggregate exposure')


def check_exact_laws(case,local_data):
    """Compare constructed CDF law against independent rational enumeration."""
    csr=local_data['csr'];rows=local_data['incidence_rows'];charts=local_data['incidence_charts']
    mass=float(case['mass']);errors=[];observed_positive={}
    for incidence,(c,i) in enumerate(zip(charts,rows)):
        degree=case['degrees'][int(c),int(i)]
        require(csr['row_mass'][incidence]==float(degree),'Incorrect incidence weighted degree')
        lo,hi=csr['offsets'][incidence:incidence+2]
        widths=np.diff(csr['row_cdf'][lo:hi],prepend=0.)
        for position,j in enumerate(csr['targets'][lo:hi]):
            key=(int(c),int(i),int(j));prob=widths[position]/case['positive_count']
            importance=case['positive_count']*float(degree)/mass
            observed_positive[key]=prob*importance
            errors.append(abs(observed_positive[key]-float(case['positive_target'][key])))
    require(set(observed_positive)==set(case['positive_target']),'Constructed local support changed')
    require(max(errors,default=0.)<1e-14,'CDF/importance measure differs from exact alpha/W')
    require(np.array_equal(local_data['chart_mass'],[float(case['chart_mass'][c]) for c in range(case['charts'])]),'Chart masses changed')
    require(len(np.flatnonzero(csr['row_mass']))==case['positive_count'],'Positive incidence count changed')
    return dict(positive_expectation=str(case['positive_mean']),negative_expectation_rho5=str(case['negative_mean']),
                retained_mass=str(case['mass']),empty_mass=str(case['empty_mass']),
                zero_degree_negative_mass=str(case['zero_degree_mass']),max_finite_cdf_measure_error=max(errors,default=0.))


def check_stream(case,stream,*,packs=64):
    positive_values=[];negative_values=[];observed_zero_degree=0;oracle=ExposureOracle(stream)
    positive_keys=sorted(case['positive_target']);positive_index={key:i for i,key in enumerate(positive_keys)}
    negative_target=dict(case['negative_target'])
    for (c,i),choices in case['allowed'].items():
        if not choices:negative_target[c,i,-1]=case['chart_mass'][c]/case['mass']/len(case['members'][c])
    negative_keys=sorted(negative_target);negative_index={key:i for i,key in enumerate(negative_keys)}
    positive_blocks=[];negative_blocks=[]
    for _ in range(packs):
        pack=stream.next();require(pack is stream.next(),'Pending events were redrawn')
        ai=pack.anchor.cpu().numpy();pi=pack.positive.cpu().numpy();pc=pack.positive_chart.cpu().numpy()
        nc=pack.negative_chart.cpu().numpy();na=pack.negative_anchor.cpu().numpy();ne=pack.negative.cpu().numpy()
        present=pack.negative_present.cpu().numpy();importance=pack.importance.cpu().numpy()
        expected_importance=np.asarray([case['positive_count']*float(case['degrees'][int(c),int(i)]/case['mass']) for c,i in zip(pc,ai)])
        require(np.allclose(importance,expected_importance,rtol=0,atol=1e-14),'Sampled importance differs from A*d/W')
        positive_histogram=np.zeros(len(positive_keys));negative_histogram=np.zeros(len(negative_keys))
        for c,i,j,weight in zip(pc,ai,pi,importance):positive_histogram[positive_index[int(c),int(i),int(j)]]+=weight
        for c,i,j in zip(pc,ai,pi):require((int(c),int(i),int(j)) in case['alpha'],'Invalid positive event')
        for c,i,j,valid in zip(nc.ravel(),na.ravel(),ne.ravel(),present.ravel()):
            choices=case['allowed'][int(c),int(i)]
            require(bool(valid)==bool(choices),'Empty-set event was resampled or omitted')
            if valid:require(int(j) in choices,'Forbidden negative event')
            else:require(j==i,'Empty-set sentinel changed')
            negative_histogram[negative_index[int(c),int(i),int(j) if valid else -1]]+=1
            observed_zero_degree+=int(case['degrees'][int(c),int(i)]==0)
        positive_blocks.append(positive_histogram/len(ai));negative_blocks.append(negative_histogram/na.size)
        positive_values.append(float(np.mean(importance*(1/7+pc+(ai+1)*(pi+2)/13))))
        negative_values.append(float(np.mean(np.sum(np.where(present,(3*nc+2*na+ne+1)/11,0.),axis=1))))
        oracle.observe(pack,stream.pending_statistics)
        digest=pack.digest();require(stream.commit()==digest,'Committed pack changed')
    report={}
    for name,blocks,keys,target in [('positive_event_measure',positive_blocks,positive_keys,case['positive_target']),
                                  ('negative_event_and_empty_measure',negative_blocks,negative_keys,negative_target)]:
        blocks=np.asarray(blocks);estimate=blocks.mean(0);se=blocks.std(0,ddof=1)/math.sqrt(packs)
        expected=np.asarray([float(target[key]) for key in keys]);error=np.abs(estimate-expected)
        require(np.all(error<=6*se+1e-5),'Event-level sampler mass outside registered diagnostic tolerance')
        report[name]=dict(keys=[list(k) for k in keys],exact=expected.tolist(),estimate=estimate.tolist(),
                          block_standard_error=se.tolist(),maximum_absolute_error=float(error.max(initial=0.)),
                          gate='Every event mass within six block-standard-errors plus 1e-5; no deleted bins or redraws.')
    for name,values,target in [('positive',positive_values,float(case['positive_mean'])),
                               ('negative_rho5',negative_values,float(case['negative_mean']))]:
        estimate=float(np.mean(values));se=float(np.std(values,ddof=1)/math.sqrt(packs))
        # Frozen diagnostic gate: six block-standard-errors plus arithmetic tolerance.
        require(abs(estimate-target)<=6*se+1e-5,'Sampled fixture mean outside registered diagnostic tolerance')
        report[name]=dict(estimate=estimate,exact_expectation=target,block_standard_error=se,packs=packs)
    require(int(stream.anchor_counts.sum())==packs*1024,'Missing positive anchor exposure')
    require(int(stream.negative_anchor_counts.sum())==packs*1024*5,'Missing negative anchor exposure')
    require(int(stream.negative_endpoint_counts.sum())+int(stream.empty_negative_anchor_counts.sum())==packs*1024*5,'Missing valid/empty endpoint exposure')
    require(abs(stream.expected_empty_negative_probability-float(case['empty_mass']))<1e-14,'Expected empty mass changed')
    if case['zero_degree_mass']>0:require(observed_zero_degree>0,'Zero-positive-degree negative anchors disappeared')
    oracle.compare(stream)
    report.update(empty_negative_events=stream.empty_negative_events,negative_attempts=stream.negative_attempts,
                  observed_zero_degree_negative_anchors=observed_zero_degree,event_hash_chain=stream.hash_chain)
    return report


def check_global_exclusions(case,original,identity,device):
    union=assets.bidirectional_positive_union(case['a'],case['b'],case['n'])
    counted=assets.complement_counts(case['families'],*union)
    require(np.array_equal(counted['allowed_counts'],[len(case['allowed_global'][i]) for i in range(case['n'])]),'Original incoming-positive/family exclusion counts differ')
    complement=events.Complement(original,torch.as_tensor(case['families'],device=device),
                                 torch.as_tensor(counted['allowed_counts'],device=device))
    for kind in ('code','router'):
        stream=events.Stream(original,complement,kind,identity=identity)
        oracle=ExposureOracle(stream)
        for _ in range(3):
            pack=stream.next()
            for i,j,valid in zip(pack.negative_anchor.cpu().numpy().ravel(),pack.negative.cpu().numpy().ravel(),pack.negative_present.cpu().numpy().ravel()):
                require(bool(valid)==bool(case['allowed_global'][int(i)]),'Global empty-set law changed')
                if valid:require(int(j) in case['allowed_global'][int(i)],'Incoming/outgoing positive sampled as negative')
            oracle.observe(pack,stream.pending_statistics);stream.commit()
        oracle.compare(stream)
        require(int(stream.uniform_row_counts.sum())==(3072 if kind=='router' else 0),'Router calibration exposure missing')
        restored=events.Stream(original,complement,kind,identity=identity)
        # Real serialization is checked separately; here verify pending RNG restoration.
        stream.next();restored.load_state_dict(copy.deepcopy(stream.state_dict()))
        require(restored.next().digest()==stream.next().digest(),'Pending global event restore differs')
        oracle.compare(restored)
        stream.commit();restored.commit()
        require(stream.next().digest()==restored.next().digest(),'Subsequent global RNG restore differs')
    return dict(incoming_and_outgoing_exclusions=True,router_uniform_exposure=True,pending_resume_exact=True)


def check_losses_and_initialization(device,output):
    code2=components.Code(2).to(device);code32=components.Code(32).to(device)
    init2=code2.initializer();init32=code32.initializer()
    for layer in ('first','second'):
        for key in ('weight','bias'):
            require(torch.equal(init2[layer][key],init32[layer][key]),'Dimension pair body initialization differs')
    require(torch.equal(init2['base_output_Q'],init32['base_output_Q']),'Dimension pair Q initialization differs')
    for model,dimension,initial in ((code2,2,init2),(code32,32,init32)):
        require(torch.equal(model.output.weight.cpu(),initial['base_output_Q'][:dimension]/math.sqrt(dimension)),'Output-row coupling differs')
        require(torch.count_nonzero(model.output.bias)==0,'Nonzero initial output bias')
    parameter_difference=sum(v.numel() for v in code32.parameters())-sum(v.numel() for v in code2.parameters())
    require(parameter_difference==15390,'Changed encoder output parameterization')
    router_difference=sum(v.numel() for v in components.AffineRouter(32).parameters())-sum(v.numel() for v in components.AffineRouter(2).parameters())
    require(router_difference==480 and parameter_difference+router_difference==15870,'Changed encoder/router parameterization')
    training.atomic_torch_save(output/'coupled-initializers.pt',{'learned2':init2,'learned32':init32})
    anchor=torch.zeros((16,2),device=device,requires_grad=True)
    positive=torch.zeros_like(anchor);negatives=torch.zeros((16,16,2),device=device)
    present=torch.ones((16,16),dtype=torch.bool,device=device)
    loss,statistics=components.sampled_code_loss(anchor,positive,negatives,present)
    require(abs(float(loss)-math.log(17)-.01)<1e-6,'Collapsed-code value differs')
    loss.backward();require(torch.count_nonzero(anchor.grad)==0,'Stationary collapse counterexample changed')
    empty_loss,_=components.sampled_code_loss(anchor.detach(),positive,negatives,~present)
    require(abs(float(empty_loss)-.01)<1e-8,'Empty complement changed anchor regularization')
    # The regularizer uses anchors only, not the very different positive/negative endpoint distribution.
    shifted=torch.full_like(positive,13.);_,shift_stats=components.sampled_code_loss(anchor.detach(),shifted,negatives+7,present)
    require(float(shift_stats['regularizer'])==1.,'Endpoint contamination of anchor-only regularizer')
    left=torch.full((1,5,2),0.,device=device);left[:,:,0]=-.01;left.requires_grad_()
    right=torch.zeros_like(left);right[:,:,0]=-.10
    zero=torch.zeros((1,2),device=device)
    local=components.local_loss(zero,zero,torch.ones(1,device=device),left,right,
                                torch.ones((1,5),dtype=torch.bool,device=device))
    local.backward();r=.09;expected=-2*r/((r*r+1e-6)*(1+r*r+1e-6))
    require(abs(float(left.grad[0,0,0])-expected)<abs(expected)*2e-6,'Repulsion gradient differs from independent derivative')
    require(float(left[0,0,0]-.001*left.grad[0,0,0])>0,'Moving-encoder fixed-gate crossing witness disappeared')
    decoder4=components.LocalDecoder(False).to(device);decoder3=components.LocalDecoder(True).to(device)
    decoder3.clone_constant_start(decoder4)
    generator=torch.Generator(device='cpu').manual_seed(7331)
    features=torch.randn((37,32),generator=generator).to(device);charts=torch.arange(37,device=device)%16
    require(torch.equal(decoder3(features,charts),decoder4(features,charts)),'H3/H4 do not begin as identical functions')
    require(torch.equal(decoder4(features,charts),decoder4(features,(charts+1)%16)),'H4 has chart-dependent output')
    require(sum(v.numel() for v in decoder3.parameters())-sum(v.numel() for v in decoder4.parameters())==240,'H4 parameter removal differs')
    router=components.AffineRouter(32).to(device)
    with torch.no_grad():router.affine.weight.fill_(100);router.affine.bias.fill_(100)
    router.project_constraints()
    require(bool((torch.linalg.vector_norm(router.affine.weight,dim=1)<=8+1e-6).all()),'Router row norm constraint failed')
    require(bool((router.affine.bias.abs()<=8).all()),'Router bias constraint failed')
    with torch.no_grad():router.affine.weight.zero_();router.affine.bias.zero_()
    require(torch.count_nonzero(router.hard(features))==0,'Hard routing tie order changed')
    # Near-perfect soft balance can coexist with a completely collapsed hard route.
    probabilities=torch.full((37,16),1/16-1e-6/15,device=device);probabilities[:,0]=1/16+1e-6
    require(torch.count_nonzero(probabilities.argmax(1))==0,'Soft/hard counterexample changed')
    soft_penalty=float(16**2*((probabilities.mean(0)-1/16)**2).sum())
    require(soft_penalty<1e-8,'Counterexample no longer nearly soft-balanced')
    return dict(encoder_parameter_difference=parameter_difference,router_parameter_difference=router_difference,
                combined_parameter_difference=parameter_difference+router_difference,h4_removed_parameters=240,
                collapsed_regularizer_stationary=True,anchor_only_regularizer=True,
                repulsion_gradient=float(left.grad[0,0,0]),soft_balance_collapsed_hard_load_penalty=soft_penalty)


def check_pointwise_exports(device,output):
    generator=torch.Generator(device='cpu').manual_seed(9137)
    report={}
    constructors=[('learned2',lambda:components.Code(2),768,False),
        ('learned32',lambda:components.Code(32),768,False),('local-H3',lambda:components.LocalDecoder(True),32,True),
        ('router2',lambda:components.AffineRouter(2),2,False),('router32',lambda:components.AffineRouter(32),32,False)]
    for label,construct,dimension,use_charts in constructors:
        model=construct().to(device).eval();values=torch.randn((19,dimension),generator=generator).to(device)
        if label.startswith('router'):
            model.set_normalization(torch.linspace(-.2,.2,dimension,device=device),1.3)
            model.set_centers(torch.randn((16,dimension),generator=generator).to(device))
        charts=(torch.arange(19,device=device)%16) if use_charts else None
        base=components.canonical_projection(model,values,charts)
        order=torch.tensor([12,0,18,4,7,1,13,2,17,8,11,5,14,6,9,3,10,15,16],device=device)
        reordered=components.canonical_projection(model,values[order],charts[order] if use_charts else None)
        require(torch.equal(base[order],reordered),'Canonical output changes with panel order')
        repeated=torch.tensor([2,5,2,18,5,0],device=device)
        duplicates=components.canonical_projection(model,values[repeated],charts[repeated] if use_charts else None)
        require(torch.equal(base[repeated],duplicates),'Canonical output changes with duplicates or mixed composition')
        for i in (0,7,18):
            single=components.canonical_projection(model,values[i:i+1],charts[i:i+1] if use_charts else None)
            require(torch.equal(single[0],base[i]),'Canonical output changes for a single point')
        path=output/(label+'-synthetic-export.pt');training.atomic_torch_save(path,model.state_dict())
        clone=construct().to(device).eval();clone.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        require(torch.equal(components.canonical_projection(clone,values,charts),base),'Reloaded inference path differs')
        report[label]=dict(exact=True,coordinate_sha256=components.tensor_digest(base),rows=19,padded_batch_size=4096,
                           serialized_reload=True,export_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        if label.startswith('router'):
            padded=torch.zeros((4096,dimension),device=device);padded[:len(values)]=values
            require(torch.equal(model.hard(padded)[:len(values)],base.argmax(1)),'Canonical router hard/logit paths differ')
            require(torch.equal(clone.hard(padded),model.hard(padded)),'Reloaded router hard membership differs')
            report[label]['hard_membership_sha256']=components.tensor_digest(base.argmax(1))
    return report


def same_tree(one,two):
    if isinstance(one,torch.Tensor):return isinstance(two,torch.Tensor) and torch.equal(one.cpu(),two.cpu())
    if isinstance(one,dict):return isinstance(two,dict) and one.keys()==two.keys() and all(same_tree(v,two[k]) for k,v in one.items())
    if isinstance(one,(list,tuple)):return isinstance(two,type(one)) and len(one)==len(two) and all(same_tree(v,w) for v,w in zip(one,two))
    return one==two


def check_paired_resume(case,original,stream_identity,device,output):
    """Actual runner/checkpoint/RNG parity on a tiny synthetic linear model.

    This is an infrastructure/numerical invariant test, not a measured pilot
    for the real 512-wide encoder. Full-shape admission cannot use its speed.
    """
    generator=torch.Generator(device='cpu').manual_seed(4815)
    features=torch.randn((case['n'],768),generator=generator).to(device)
    initial=torch.randn((2,768),generator=generator)*.001
    identity={k:'synthetic-qualification-v1' for k in ('scientific_registration','stage_registration','source_role',
                'source_graph','families','implementation','precision')}
    def fresh(label,kind='code',stage='code',batch_size=1024,replay=None):
        allowed=torch.tensor([len(case['allowed_global'][i]) for i in range(case['n'])],device=device)
        complement=events.Complement(original,torch.as_tensor(case['families'],device=device),allowed)
        stream=events.Stream(original,complement,kind,identity=stream_identity,batch_size=batch_size)
        model=torch.nn.Linear(768,2).to(device)
        with torch.no_grad():model.weight.copy_(initial.to(device));model.bias.zero_()
        models={'a':model,'b':copy.deepcopy(model)}
        return training.PairedFit(models,{name:features for name in models},stream,stage,identity,
            {name:{'synthetic_linear':[768,2]} for name in models},output/label,
            mode='qualification',replay_digest_path=replay)
    for label,arguments in [('wrong-stage',{'kind':'router'}),('wrong-batch',{'batch_size':512})]:
        try:fresh(label,**arguments)
        except ValueError:pass
        else:raise AssertionError('Semantic stage/stream mismatch accepted')
        require(not (output/label).exists(),'Rejected stage created output')
    first=fresh('first');first_record=first.run(128)
    restored=fresh('restored')
    restored.restore_into_new_attempt(output/'first/latest.pt',output/'first/accepted-packs.sha256',
                                     expected_start=128,prior_attempt_occupied_seconds=first_record['attributable_seconds'])
    restored_record=restored.run(192)
    uninterrupted=fresh('uninterrupted');uninterrupted_record=uninterrupted.run(192)
    require(training.state_identity(restored.models)==training.state_identity(uninterrupted.models),'Checkpoint continuation model differs')
    require(restored_record['event_hash_chain']==uninterrupted_record['event_hash_chain'],'Restored accepted-event hash differs')
    require(restored_record['accepted_tape_sha256']==uninterrupted_record['accepted_tape_sha256'],'Restored accepted-event tape differs')
    require(restored.stream.next().digest()==uninterrupted.stream.next().digest(),'Next event after continuation differs')
    for name in restored.models:
        one=restored.optimizers[name].state_dict();two=uninterrupted.optimizers[name].state_dict()
        require(one['param_groups']==two['param_groups'],'Optimizer groups differ on resume')
        for key,state in one['state'].items():
            for field,value in state.items():
                other=two['state'][key][field]
                require(torch.equal(value,other) if isinstance(value,torch.Tensor) else value==other,'Optimizer state differs on resume')
    failed=fresh('partial-failure');normal=failed.step
    before_models={name:copy.deepcopy(model.state_dict()) for name,model in failed.models.items()}
    before_optimizers={name:copy.deepcopy(optimizer.state_dict()) for name,optimizer in failed.optimizers.items()}
    def fail_second(model,source,pack):
        if model is failed.models['b']:return torch.full((),float('nan'),device=device),{}
        return normal(model,source,pack)
    failed.step=fail_second
    try:failed.run(128)
    except FloatingPointError:pass
    else:raise AssertionError('Partial paired failure did not halt')
    saved=torch.load(output/'partial-failure/latest.pt',map_location='cpu',weights_only=False)
    require(saved['successful_updates']==0 and failed.stream.successful_updates==0,'Partial paired update was committed')
    require(same_tree(saved['models'],before_models) and same_tree(saved['optimizers'],before_optimizers),'Failure replaced prior complete checkpoint state')
    require(not same_tree(failed.models['a'].state_dict(),before_models['a']),'Partial-failure witness did not mutate the earlier arm')
    require((output/'partial-failure/accepted-packs.sha256').stat().st_size==0,'Partial event entered accepted tape')
    require(not failed.failure['in_memory_state_resumable'],'Invalid failed in-memory state exposed as resumable')
    post=fresh('post-optimizer-failure')
    prior_models={name:copy.deepcopy(model.state_dict()) for name,model in post.models.items()}
    prior_optimizers={name:copy.deepcopy(optimizer.state_dict()) for name,optimizer in post.optimizers.items()}
    normal_step=post.optimizers['b'].step
    def poison_after_step(*args,**kwargs):
        result=normal_step(*args,**kwargs)
        with torch.no_grad():next(post.models['b'].parameters()).fill_(float('nan'))
        return result
    post.optimizers['b'].step=poison_after_step
    try:post.run(128)
    except components.UncommittedUpdateFailure:pass
    else:raise AssertionError('Post-optimizer mutation did not halt')
    saved=torch.load(output/'post-optimizer-failure/latest.pt',map_location='cpu',weights_only=False)
    require(same_tree(saved['models'],prior_models) and same_tree(saved['optimizers'],prior_optimizers),'Mutated optimizer state replaced safe checkpoint')
    require(post.stream.successful_updates==0 and not post.failure['in_memory_state_resumable'],'Post-step failure became resumable')
    require((output/'post-optimizer-failure/accepted-packs.sha256').stat().st_size==0,'Post-step failed event was accepted')
    bad_tape=output/'bad-event.sha256';bad_tape.write_bytes(bytes(32))
    divergence=fresh('event-divergence',replay=bad_tape)
    try:divergence.run(128)
    except ValueError as error:require('Historical accepted event differs' in str(error),'Unexpected replay failure')
    else:raise AssertionError('Historical event divergence did not halt')
    require(divergence.stream.successful_updates==0,'Divergent replay event was accepted')
    return dict(synthetic_only=True,total_successful_toy_updates=384,resume_boundary=128,final_boundary=192,
                exact_model_optimizer_event_parity=True,partial_failure_preserves_prior_checkpoint=True,
                post_optimizer_failure_preserves_prior_checkpoint=True,
                divergent_replay_rejected=True,stage_stream_join_rejected=True)


def run_fixture_suite(device,output):
    """Caller must hold numerical admission, bounds and the appropriate lease."""
    device=torch.device(device);output=Path(output)
    if output.exists():raise FileExistsError('Qualification requires a new supervised output scope')
    if torch.get_num_threads()!=1:raise ValueError('Qualification requires one library thread')
    if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
        raise ValueError('FP32 qualification requires disabled TF32')
    output.mkdir(parents=True);started=time.monotonic();result={}
    compact_case=case_from_law({i:{0 if i<4 else 1} for i in range(8)},[0,1,2,0,0,4,5,6],
        {(0,1):F(2),(1,2):F(1),(2,4):F(3),(4,5):F(1),(5,6):F(2)})
    cases=[('overlap',synthetic_case()),('empty',synthetic_case(empty=True)),
           ('incoming-positive',synthetic_case(asymmetric=True)),('compact-top-one',compact_case)]
    for name,case in cases:
        compact=name=='compact-top-one'
        original,local_data,stream,identity=prepare_fixture(case,device,compact=compact)
        exact=check_exact_laws(case,local_data)
        if name=='overlap':
            require(case['mass']==16 and case['positive_count']==8,'Registered overlap fixture changed')
            require(case['positive_mean']==F(3155,1456) and case['negative_mean']==F(3193,528),'Independent exact fixture expectations changed')
            require(case['zero_degree_mass']==F(1,8),'Zero-degree negative measure changed')
        if name=='empty':require(case['empty_mass']==1 and case['negative_mean']==0,'Empty-complement fixture changed')
        empirical=check_stream(case,stream)
        restored=prepare_fixture(case,device,compact=compact)[2]
        stream.next();restored.load_state_dict(copy.deepcopy(stream.state_dict()))
        require(stream.next().digest()==restored.next().digest(),'Local pending checkpoint differs')
        stream.commit();restored.commit()
        for key in ('anchor_counts','source_positive_counts','uniform_row_counts','negative_anchor_counts',
                    'negative_endpoint_counts','empty_negative_anchor_counts','chart_positive_counts',
                    'chart_negative_counts','chart_empty_negative_counts','chart_negative_attempts',
                    'positive_endpoint_incidence_counts','edge_counts'):
            require(torch.equal(getattr(stream,key),getattr(restored,key)),'Local restored exposure differs')
        require(stream.next().digest()==restored.next().digest(),'Local next RNG event differs')
        result[name]=dict(exact=exact,sampled=empirical,global_checks=check_global_exclusions(case,original,identity,device))
    case=synthetic_case(asymmetric=True);original,_,_,identity=prepare_fixture(case,device)
    result['losses_and_initializer']=check_losses_and_initialization(device,output)
    result['pointwise_exports']=check_pointwise_exports(device,output)
    result['paired_resume']=check_paired_resume(case,original,identity,device,output)
    result.update(status='passed',scope='Synthetic numerical primitives only; no corpus cost or full-shape qualification.',
                  device=str(device),wall_seconds=time.monotonic()-started)
    return result
