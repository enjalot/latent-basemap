"""UNADMITTED M2 scalar/carry, causal-sharing and objective qualifications.

No top-level execution. A separately reviewed phase-B stage must invoke these
on each declared backend; these checks do not construct corpus books or roles.
"""
from __future__ import annotations

import math
import struct

import torch

from . import m2_router_v1 as router
from . import m2_components_v1 as model


def require(value,message):
    if not bool(value):raise AssertionError(message)


def rejects(function,message):
    try:function()
    except (ValueError,FloatingPointError):return
    raise AssertionError(message)


def f32(value):return struct.unpack('<f',struct.pack('<f',value))[0]


def scalar_route(point,books,*,cast_carry=False):
    residual=[float(v) for v in point];codes=[];distances=[];before=[];margins=[]
    for book in books:
        before.append(list(residual));values=[]
        for center in book:
            total=0.
            for a,b in zip(residual,center):
                delta=a-float(b);square=delta*delta;total=total+square
            values.append(total)
        winner=min(range(16),key=values.__getitem__);codes.append(winner);distances.append(values[winner])
        margin=float('inf')
        for center,value in zip(book,values):
            norm2=0.
            for a,b in zip(center,book[winner]):
                delta=float(a)-float(b);square=delta*delta;norm2=norm2+square
            if norm2>0:margin=min(margin,(value-values[winner])/(2*math.sqrt(norm2)))
        margins.append(margin)
        residual=[a-float(b) for a,b in zip(residual,book[winner])]
        if cast_carry:residual=list(map(f32,residual))
    return dict(codes=codes,winning_distances=distances,residuals_before=before,final_residual=residual,margins=margins)


def check_router(device):
    books=torch.zeros((3,16,16),dtype=torch.float32)
    books[0,1,0]=3*2**-26;books[1,1,0]=2-2**-23
    points=torch.zeros((5,16),dtype=torch.float32)
    points[:,0]=torch.tensor([1.,0.,.5,-.25,2.]);points[3,7]=.125
    expected=[scalar_route(row,books.tolist()) for row in points.tolist()]
    require(expected[0]['codes']==[1,1,0],'Independent carried-residual witness is wrong')
    require(scalar_route(points[0].tolist(),books.tolist(),cast_carry=True)['codes']==[1,0,0],'Witness does not distinguish illicit carry cast')
    native=router.ResidualRouter(books,kind='shared').to(device)
    actual=native(points.to(device))
    for key in ('codes','winning_distances','residuals_before','final_residual'):
        oracle=torch.tensor([v[key] for v in expected],dtype=actual[key].dtype,device=device)
        require(torch.equal(actual[key],oracle),'Scalar route differs: '+key)
    margins=torch.tensor([v['margins'] for v in expected],dtype=torch.float64,device=device)
    require(torch.allclose(actual['margins'],margins,rtol=2e-15,atol=0),'Ordered margin reference differs')
    order=torch.tensor([4,0,2,0,3,1],device=device)
    repeated=native(points.to(device)[order])
    for key in actual:require(torch.equal(repeated[key],actual[key][order]),'Routing depends on batch order/duplicates: '+key)
    full=torch.zeros((273,16,16),dtype=torch.float32);full[0]=books[0];full[1:17]=books[1];full[17:]=books[2]
    untied=router.ResidualRouter(full,kind='unshared').to(device)(points.to(device))
    for key in actual:require(torch.equal(untied[key],actual[key]),'Identical unshared books changed the recursive path')
    branch_books=torch.zeros_like(full)
    branch_books[0,1,0]=2.;branch_books[0,2,0]=-2.
    branch_books[1,1,:2]=torch.tensor([-.15,.03])
    branch_books[2,2,:2]=torch.tensor([-.14,.02])
    branch_books[3,3,:2]=torch.tensor([-.13,.01])
    branch_books[35,4,:2]=torch.tensor([.015,.02])
    branch_books[52,5,:2]=torch.tensor([.005,.03])
    branch_books[18,6,:2]=torch.tensor([.025,.01])
    branch_points=torch.zeros((3,16),dtype=torch.float32)
    branch_points[:,0]=torch.tensor([1.875,-2.125,-.125]);branch_points[:,1]=.04
    branch_expected=[];visited=[]
    def scalar_unshared(point,wrong_depth=None):
        residual=point;codes=[];path=[];before=[];distances=[]
        for depth in range(3):
            node=0 if depth==0 else 1+codes[0] if depth==1 else 17+16*codes[0]+codes[1]
            if wrong_depth==depth:node=1 if depth==1 else 18
            path.append(node);before.append(list(residual))
            one=scalar_route(residual,[branch_books[node].tolist()])
            codes.append(one['codes'][0]);distances.append(one['winning_distances'][0]);residual=one['final_residual']
        return dict(codes=codes,residuals_before=before,winning_distances=distances,final_residual=residual),path
    for point in branch_points.tolist():
        expected_row,path=scalar_unshared(point);branch_expected.append(expected_row);visited.append(path)
    require(len({path[1] for path in visited})==3,'Branch fixture fails to exercise distinct unshared nodes')
    require([v['codes'] for v in branch_expected]==[[1,2,4],[2,3,5],[0,1,6]],'Branch fixture lacks distinct nonzero later-stage winners')
    for wrong_depth in (1,2):
        wrong=[scalar_unshared(point,wrong_depth)[0]['codes'] for point in branch_points.tolist()]
        require(wrong!=[v['codes'] for v in branch_expected],'Wrong fixed-node selector escaped branch fixture')
    branch_actual=router.ResidualRouter(branch_books,kind='unshared').to(device)(branch_points.to(device))
    for key in ('codes','residuals_before','winning_distances','final_residual'):
        require(torch.equal(branch_actual[key],torch.tensor([row[key] for row in branch_expected],dtype=branch_actual[key].dtype,device=device)),
                'Branch-specific unshared indexing differs: '+key)
    ties=torch.zeros((3,16,16),dtype=torch.float32);ties[0,1,0]=2.
    tie=router.ResidualRouter(ties,kind='shared').to(device)(points[:1].to(device))
    require(int(tie['codes'][0,0])==0 and float(tie['margins'][0,0])==0.,'Lowest-ID exact tie or zero margin broken')
    invalid=books.clone();invalid[:,0,0]=-0.
    rejects(lambda:router.ResidualRouter(invalid,kind='shared'),'Negative zero reserved entry accepted')
    bad=points.to(device).clone();bad[0,0]=float('inf')
    rejects(lambda:native(bad),'Nonfinite router input accepted')
    active=torch.zeros(4369,dtype=torch.bool,device=device);active[0]=True;active[2]=True;active[34]=True
    ids,depth,_=router.selected_prefix(actual['codes'],active,3)
    require(int(ids[0])==34 and int(depth[0])==2,'Deepest active ancestor fallback wrong')
    require(int(ids[1])==0 and int(depth[1])==0,'Missing active ancestor must fall back to root')
    for requested,want_id,want_depth in ((1,2,1),(2,34,2),(3,34,2)):
        chosen,chosen_depth,_=router.selected_prefix(actual['codes'][:1],active,requested)
        require(int(chosen[0])==want_id and int(chosen_depth[0])==want_depth,'Requested-depth bound changed')
    active[2]=False
    rejects(lambda:router.validate_active(active),'Orphaned supported child accepted')
    return dict(canonical_witness=actual['codes'][0].cpu().tolist(),illicit_cast_witness=[1,0,0],rows=len(points),
                unshared_visited_books=visited,exact_fields=['codes','winning_distances','residuals_before','final_residual'],
                margin_tolerance=dict(relative=2e-15,absolute=0.))


def check_standardization(device):
    means=torch.tensor([1.+2**-30]+[0.]*15,dtype=torch.float64)
    denom=torch.tensor([1.25]+[1.]*15,dtype=torch.float64)
    root_mean=torch.tensor([1.+2**-28,-.75],dtype=torch.float64);sigma=torch.tensor(1.7,dtype=torch.float64)
    rms=torch.tensor(1.,dtype=torch.float64)
    standard=router.Standardization(means,denom,root_mean,sigma,rms).to(device)
    h=torch.tensor([[1.+2**-23]+[.25]*15,[0.]*16],dtype=torch.float32)
    root=torch.tensor([[1.25,-.75],[0.,1.]],dtype=torch.float32)
    actual_h,actual_y=standard(h.to(device),root.to(device))
    expected_h=[[f32((float(x)-float(m))/float(s)) for x,m,s in zip(row,means,denom)] for row in h.tolist()]
    expected_y=[[f32((float(x)-float(m))/float(sigma)) for x,m in zip(row,root_mean)] for row in root.tolist()]
    require(torch.equal(actual_h,torch.tensor(expected_h,device=device)),'Promotion-before-subtraction standardization changed')
    require(torch.equal(actual_y,torch.tensor(expected_y,device=device)),'Overview standardization changed')
    # This non-FP32 mean was chosen to detect a premature mean cast.
    illicit=((h-means.float())/denom.float()).to(device)
    require(not torch.equal(actual_h,illicit),'Normalization fixture cannot detect premature rounding')
    return dict(rows=2,premature_rounding_distinguished=True)


def check_heads(device):
    active=torch.ones(4369,dtype=torch.bool)
    heads=model.paired_heads(active)
    counts={name:sum(p.numel() for p in head.parameters()) for name,head in heads.items()}
    require(counts==dict(C=23042,A=125186,U=23102),'M2 parameter counts or structural suffix exclusion changed')
    for name,value in heads['C'].core.state_dict().items():require(torch.equal(value,heads['A'].core.state_dict()[name]),'C/A core initialization differs')
    codes=torch.tensor([[0,0,0],[0,0,1],[0,1,0],[2,0,0]],dtype=torch.int64)
    levels=torch.tensor([1,2,3,3],dtype=torch.int64)
    require(torch.equal(heads['C'].context(codes,levels),heads['A'].context(codes,levels)),'Packed atomic initialization differs from compositional contexts')
    h=torch.linspace(-.4,.5,64).reshape(4,16).to(device)
    root=torch.tensor([[1.,2.],[2.,-1.],[-.5,.25],[0.,0.]],device=device);yhat=root/1.7
    sigma=torch.tensor(1.7,device=device);codes=codes.to(device);levels=levels.to(device)
    for name,head in heads.items():
        head.to(device);placed=head(h,yhat,root,codes,levels,sigma)
        require(torch.equal(placed,root),'Zero final layer does not initialize at inherited root: '+name)
        # Use a nonzero diagnostic readout to expose context gradients without
        # changing the registered fresh initializer or any scientific fit.
        with torch.no_grad():head.core[-1].weight.fill_(.01)
    a=heads['A'];c=heads['C'];one_code=codes[2:3];one_level=levels[2:3]
    a(h[2:3],yhat[2:3],root[2:3],one_code,one_level,sigma).square().sum().backward()
    c(h[2:3],yhat[2:3],root[2:3],one_code,one_level,sigma).square().sum().backward()
    chosen=int(router.prefix_ids(one_code)[0,2]);offset=int(a.offsets[chosen])
    grad=a.packed_context.grad.clone();selected=grad[offset:offset+24].clone();grad[offset:offset+24]=0
    require(bool((selected!=0).any()) and not bool((grad!=0).any()),'Atomic update leaked into another prefix')
    require(bool((c.tokens.grad[0,0]!=0).any()),'Compositional first token has no shared gradient')
    # The whole A table contains exactly the active slots: there are no masked
    # trainable suffix parameters that could receive Adam decay or moments.
    if device.type=='cuda':
        expected=c(h,yhat,root,codes,levels,sigma)
        with torch.autocast(device_type='cuda',dtype=torch.float16):observed=c(h,yhat,root,codes,levels,sigma)
        require(torch.equal(observed,expected),'Ambient autocast changed canonical head computation')
    sparse=torch.zeros(4369,dtype=torch.bool);sparse[[0,1,17,18]]=True
    sparse_heads=model.paired_heads(sparse);sa=sparse_heads['A'];sc=sparse_heads['C']
    require(sa.packed_context.numel()==40,'Sparse prefix table contains fixed suffix parameters')
    cases=[([0,0,0],1,1),([0,1,0],2,18)]
    for address,level,prefix in cases:
        bits=torch.tensor([address]);depths=torch.tensor([level])
        expected_context=torch.zeros((1,24))
        for stage in range(level):expected_context[0,8*stage:8*(stage+1)]=sc.tokens[stage,address[stage]].detach()
        require(torch.equal(sa.context(bits,depths),expected_context),'Sparse atomic slots differ from independent prefix concatenation')
        require(not bool((sa.context(bits,depths)[0,8*level:]!=0).any()),'Atomic missing suffix is not exactly zero')
    sa.to(device)
    with torch.no_grad():
        for layer in sa.core:
            if isinstance(layer,torch.nn.Linear):layer.weight.fill_(.01);layer.bias.fill_(.1)
    for address,level,prefix in cases:
        sa.zero_grad(set_to_none=True)
        value=sa(torch.full((1,16),.2,device=device),torch.full((1,2),.3,device=device),torch.full((1,2),.3,device=device),
                 torch.tensor([address],device=device),torch.tensor([level],device=device),sigma)
        value.sum().backward();gradient=sa.packed_context.grad.clone();begin=int(sa.offsets[prefix])
        live=gradient[begin:begin+8*level].clone();gradient[begin:begin+8*level]=0
        require(bool((live!=0).all()) and not bool((gradient!=0).any()),'Sparse level1/2 atomic gradient leaked or detached')
    return dict(parameter_counts=counts,atomic_structural_zero_parameters=0,shared_token_gradient=True,
                sparse_active_ids=[0,1,17,18],sparse_parameter_slots=40,
                ambient_autocast=dict(executed=device.type=='cuda',backend=str(device),scope='CUDA FP16 ambient context' if device.type=='cuda' else 'Not applicable; no ambient CUDA check on CPU'))


def check_objective(device):
    coordinates=torch.tensor([[0.,0.],[.3,.2],[-.2,.7],[.9,-.4],[.3,.2],[.15,-.3],[.6,.7],[.8,.2]],device=device,requires_grad=True)
    roots=torch.tensor([[.1,-.1],[.2,.1],[0.,.5],[.7,-.2],[.1,.4],[.3,-.1],[.4,.6],[.7,.4]],device=device)
    pattern=[(0,1),(0,1),(2,0),(3,1),(1,4),(6,7),(5,0),(0,7),(3,2)]
    pairs=[pattern[index%len(pattern)] for index in range(10240)]
    left_index=torch.tensor([p[0] for p in pairs],device=device);right_index=torch.tensor([p[1] for p in pairs],device=device)
    left=coordinates[left_index];right=coordinates[right_index];root_left=roots[left_index];root_right=roots[right_index]
    positive=torch.arange(10240,device=device)<1024
    rho=torch.tensor([.6+.25*(i%5) for i in range(10240)],device=device)
    actual,parts=model.objective(left,right,root_left,root_right,positive,rho)
    # Independent scalar BCE and analytic source-row gradient. Repeated and
    # conflicting event labels, exact coordinate collisions and variable rho
    # all remain in the original10240-event multiset.
    gamma=.5**.75;denom=1024+9216*gamma;pair=0.;movement=0.
    lower=f32(1e-7);upper=f32(1-1e-7)
    pair_gradient=[[0.,0.] for _ in range(8)];movement_gradient=[[0.,0.] for _ in range(8)]
    xy=coordinates.detach().cpu().tolist();root=roots.cpu().tolist();scales=rho.cpu().tolist()
    for ordinal,(i,j) in enumerate(pairs):
        target=1. if ordinal<1024 else 0.;weight=1. if target else gamma
        delta=[xy[i][c]-xy[j][c] for c in range(2)];s=sum(v*v for v in delta)
        raw=1/(1+1.9328*s**.7905);q=max(lower,min(upper,raw))
        loss=-math.log(q) if target else -math.log1p(-q);pair+=weight*loss/denom
        derivative=0. if s==0 or not lower<raw<upper else ((q-target)/(q*(1-q)))*(-1.9328*.7905*s**(-.2095)/(1+1.9328*s**.7905)**2)*weight/denom
        for c in range(2):
            pair_gradient[i][c]+=2*delta[c]*derivative;pair_gradient[j][c]-=2*delta[c]*derivative
            for endpoint in (i,j):
                displacement=xy[endpoint][c]-root[endpoint][c]
                movement+=displacement*displacement/(2*10240*scales[ordinal]**2)
                movement_gradient[endpoint][c]+=displacement/(10240*scales[ordinal]**2)
    require(abs(float(parts['pair'])-pair)<5e-6,'Scalar pair-value law differs (includes exact FP32-clamped collision negatives)')
    require(abs(float(parts['movement'])-movement)<5e-6,'Endpoint-occurrence movement value differs')
    require(abs(float(actual)-(pair+.01*movement))<5e-6,'Combined scalar objective differs from registered coefficients')
    observed_pair=torch.autograd.grad(parts['pair'],coordinates,retain_graph=True)[0]
    observed_movement=torch.autograd.grad(parts['movement'],coordinates,retain_graph=True)[0]
    expected_pair=torch.tensor(pair_gradient,device=device);expected_move=torch.tensor(movement_gradient,device=device)
    require(torch.allclose(observed_pair,expected_pair,rtol=3e-4,atol=2e-5),'Pair gradient does not accumulate the full original multiset')
    require(torch.allclose(observed_movement,expected_move,rtol=3e-4,atol=2e-6),'Movement gradient lost endpoint multiplicities or differentiated the wrong records')
    actual.backward();require(torch.allclose(coordinates.grad,expected_pair+.01*expected_move,rtol=3e-4,atol=2e-5),'Combined objective gradient differs')
    for label,value in [('squared_overflow',torch.finfo(torch.float32).max),('doubled_squared_overflow',math.sqrt(float(torch.finfo(torch.float32).max)*.75)),('squared_underflow',1e-30)]:
        extreme=torch.full_like(rho,value)
        rejects(lambda:model.objective(left,right,root_left,root_right,positive,extreme),'Invalid movement denominator accepted: '+label)
    require(model.learning_rate(16384)>1e-5 and model.learning_rate(0)==.001,'Short prefix compressed the long schedule')
    return dict(objective=float(actual),scalar_reference=pair+.01*movement,positive_occurrences=1024,negative_occurrences=9216,
                distinct_source_rows=8,retains_duplicate_and_conflicting_labels=True,
                gradient_tolerances=dict(relative=3e-4,pair_absolute=2e-5,movement_absolute=2e-6),
                denominator_rejections=['squared_overflow','doubled_squared_overflow','squared_underflow'])


def qualify(device):
    device=torch.device(device)
    return dict(router=check_router(device),standardization=check_standardization(device),heads=check_heads(device),objective=check_objective(device),
                scope='Synthetic primitives only; corpus books, event law, exposure, serving release and full costs remain unqualified')
