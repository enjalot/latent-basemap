"""Fixed source charts with one output point and an explicit overlap penalty."""
from .common import *
from . import native_detail as nd
import ast
import inspect
import textwrap
import torch
from torch import nn

ARMS=['one','width','hard','soft','agreement']


class ChartResidual(nn.Module):
    def __init__(self,parent,prototypes,temperature,bound,arm):
        super().__init__();self.overview=parent.requires_grad_(False).eval();self.arm=arm
        self.register_buffer('prototypes',torch.as_tensor(prototypes,dtype=torch.float32))
        self.temperature=float(temperature);self.bound=float(bound)
        width=532 if arm=='width' else 512
        self.encoder=nn.Sequential(nn.Linear(768,width),nn.SiLU())
        self.head_count=1 if arm in ['one','width'] else 16
        self.head_weight=nn.Parameter(torch.zeros(self.head_count,2,width))
        self.head_bias=nn.Parameter(torch.zeros(self.head_count,2))
        self.pending=[]

    def train(self,mode=True):
        super().train(mode);self.overview.eval();return self

    def routing(self,x):
        scores=x.float()@self.prototypes.T
        indices=torch.argsort(scores,dim=1,descending=True,stable=True)[:,:2]
        weights=torch.softmax(scores.gather(1,indices)/self.temperature,dim=1)
        return indices,weights

    def forward(self,x,level=1):
        with torch.no_grad():base=self.overview(x)
        if level==0:return base
        if level!=1:raise ValueError('One detail endpoint only')
        h=self.encoder(x)
        if self.head_count==1:
            residual=torch.nn.functional.linear(h,self.head_weight[0],self.head_bias[0])
            return base+self.bound*torch.tanh(residual)
        with torch.no_grad():idx,weight=self.routing(x)
        count=1 if self.arm=='hard' else 2
        active=idx[:,:count]
        z=torch.einsum('nkdh,nh->nkd',self.head_weight[active],h)+self.head_bias[active]
        z=torch.tanh(z)
        if count==1:residual=z[:,0]
        else:
            residual=(z*weight[:,:,None]).sum(1)
            if self.arm=='agreement' and self.training and torch.is_grad_enabled():
                self.pending.append((4*weight[:,0]*weight[:,1]*(z[:,0]-z[:,1]).square().sum(1)).mean())
        return base+self.bound*residual


def factory(arm,parent_state,bound,prototypes,temperature,*,injected=True):
    from basemap.pumap.parametric_umap import core
    base=nd.model_factory('flat',parent_state,bound)
    class ChartTrainer(base):
        def _init_model(self,input_dim):
            super()._init_model(input_dim)
            self.model=ChartResidual(self.model,prototypes,temperature,bound,arm).to(self.device)
            self.overlap_penalty_sum=torch.zeros((),device=self.device);self.overlap_batches=0

        def _chart_regularize(self,loss):
            values=self.model.pending;self.model.pending=[]
            if not values:return loss
            penalty=torch.stack(values).mean()
            self.overlap_penalty_sum+=penalty.detach();self.overlap_batches+=1
            return loss+.1*penalty
    if injected:
        tree=ast.parse(textwrap.dedent(inspect.getsource(core.ParametricUMAP.fit)))
        changed=0
        class Patch(ast.NodeTransformer):
            def visit_Assign(self,node):
                nonlocal changed
                if (len(node.targets)==1 and isinstance(node.targets[0],ast.Name)
                    and node.targets[0].id=='loss' and isinstance(node.value,ast.Name) and node.value.id=='umap_loss'):
                    node.value=ast.parse('self._chart_regularize(umap_loss)',mode='eval').body;changed+=1
                return self.generic_visit(node)
        tree=Patch().visit(tree);ast.fix_missing_locations(tree);assert changed==1
        env=dict(core.__dict__);exec(compile(tree,__file__,'exec'),env)
        ChartTrainer.fit=env['fit']
    return ChartTrainer
