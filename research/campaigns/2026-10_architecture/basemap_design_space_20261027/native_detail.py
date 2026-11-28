"""Minimal native-core adapter: exact overview, source residual, frozen negatives."""
from .common import *
import copy
import numpy as np
import torch
from torch import nn


class SelectedNormalized:
    def __init__(self,path,positions):
        self.source=np.load(path,mmap_mode='r')
        self.positions=np.asarray(positions,np.int64)
        self.shape=(len(self.positions),self.source.shape[1])
        self.dtype=np.dtype('float32')

    def __len__(self):return len(self.positions)

    def __getitem__(self,key):
        x=np.asarray(self.source[self.positions[key]],np.float32)
        return x/np.linalg.norm(x,axis=-1,keepdims=True)


class BoundedDetail(nn.Module):
    def __init__(self,overview,input_dim,bound,width=512):
        super().__init__()
        self.overview=overview.requires_grad_(False).eval()
        self.residual=nn.Sequential(nn.Linear(input_dim,width),nn.SiLU(),
            nn.Linear(width,width),nn.SiLU(),nn.Linear(width,2))
        nn.init.zeros_(self.residual[-1].weight);nn.init.zeros_(self.residual[-1].bias)
        self.bound=float(bound)

    def train(self,mode=True):
        super().train(mode);self.overview.eval();return self

    def forward(self,x,level=1):
        if level not in (0,1):raise ValueError('Only frozen overview and one detail level')
        with torch.no_grad():base=self.overview(x)
        if level==0:return base
        return base+self.bound*torch.tanh(self.residual(x))


def model_factory(arm,parent_state,bound):
    from basemap.pumap.parametric_umap.core import ParametricUMAP

    class NativeDetail(ParametricUMAP):
        def _init_model(self,input_dim):
            super()._init_model(input_dim)
            self.model.load_state_dict(parent_state)
            self._rank_parent=copy.deepcopy(self.model).requires_grad_(False).eval()
            if arm=='residual':
                self.model=BoundedDetail(self.model,input_dim,bound).to(self.device)
            elif arm!='flat':raise ValueError(arm)
            self.rank_refresh_identity=[]

        def _refresh_rank_negatives(self,loader):
            learned=self.model
            try:
                self.model=self._rank_parent
                super()._refresh_rank_negatives(loader)
            finally:
                self.model=learned
            order=loader._node_at_rank.detach().cpu().numpy()
            self.rank_refresh_identity.append(hashlib.sha256(order.tobytes()).hexdigest())

    return NativeDetail


class SuccessfulCheckpoints:
    def __init__(self,trainer,targets,stop_at=None):
        self.trainer=trainer;self.targets=set(targets);self.stop_at=stop_at;self.hits=[]

    def __bool__(self):return True

    def __contains__(self,attempt):
        count=int(self.trainer._train_stats['positive_lr_optimizer_steps'])
        if count not in self.targets:return False
        self.targets.remove(count)
        self.hits.append(dict(successful_updates=count,attempted_step=int(attempt)))
        if count==self.stop_at:self.trainer._max_train_steps=int(attempt)
        return True


def fixed_forward(model,x,level=None,batch=8192):
    model.eval();out=np.empty((len(x),2),np.float32)
    with torch.inference_mode():
        for start in range(0,len(x),batch):
            v=np.asarray(x[start:start+batch],np.float32)
            padded=v[np.minimum(np.arange(batch),len(v)-1)]
            inp=torch.from_numpy(padded).to(next(model.parameters()).device)
            z=model(inp) if level is None else model(inp,level=level)
            out[start:start+len(v)]=z.float().cpu().numpy()[:len(v)]
    return out


def setup(vendor,threads=4):
    import sys
    from basemap.run_controller import require_active_lease
    require_active_lease()
    sys.path.insert(0,str(vendor))
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.85)
    torch.manual_seed(2026102702);torch.cuda.manual_seed_all(2026102702)
