"""P2 finite-CDF domain repair: preserve the original FP64/53-bit event law.

No weights, arithmetic, counter words, search side or event generation changes.
Original positive weights can occupy zero-width finite-CDF intervals. They stay
in the graph and all exposure denominators; their finite-grid mass is reported.
"""
import copy
import numpy as np
from . import p2_events_v2 as original
from .p2_events_v2 import owned,digest_array


class RootLaw(original.RootLaw):
    def __init__(self,ordered_ids,edge_sources,edge_targets,edge_weights,*,identity):
        if not isinstance(identity,dict) or not identity:raise ValueError('Exact graph/role identity required')
        self.identity=copy.deepcopy(identity)
        self.ids=owned(ordered_ids,'uint64',1,'ordered stable IDs')
        self.a=owned(edge_sources,'uint32',1,'sources');self.b=owned(edge_targets,'uint32',1,'targets')
        self.weights=owned(edge_weights,'float32',1,'original weights')
        n=len(self.ids);m=len(self.a)
        if n<2 or n>2**32 or not m or len(self.b)!=m or len(self.weights)!=m:raise ValueError('Invalid population/edge shape')
        if np.any(self.ids[1:]<=self.ids[:-1]):raise ValueError('Unique ascending stable IDs required')
        if np.any(self.a>=n) or np.any(self.b>=n) or np.any(self.a==self.b):raise ValueError('Original endpoints invalid/self')
        if not np.isfinite(self.weights).all() or np.any(self.weights<=0):raise ValueError('Positive finite original weights required')
        if np.any((self.a[1:]<self.a[:-1])|((self.a[1:]==self.a[:-1])&(self.b[1:]<=self.b[:-1]))):
            raise ValueError('Unique directed edges in canonical ID order required')
        self.cdf=np.cumsum(self.weights,dtype=np.float64)
        total=float(self.cdf[-1])
        if not np.isfinite(total) or total<=0:raise ValueError('Invalid FP64 total edge mass')
        self.cdf/=total;self.cdf[-1]=1.
        previous=np.r_[0.,self.cdf[:-1]];mass=self.cdf-previous
        if not np.isfinite(self.cdf).all() or np.any(mass<0):raise ValueError('Invalid nonmonotone finite CDF')
        grid=np.ceil(self.cdf*2.**53)-np.ceil(previous*2.**53);unreachable=grid==0;plateau=mass==0
        original_total=float(self.weights.sum(dtype=np.float64))
        self.cdf_metadata=dict(original_weight_dtype='float32',accumulation='canonical-order numpy.cumsum float64 then divide total; last1',
            original_total_weight=total,minimum_finite_mass=float(mass.min()),weighted_sampling_only=True,
            zero_finite_increments=int(plateau.sum()),zero_increment_original_weight_fraction=float(self.weights[plateau].sum(dtype=np.float64)/original_total),
            unreachable_on_53bit_grid=int(unreachable.sum()),unreachable_original_weight_fraction=float(self.weights[unreachable].sum(dtype=np.float64)/original_total),
            effective_law='Original FP64 canonical CDF and53bit inverse-CDF searchright; finite-grid approximation, not exact real-valued proportional probabilities.',
            preservation='All original edges, FP32 weights and exposure denominators retained; no epsilon, nextafter, filter, normalization change or precision change.')
        self.cdf=owned(self.cdf,'float64',1,'finite CDF')
        self.keys=owned((self.a.astype(np.uint64)<<np.uint64(32))|self.b.astype(np.uint64),'uint64',1,'ordered edge keys')
        self.bindings={name:digest_array(value) for name,value in [('ids',self.ids),('sources',self.a),('targets',self.b),('original_weights',self.weights),('finite_cdf',self.cdf)]}


def qualify_domain():
    """Same event bytes on the old valid domain; disclosed finite plateaus."""
    ids=np.array([17,101,999],np.uint64);a=np.array([0,0,1],np.uint32);b=np.array([1,2,2],np.uint32)
    identity=dict(fixture='finite-cdf-domain-only');weights=np.array([1.,.5,2.],np.float32)
    old=original.RootLaw(ids,a,b,weights,identity=identity);new=RootLaw(ids,a,b,weights,identity=identity)
    if old.bindings!=new.bindings:raise AssertionError('Finite CDF bytes changed on old domain')
    for update in (0,1):
        left,right=old.events(update),new.events(update)
        if left['event_sha256']!=right['event_sha256']:raise AssertionError('Event law changed')
    tiny=RootLaw(ids,a,b,np.array([1.,np.nextafter(np.float32(0),np.float32(1)),1.],np.float32),identity=identity)
    if len(tiny.a)!=3 or tiny.cdf_metadata['zero_finite_increments']!=1 or tiny.cdf_metadata['unreachable_on_53bit_grid']!=1:
        raise AssertionError('Tiny original edge not retained or finite mass not disclosed')
    return dict(status='passed',old_valid_domain_cdf_and_events_bitwise=True,all_tiny_edges_retained=True,
        scope='Domain repair only; original graph finite-grid mass is separately measured.')
