"""Frozen point-selected M2 R3 views; no reference data enter placement."""
from .durable_common import bind, checked, read


class SpillMap:
    def __init__(self, scientific, preparation, model_binding, arm, np, torch):
        from .owner_m2_parents_v1 import parents, SingletonGraph
        from .owner_m2_spill_projection_v1 import SpillGraph
        from .m2_spill_components_v1 import Head
        self.np, self.torch, self.arm = np, torch, arm
        if arm not in ('B', 'T', 'O'):
            raise ValueError('Unknown released head')
        science = read(checked(scientific))
        self.prepared = read(checked(preparation))['result']
        if self.prepared['scientific'] != scientific:
            raise ValueError('Preparation belongs to another scientific identity')
        self.release = preparation['sha256']+':'+model_binding['sha256']
        def array(b):
            return np.load(checked(b), allow_pickle=False)
        self.books = array(self.prepared['books'])
        self.norms = array(self.prepared['center_norms'])
        self.active = array(self.prepared['active'])
        self.mh = array(self.prepared['statistics']['mean_h'])
        self.dh = array(self.prepared['statistics']['denom_h'])
        self.my = array(self.prepared['statistics']['mean_y'])
        self.sigma = self.prepared['statistics']['sigma']
        self.models = parents(science, torch)
        self.parent = SingletonGraph(self.models, torch)
        saved = torch.load(checked(model_binding), map_location='cpu', weights_only=False)
        if saved['scientific'] != scientific or saved['arm'] != arm or saved['preparation'] != preparation:
            raise ValueError('Model release differs')
        self.model = Head()
        self.model.load_state_dict(saved['model'])
        self.model = self.model.to('cuda:0').eval().requires_grad_(False)
        self.head = SpillGraph(self.model, self.sigma, torch)

    def encode(self, x, release):
        from .m2_spill_geometry_v1 import primary, auxiliaries
        np = self.np
        if release != self.release:
            raise ValueError('Different map release')
        x = np.asarray(x)
        if x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != 768 or not len(x) or not np.isfinite(x).all():
            raise ValueError('Finite nonempty canonical FP32 768D input required')
        outputs = {'f0_2': [], 'g16': []}
        for first in range(0, len(x), 64):
            values = self.parent(x[first:first+64], np)
            for key in outputs:
                outputs[key].append(values[key])
        root = np.concatenate(outputs['f0_2'])
        h = ((np.concatenate(outputs['g16']).astype(np.float64)-self.mh)/self.dh).astype(np.float32)
        yhat = ((root.astype(np.float64)-self.my)/self.sigma).astype(np.float32)
        owner, gamma = primary(h, self.books, self.norms)
        core = np.where(self.active[owner], owner, -1).astype(np.int64)
        if self.arm == 'B':
            auxiliary = np.full(len(x), -1, np.int64)
        else:
            threshold = self.prepared['threshold']
            all_aux, _, _ = auxiliaries(h, self.books, self.norms, owner, gamma, self.active,
                threshold['enabled'], 0. if threshold['tau'] is None else threshold['tau'])
            auxiliary = all_aux[:, ('T', 'O').index(self.arm)].astype(np.int64)
        return dict(h=h, yhat=yhat, root=root, raw_owner=owner, gamma=gamma, core=core,
                    auxiliary=auxiliary, release=self.release)

    def place(self, encoded, view=None, release=None):
        np = self.np
        if encoded['release'] != self.release or release != self.release:
            raise ValueError('Different map release')
        view = encoded['core'] if view is None else np.asarray(view)
        if view.dtype.kind not in 'iu' or view.shape != encoded['core'].shape:
            raise ValueError('One named integer view per record required')
        eligible = (view == -1) | (view == encoded['core']) | ((view >= 0) & (view == encoded['auxiliary']))
        if not eligible.all():
            raise ValueError('Requested view is unavailable for this record')
        values = []
        for first in range(0, len(view), 64):
            last = min(first+64, len(view))
            values.append(self.head(*(encoded[key][first:last] for key in ('h', 'yhat', 'root')),
                                    view[first:last].astype(np.int64), np))
        return np.concatenate(values)

    def project(self, x, release):
        encoded = self.encode(x, release)
        return self.place(encoded, release=release), encoded
