"""Candidate-only CPU lens bundle. Numeric assets; no pickle, dynamic imports or fitting."""
from pathlib import Path
import hashlib, json, zipfile
import numpy as np
from scipy.spatial.distance import cdist

POST_RAW = {'mode': 'none'}
POST_UNIT = {
    'mode': 'unit',
    'implementation': 'NumPy_FP32_norm_axis1_keepdims_then_FP32_divide',
    'epsilon': 1e-30,
    'zero_policy': 'divide_by_max_norm_epsilon_zero_stays_zero',
}

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def require(ok, message):
    if not ok:
        raise ValueError(message)

def safe_path(root, name):
    p = Path(name)
    require(not p.is_absolute() and '..' not in p.parts and (str(p) == name), 'Unsafe relative asset path')
    full = root / p
    require(full.is_file() and (not full.is_symlink()) and full.resolve().is_relative_to(root), 'Asset escapes bundle or is missing')
    return full

def arrays(path, limit=512 * 1024 ** 2):
    with zipfile.ZipFile(path) as z:
        info = z.infolist()
        require(len(info) <= 100 and len({i.filename for i in info}) == len(info), 'Invalid array archive')
        require(sum((i.file_size for i in info)) <= limit, 'Expanded archive exceeds limit')
    with np.load(path, allow_pickle=False) as z:
        result = {k: z[k].copy() for k in z.files}
    for x in result.values():
        require(x.dtype.kind in 'fiu' and np.isfinite(x).all(), 'Non-numeric or nonfinite asset')
    return result

def coordinate_identity(manifest, projection):
    p = manifest['projections'][projection]
    m = manifest['models'][p['model']]
    identity = {'input': manifest['input'], 'inference': manifest['inference'], 'runtime': manifest.get('runtime', {}), 'model': m, 'weights_sha256': manifest['files'][m['weights']]['sha256'], 'head': p['head']}
    if manifest['schema'] in ['lens-bundle-v3', 'lens-bundle-v4']:
        identity.update(schema=manifest['schema'], dimension=p['dimension'],
                        postprojection=p['postprojection'])
    return digest(identity)

class Bundle:

    def __init__(self, directory, manifest_sha256, *, allow_candidate=False):
        self.root = Path(directory).resolve()
        p = self.root / 'manifest.json'
        require(sha(p) == manifest_sha256, 'Manifest hash mismatch')
        self.manifest = json.loads(p.read_text())
        m = self.manifest
        if m.get('runtime'):
            import importlib.metadata
            for package, version in m['runtime'].items():
                require(importlib.metadata.version(package) == version, 'Numerical runtime version mismatch')
        require(m['schema'] in ['lens-bundle-v2', 'lens-bundle-v3', 'lens-bundle-v4'] and m['status'] == 'candidate_unpromoted', 'Unsupported schema/status')
        require(allow_candidate, 'Candidate has not passed promotion; explicit development opt-in required')
        expected_inference = {'engine': 'torch-cpu-fp32-residual-v2', 'cpu_threads': 4, 'interop_threads': 1, 'autocast': False, 'projection_batch': 256, 'assignment_batch': 128, 'distance': 'scipy-cdist-sqeuclidean-fp64', 'neighbors': 5, 'tie': 'distance-then-fit-position'}
        if m['schema'] == 'lens-bundle-v4':
            expected_inference.update(
                engine='torch-cpu-fp32-residual-fixed256-v4',
                projection_padding='zero-fill-FP32-leading-real-rows-truncate-before-postprojection',
                projection_padding_value=0.0,
            )
        require(m['inference'] == expected_inference, 'Unknown inference/batch policy')
        require(m['input']['dtype'] == 'float32' and m['input']['preprocessing'] == 'stored-fp16-decoded-fp32-no-renormalization', 'Unsupported input contract')
        require(0 < m['input']['dimension'] <= 1536 and m['input']['contract_id'], 'Invalid input identity')
        declared = set(m['files'])
        actual = {str(f.relative_to(self.root)) for f in self.root.rglob('*') if f.is_file()}
        require(actual == declared | {'manifest.json'}, 'Open file inventory')
        require(sum((r['bytes'] for r in m['files'].values())) <= 768 * 1024 ** 2, 'Bundle exceeds prototype budget')
        for name, r in m['files'].items():
            asset = safe_path(self.root, name)
            require(asset.stat().st_size == r['bytes'] and sha(asset) == r['sha256'], 'Asset hash/size mismatch')
        import torch
        require(torch.get_num_threads() == 4 and torch.get_num_interop_threads() == 1, 'Torch CPU thread policy mismatch; configure 4 intra-op and 1 inter-op threads before loading')
        self.weights = {}
        self.tensors = {}
        used = set()
        for key, model in m['models'].items():
            require(model['architecture'] == 'residual-bottleneck-v1', 'Unrecognized architecture')
            w = arrays(safe_path(self.root, model['weights']))
            used.add(model['weights'])
            self._validate_weights(model, w)
            self.weights[key] = w
            self.tensors[key] = {k: torch.from_numpy(v) for k, v in w.items()}
        for name, p in m['projections'].items():
            require(p['model'] in m['models'] and p['head'] in m['models'][p['model']]['heads'], 'Projection model/head mismatch')
            require(p['dimension'] == m['models'][p['model']]['heads'][p['head']], 'Projection width mismatch')
            if m['schema'] == 'lens-bundle-v2':
                require('postprojection' not in p, 'Version 2 has no postprojection policy')
            else:
                require(p.get('postprojection') in [POST_RAW, POST_UNIT], 'Unknown postprojection policy')
                require(p['postprojection'] == POST_RAW or p['head'].startswith('retrieval'),
                        'Display projections must remain raw')
        self.clusters = {}
        for key, c in m['clusters'].items():
            require(c['projection'] in m['projections'], 'Unknown assignment projection')
            require(c['coordinate_identity'] == coordinate_identity(m, c['projection']), 'Cluster/model/input/batch mismatch')
            model = m['models'][m['projections'][c['projection']]['model']]
            require(c['source_checkpoint_sha256'] == model['source_checkpoint_sha256'], 'Cluster checkpoint mismatch')
            a = arrays(safe_path(self.root, c['arrays']))
            used.add(c['arrays'])
            require(set(a) == {'references', 'fit_positions', 'leaf_labels', 'leaf_to_parent'}, 'Unexpected cluster arrays')
            n = len(a['references'])
            dim = m['projections'][c['projection']]['dimension']
            require(a['references'].shape == (n, dim) and a['references'].dtype == np.float32 and (5 <= n <= 10000), 'Invalid fitted reference coordinates')
            for label in ['fit_positions', 'leaf_labels', 'leaf_to_parent']:
                require(a[label].dtype.kind in 'iu' and a[label].ndim == 1, 'Invalid label/index dtype')
            require(a['fit_positions'].shape == (n,) and a['fit_positions'].min() >= 0 and (a['fit_positions'].max() < 10000) and np.all(np.diff(a['fit_positions'].astype(np.int64)) > 0), 'Fit order must be strictly increasing')
            require(a['leaf_labels'].shape == (n,) and a['leaf_labels'].min() >= 0 and (a['leaf_labels'].max() < len(a['leaf_to_parent'])) and (a['leaf_to_parent'].min() >= 0) and (a['leaf_to_parent'].max() < 10000) and (len(a['leaf_to_parent']) <= n), 'Invalid hierarchy')
            require(c['policy'] == 'leaf80-else-parent80-else-unassigned-lexicographic-v2', 'Unknown assignment policy')
            for level in ['leaf80', 'parent80']:
                cut = c['thresholds'][level]
                require(0 <= cut['confidence'] <= 1 and np.isfinite(cut['radius']) and (cut['radius'] >= 0), 'Invalid threshold')
            self.clusters[key] = (c, a)
        require(used == declared, 'Unused or unbound serving asset')

    def _validate_weights(self, m, w):
        d = self.manifest['input']['dimension']
        h = m['hidden']
        n = m['neck']
        layers = m['layers']
        require(1 <= h <= 2048 and 1 <= n <= 2048 and (1 <= layers <= 8), 'Architecture budget exceeded')
        shapes = {'proj_in.weight': (h, d), 'proj_in.bias': (h,), 'down.0.weight': (n, h), 'down.0.bias': (n,), 'up.0.weight': (h, n), 'up.0.bias': (h,)}
        for i in range(layers - 1):
            shapes.update({f'blocks.{i}.0.weight': (n, n), f'blocks.{i}.0.bias': (n,)})
        allowed_heads = {'display2': 2, 'display3': 3, 'retrieval48': 48}
        if self.manifest['schema'] in ['lens-bundle-v3', 'lens-bundle-v4']:
            allowed_heads.update(retrieval96=96, retrieval192=192)
        for name, width in m['heads'].items():
            require(name in allowed_heads and width == allowed_heads[name], 'Unsupported output head')
            shapes.update({name + '.weight': (width, h), name + '.bias': (width,)})
        require(set(w) == set(shapes), 'Weight schema mismatch')
        for k, shape in shapes.items():
            require(w[k].shape == shape and w[k].dtype == np.float32, 'Weight shape/precision mismatch')

    def project(self, x, *, input_contract):
        m = self.manifest
        require(input_contract == m['input']['contract_id'], 'Input embedding contract mismatch')
        require(isinstance(x, np.ndarray) and x.dtype == np.float32 and (x.ndim == 2) and (x.shape[1] == m['input']['dimension']), 'Expected declared FP32 embedding matrix')
        require(len(x) <= 4096 and np.isfinite(x).all(), 'Request exceeds row bound or is nonfinite')
        require(np.array_equal(x, x.astype(np.float16).astype(np.float32)), 'Expected stored FP16 values decoded to FP32; no implicit preprocessing')
        out = {p: np.empty((len(x), spec['dimension']), np.float32) for p, spec in m['projections'].items()}
        import torch
        import torch.nn.functional as F
        require(torch.get_num_threads() == 4 and torch.get_num_interop_threads() == 1, 'Torch CPU thread policy changed')
        with torch.inference_mode(), torch.autocast(device_type='cpu', enabled=False):
            for name, model in m['models'].items():
                w = self.tensors[name]

                def linear(z, key):
                    return F.linear(z, w[key + '.weight'], w[key + '.bias'])
                for i in range(0, len(x), 256):
                    rows = min(256, len(x) - i)
                    if m['schema'] == 'lens-bundle-v4':
                        # A fixed matrix shape avoids request-size-dependent GEMM
                        # arithmetic. Padding is discarded before normalization.
                        chunk = np.zeros((256, x.shape[1]), dtype=np.float32)
                        chunk[:rows] = x[i:i + rows]
                    else:
                        chunk = np.ascontiguousarray(x[i:i + 256])
                        if not chunk.flags.writeable:
                            chunk = chunk.copy(order='C')
                    z = torch.from_numpy(chunk)
                    z = F.relu(linear(z, 'proj_in'))
                    z = F.relu(linear(z, 'down.0'))
                    for j in range(model['layers'] - 1):
                        z = z + F.relu(linear(z, f'blocks.{j}.0'))
                    z = F.relu(linear(z, 'up.0'))
                    for p, spec in m['projections'].items():
                        if spec['model'] == name:
                            out[p][i:i + rows] = linear(z, spec['head']).numpy()[:rows]
        require(all((np.isfinite(z).all() for z in out.values())), 'Nonfinite output')
        for name, spec in m['projections'].items():
            if spec.get('postprojection') == POST_UNIT:
                with np.errstate(over='ignore', invalid='ignore'):
                    norms = np.linalg.norm(out[name], axis=1, keepdims=True)
                require(np.isfinite(norms).all(), 'Nonfinite postprojection norm')
                out[name] = out[name] / np.maximum(norms, np.float32(1e-30))
        require(all((np.isfinite(z).all() for z in out.values())), 'Nonfinite postprojection output')
        return out

    def assign(self, x, *, input_contract, cluster):
        c, a = self.clusters[cluster]
        z = self.project(x, input_contract=input_contract)[c['projection']]
        return self._assign_projected(z, c, a)

    def project_and_assign(self, x, *, input_contract, cluster):
        """Return all coordinates and frozen assignments from one projection.

        Accepts the same raw stored-embedding rows as project()/assign(); callers
        cannot supply replacement coordinates through this public API.
        """
        c, a = self.clusters[cluster]
        coordinates = self.project(x, input_contract=input_contract)
        assignments = self._assign_projected(coordinates[c['projection']], c, a)
        return coordinates, assignments

    def _assign_projected(self, z, c, a):
        """Internal assignment kernel; z comes from this bundle's project()."""
        n = len(z)
        out = {k: np.empty(n, dtype=t) for k, t in [('leaf_vote', 'i4'), ('parent_vote', 'i4'), ('leaf_confidence', 'f8'), ('parent_confidence', 'f8'), ('radius_squared', 'f8'), ('level', 'i1'), ('leaf', 'i4'), ('parent', 'i4')]}
        for start in range(0, n, 128):
            dist = cdist(z[start:start + 128], a['references'], 'sqeuclidean')
            for j, row in enumerate(dist):
                i = start + j
                nn = np.lexsort((a['fit_positions'], row))[:5]
                radius = float(row[nn[-1]])
                winners = []
                conf = []
                for labels in [a['leaf_labels'][nn], a['leaf_to_parent'][a['leaf_labels'][nn]]]:
                    counts = np.bincount(labels)
                    winning = np.flatnonzero(counts == counts.max())
                    winner = next((int(v) for v in labels if v in winning))
                    winners.append(winner)
                    conf.append(float(counts[winner] / 5))
                accept = lambda k, v: v > c['thresholds'][k]['confidence'] or (v == c['thresholds'][k]['confidence'] and radius <= c['thresholds'][k]['radius'])
                leafok = accept('leaf80', conf[0])
                parentok = accept('parent80', conf[1])
                level = 2 if leafok else 1 if parentok else 0
                values = [*winners, *conf, radius, level, winners[0] if leafok else -1, int(a['leaf_to_parent'][winners[0]]) if leafok else winners[1] if parentok else -1]
                for k, v in zip(out, values):
                    out[k][i] = v
        return out


def main(argv=None) -> int:
    """Verify or use an explicitly selected candidate on stored embeddings."""
    import argparse
    import os
    import sys
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['verify', 'project', 'assign'])
    parser.add_argument('--bundle', required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--allow-candidate', action='store_true')
    parser.add_argument('--input', help='Numeric NPY containing stored FP16 values decoded to FP32')
    parser.add_argument('--input-contract')
    parser.add_argument('--cluster')
    parser.add_argument('--output', help='New numeric NPZ outside the closed bundle directory')
    args = parser.parse_args(argv)
    try:
        import torch

        torch.set_num_threads(4)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        bundle = Bundle(args.bundle, args.manifest_sha256,
                        allow_candidate=args.allow_candidate)
        receipt = {
            'status': bundle.manifest['status'],
            'manifest_sha256': args.manifest_sha256,
            'input_contract': bundle.manifest['input']['contract_id'],
        }
        if args.action == 'verify':
            receipt.update(verified=True, models=list(bundle.manifest['models']),
                           clusters=list(bundle.clusters))
        else:
            require(args.input is not None and args.output is not None,
                    'Input and output are required')
            if args.action == 'assign':
                require(args.cluster in bundle.clusters, 'Choose a declared cluster')
            output = Path(args.output).absolute()
            require(not output.resolve().is_relative_to(bundle.root),
                    'Output must be outside the closed bundle directory')
            require(not output.exists() and not output.is_symlink(),
                    'Refusing to overwrite output')
            rows = np.load(args.input, allow_pickle=False, mmap_mode='r')
            result = (bundle.project(rows, input_contract=args.input_contract)
                      if args.action == 'project' else
                      bundle.assign(rows, input_contract=args.input_contract,
                                    cluster=args.cluster))
            # Publish only a complete archive, without replacing any existing path.
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=output.parent, delete=False,
                                                 prefix='.lens-result-') as handle:
                    temporary = Path(handle.name)
                    np.savez(handle, **result)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.link(temporary, output)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            receipt.update(output=str(output), rows=len(rows), action=args.action)
            if args.action == 'assign':
                receipt['cluster'] = args.cluster
        print(json.dumps(receipt, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        print(f'lens bundle: {error}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
