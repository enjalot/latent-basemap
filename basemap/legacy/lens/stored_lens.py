"""Row IDs and identity receipts around the unchanged candidate lens runtime."""
import hashlib
import json
from pathlib import Path

import numpy as np

from basemap.lens_bundle import Bundle, coordinate_identity, require, sha


def describe(bundle, manifest_sha256):
    """Describe a verified bundle; reject post-load manifest mutation."""
    path = bundle.root / 'manifest.json'
    require(sha(path) == manifest_sha256, 'Manifest hash mismatch')
    require(json.loads(path.read_text()) == bundle.manifest,
            'Bundle manifest changed after loading')
    m = bundle.manifest
    return {
        'receipt_schema': 'stored-lens-receipt-v1',
        'status': m['status'], 'bundle_schema': m['schema'],
        'manifest_sha256': manifest_sha256, 'input_contract': m['input']['contract_id'],
        'inference': m['inference'], 'runtime': m.get('runtime', {}),
        'projections': {
            name: {'model': p['model'], 'head': p['head'], 'dimension': p['dimension'],
                   'postprojection': p.get('postprojection', {'mode': 'none'}),
                   'coordinate_identity': coordinate_identity(m, name),
                   'source_checkpoint_sha256': m['models'][p['model']]['source_checkpoint_sha256']}
            for name, p in m['projections'].items()
        },
        'clusters': {
            name: {'projection': c['projection'], 'coordinate_identity': c['coordinate_identity'],
                   'source_checkpoint_sha256': c['source_checkpoint_sha256'],
                   'arrays_sha256': m['files'][c['arrays']]['sha256'],
                   'policy': c['policy'], 'thresholds': c['thresholds']}
            for name, c in m['clusters'].items()
        },
    }


def transform_rows(bundle, rows, row_ids, *, input_contract, manifest_sha256,
                   cluster=None):
    """Preserve caller order/IDs and return coordinates, optional assignments, receipt.

    Uses public Bundle methods without modifying their arithmetic. With a cluster,
    project_and_assign() returns both outputs from one projection.
    IDs are labels, not lookup keys: repeated IDs are preserved, never deduplicated.
    """
    require(isinstance(row_ids, np.ndarray) and row_ids.ndim == 1
            and row_ids.dtype.kind in 'iuSU', 'Expected integer or fixed-width string row IDs')
    require(isinstance(rows, np.ndarray) and rows.ndim == 2
            and len(row_ids) == len(rows) <= 4096, 'Row IDs must match the bounded input rows')
    require(row_ids.nbytes <= 8 * 1024**2, 'Row ID array exceeds 8 MiB')
    receipt = describe(bundle, manifest_sha256)
    require(cluster is None or cluster in bundle.clusters, 'Choose a declared cluster')
    if cluster is None:
        coordinates = bundle.project(rows, input_contract=input_contract)
    else:
        coordinates, assignments = bundle.project_and_assign(
            rows, input_contract=input_contract, cluster=cluster)
    arrays = {'row_ids': row_ids.copy()}
    arrays.update({f'projection__{key}': value for key, value in coordinates.items()})
    if cluster is not None:
        arrays.update({f'assignment__{key}': value for key, value in assignments.items()})
    receipt.update(action='transform', rows=len(rows), selected_cluster=cluster,
                   projection_calls=1,
                   row_ids={'dtype': row_ids.dtype.str, 'shape': list(row_ids.shape),
                            'sha256_c_order_bytes': hashlib.sha256(row_ids.tobytes(order='C')).hexdigest()},
                   output_arrays={k: {'dtype': v.dtype.str, 'shape': list(v.shape)}
                                  for k, v in arrays.items()})
    # A receipt snapshot must not remain aliased to caller-mutable manifest dicts.
    return arrays, json.loads(json.dumps(receipt, allow_nan=False))


def main(argv=None):
    """CLI for the explicit candidate bundle and stored-row adapter."""
    import argparse
    import os
    import sys
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['verify', 'transform'])
    parser.add_argument('--bundle', required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--allow-candidate', action='store_true')
    parser.add_argument('--input')
    parser.add_argument('--row-ids', help='Integer or fixed-width string NPY; order matches input')
    parser.add_argument('--input-contract')
    parser.add_argument('--cluster')
    parser.add_argument('--output', help='New NPZ outside bundle; includes UTF-8 receipt_json bytes')
    args = parser.parse_args(argv)
    try:
        import torch
        torch.set_num_threads(4)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        bundle = Bundle(args.bundle, args.manifest_sha256, allow_candidate=args.allow_candidate)
        if args.action == 'verify':
            receipt = describe(bundle, args.manifest_sha256)
            receipt.update(action='verify', verified=True)
        else:
            require(all([args.input, args.row_ids, args.output]), 'Input, row IDs and output required')
            output = Path(args.output).absolute()
            require(not output.resolve().is_relative_to(bundle.root), 'Output must be outside bundle')
            require(not output.exists() and not output.is_symlink(), 'Refusing to overwrite output')
            rows = np.load(args.input, allow_pickle=False, mmap_mode='r')
            ids = np.load(args.row_ids, allow_pickle=False, mmap_mode='r')
            arrays, receipt = transform_rows(bundle, rows, ids, input_contract=args.input_contract,
                                            manifest_sha256=args.manifest_sha256, cluster=args.cluster)
            encoded = json.dumps(receipt, sort_keys=True, allow_nan=False).encode('utf-8')
            arrays['receipt_json'] = np.frombuffer(encoded, dtype=np.uint8)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=output.parent, delete=False,
                                                 prefix='.stored-lens-') as handle:
                    temporary = Path(handle.name)
                    np.savez(handle, **arrays)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.link(temporary, output)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            receipt.update(output=str(output), output_sha256=sha(output))
        print(json.dumps(receipt, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        print(f'stored lens: {error}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
