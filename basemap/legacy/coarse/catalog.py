"""Artifact persistence inventory using existing fit audits and array headers."""
from pathlib import Path
import numpy as np
from .io import read, write, checked


def persistence_inventory(root, roster, spec):
    root = Path(root)
    records = []
    for item in spec['profiles']:
        fit_path = checked(item['fit'])
        fit = read(fit_path)
        base = fit_path.parent
        files = {}
        for name in ['model', 'heads', 'package']:
            expected = fit[name]
            path = Path(expected['path'])
            assert path.is_file() and path.stat().st_size == expected['bytes']
            files[name] = expected
        new_fit = fit.get('kind') != 'existing_export_no_fit'
        if new_fit:
            for name in ['initialization.pt', 'restart.pt']:
                path = base / name
                assert path.is_file() and path.stat().st_size > 0
                files[name] = dict(path=str(path), bytes=path.stat().st_size)
            if fit['coefficient'] is not None:
                calibration = base / 'calibration.json'
                assert calibration.is_file() and calibration.stat().st_size > 0
                files['calibration.json'] = dict(path=str(calibration), bytes=calibration.stat().st_size)
                path = base / 'warmup.pt'
                # Older registered fits did not promise a warmup checkpoint.
                if item.get('require_warmup', False):
                    assert path.is_file() and path.stat().st_size > 0
                if path.exists():
                    files['warmup.pt'] = dict(path=str(path), bytes=path.stat().st_size)
            if fit.get('initialization_source'):
                path = base / 'initial-package.pt'
                assert path.is_file() and path.stat().st_size > 0
                files['initial-package.pt'] = dict(path=str(path), bytes=path.stat().st_size)
        modes = {}
        for mode in item['modes']:
            name = fit['arm'] + '__' + mode
            directory = root / 'coordinates' / fit['dataset'] / name
            manifest = read(checked(item['coordinate_manifests'][mode]))
            arrays = {}
            for role, count in [('query', 6656), ('train', 2000000), ('reference', 4000000)]:
                expected = manifest['coordinates'][role]
                path = directory / (role + '.npy')
                assert str(path) == expected['path']
                assert path.is_file() and path.stat().st_size == expected['bytes']
                array = np.load(path, mmap_mode='r', allow_pickle=False)
                assert array.shape == (count, fit['config']['dimension'])
                assert array.dtype == np.float32
                arrays[role] = dict(path=str(path), bytes=path.stat().st_size,
                                    shape=list(array.shape), dtype=str(array.dtype),
                                    prior_sha256=expected['sha256'])
            audit = read(checked(item['fit_audits'][mode]))
            assert audit['status'] == 'pass'
            modes[mode] = dict(coordinates=arrays, fit_audit=item['fit_audits'][mode])
        records.append(dict(dataset=fit['dataset'], arm=fit['arm'], new_fit=new_fit,
                            config=fit['config'], fit=item['fit'], files=files, modes=modes))
    expected = {(v['dataset'], v['arm']) for v in roster['inventory_cells']}
    actual = {(v['dataset'], v['arm']) for v in records}
    assert actual == expected and len(actual) == len(records)
    write(root / 'verification' / spec['output_name'], dict(
        status='pass', fit_record_count=len(records),
        newly_fitted_models=sum(v['new_fit'] for v in records), records=records,
        scope='Persistence inventory: existing audited bindings, current file sizes and array headers. '
              'No model tensor or coordinate-value retest, new metric, or protected-population read. '
              'Prior content hashes are reported as prior hashes, not newly recomputed here.'))
