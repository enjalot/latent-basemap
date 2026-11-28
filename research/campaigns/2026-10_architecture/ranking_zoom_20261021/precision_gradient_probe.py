"""Training-only endpoint diagnostic; no optimizer, fit, or recipe changes."""
import gc
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from .bootstrap import ROOT, REPO, sha, write
from experiments.benchmark_20261019.parametric_fit import NormalizedRole, model_state_sha, directory_sha


def bind(path):
    return dict(path=str(path), sha256=sha(path))


def coordinate_stats(coordinates):
    import torch
    from .ranking import relative_ranking_loss
    value = coordinates.detach().cpu().clone()
    a, p, n = value[:, 0].float(), value[:, 1].float(), value[:, 2].float()
    dp, dn = (a-p).square().sum(-1), (a-n).square().sum(-1)
    an = (a == n).all(-1); ap = (a == p).all(-1)
    result = dict(coordinate_dtype=str(value.dtype),
        anchor_negative_coincidence_fraction=float(an.float().mean()),
        anchor_positive_coincidence_fraction=float(ap.float().mean()),
        all_three_coincidence_fraction=float((an & ap).float().mean()),
        positive_strictly_closer_fraction=float((dp < dn).float().mean()),
        positive_negative_tie_fraction=float((dp == dn).float().mean()),
        squared_distance_medians=dict(positive=float(dp.median()), negative=float(dn.median())))
    for mode, inputs in [('native_output_dtype', value), ('fp32_coordinates', value.float())]:
        x = inputs.detach().clone().requires_grad_(True)
        loss = relative_ranking_loss(x[:, 0], x[:, 1], x[:, 2])
        assert torch.isfinite(loss)
        grad, = torch.autograd.grad(loss, x)
        grad = grad.float(); finite = torch.isfinite(grad).all(dim=(1, 2))
        norm = grad[finite].double().square().sum(dim=(1, 2)).sqrt()
        result[mode] = dict(loss=float(loss.detach()),
            zero_coordinate_gradient_fraction=float((grad == 0).all(dim=(1, 2)).float().mean()),
            nonfinite_coordinate_gradient_fraction=float((~finite).float().mean()),
            finite_gradient_norm_quantiles=torch.quantile(norm, torch.tensor([0., .5, .95, 1.], dtype=norm.dtype)).tolist() if len(norm) else None,
            normalization='Unweighted, unscaled mean over 4096 triplets. The training batch, auxiliary weight and AMP GradScaler are not reconstructed; this is not a training-gradient zero/overflow rate.')
    return result


def qualify():
    import torch
    x = torch.tensor([[[0., 0.], [1., 0.], [0., 0.]]])
    r = coordinate_stats(x)
    assert r['all_three_coincidence_fraction'] == 0
    assert r['anchor_negative_coincidence_fraction'] == 1
    assert r['fp32_coordinates']['zero_coordinate_gradient_fraction'] == 1
    x[0, 2, 0] = .25
    assert coordinate_stats(x)['fp32_coordinates']['zero_coordinate_gradient_fraction'] == 0
    return dict(anchor_equals_negative_has_zero_gradient_with_distinct_positive=True,
                separated_negative_has_nonzero_gradient=True)


def run():
    from basemap.run_controller import require_active_lease
    require_active_lease()
    started = time.monotonic()
    registration_path = ROOT/'reports/training-precision-gradient-registration-v1.json'
    registration = json.loads(registration_path.read_text())
    entries = json.loads((ROOT/'reports/research-parent-registry-v1.json').read_text())
    entries = [e for e in entries if e['training_rows'] == 524288]
    assert {e['dataset'] for e in entries} == set(registration['conditions'])
    base = json.loads(Path(entries[0]['parent_spec']).read_text())
    vendor = Path(base['umap_vendor_site'])
    assert directory_sha(vendor) == base['umap_vendor_site_sha256']
    sys.path.insert(0, str(vendor))
    os.environ.setdefault('NVIDIA_TF32_OVERRIDE', '0')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.25)
    torch.cuda.reset_peak_memory_stats()
    qualification = qualify()
    results = []
    for entry in entries:
        key = entry['key']; n = entry['training_rows']
        mp = ROOT/'triplets'/key/'receipt.json'; mined = json.loads(mp.read_text())
        assert mined['status'] == 'complete' and mined['roles_opened'] == ['train']
        assert mined['development_opened'] is False and mined['sealed_test_opened'] is False
        gp = Path(mined['gather_receipt_path']); assert sha(gp) == mined['gather_receipt_sha256']
        gather = json.loads(gp.read_text()); assert sha(gather['output']['path']) == gather['output']['sha256']
        source = NormalizedRole({}, dict(vectors=gather['output']['path'], rows=n))
        tr = mined['artifacts']['triplets']; assert sha(tr['path']) == tr['sha256']
        selected = np.load(tr['path'], allow_pickle=False)[:4096]
        assert selected.shape == (4096, 3)
        features = torch.from_numpy(source[selected.reshape(-1)]).cuda()
        roles = [('parent', Path(entry['parent_fit']), Path(entry['parent_review']))]
        roles += [(arm, ROOT/'research'/f'{key}-{arm}-v1'/'fit_receipt.json',
                   ROOT/'reports'/f'{key}-{arm}-v1-review.json') for arm in ('control', 'ranking')]
        for arm, fp, rp in roles:
            fit, review = [json.loads(p.read_text()) for p in (fp, rp)]
            assert fit['status'] == 'complete' and review['status'] == 'passed' and not review['failures']
            assert review['fit_receipt'] == bind(fp)
            assert fit['binding']['core_source_sha256'] == sha(REPO/'basemap/pumap/parametric_umap/core.py')
            assert fit['binding']['train_rows'] == n and fit['binding']['dimension'] == 2
            assert fit['binding']['role_manifest_sha256'] == mined['role_manifest_sha256']
            assert sha(fit['model_path']) == fit['model_sha256']
            model = ParametricUMAP.load(fit['model_path'], device='cuda'); model.model.eval()
            state = model_state_sha(model.model); assert state == fit['trained_state_sha256']
            modes = {}
            for name, x, amp in [('fp32_input_fp32_forward', features, False),
                                 ('fp16_input_fp32_forward', features.half().float(), False),
                                 ('fp16_input_amp_forward', features.half(), True)]:
                with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.float16, enabled=amp):
                    coordinates = model.model(x).reshape(4096, 3, 2)
                modes[name] = coordinate_stats(coordinates)
                if arm != 'parent':
                    previous = fit['training_pool_precision_probe']['modes'][name]
                    assert previous['coordinate_dtype'] == modes[name]['coordinate_dtype']
                    assert previous['coincident_triplet_fraction'] == modes[name]['all_three_coincidence_fraction']
                    np.testing.assert_allclose(previous['relative_ranking_loss'], modes[name]['fp32_coordinates']['loss'], atol=1e-6, rtol=0)
            assert model_state_sha(model.model) == state
            results.append(dict(dataset=entry['dataset'], arm=arm, fit=bind(fp), fit_review=bind(rp),
                triplet_receipt=bind(mp), model_parameters_and_buffers_unchanged=True,
                persisted_endpoint_probe_reproduced=arm != 'parent', modes=modes))
            del model, coordinates; gc.collect(); torch.cuda.empty_cache()
        del features, source; gc.collect(); torch.cuda.empty_cache()
    require_active_lease()
    output = ROOT/'reports/training-precision-gradient-diagnostic-v1.json'
    assert not output.exists()
    write(output, dict(status='complete', registration=bind(registration_path), qualification=qualification,
        training_rows=524288, triplets_per_condition=4096, models=len(results), results=results,
        elapsed_seconds=time.monotonic()-started, peak_allocated_vram_bytes=torch.cuda.max_memory_allocated(),
        source_roles_opened=['train'], sealed_test_opened=False, development_opened=False,
        inference_only=True, optimizer_steps=0,
        training_gradient_scaler_not_reconstructed=True,
        interpretation='Exploratory endpoint diagnostic on frozen training triplets. Coordinate-level derivatives do not measure parameter gradients or explain the full training trajectory. Existing candidate recipes and gates are unchanged.'))
    print(json.dumps(dict(status='complete', models=len(results), seconds=time.monotonic()-started)))


def wait_then_run(job_key):
    from .scheduler import alive
    from .correction_scores import run_job
    path = ROOT/'jobs'/job_key/'state.json'
    state = json.loads(path.read_text())
    if state['status'] == 'running':
        controller = state['controller']
        assert alive(controller), 'wait target must be confirmed live'
        while alive(controller):
            time.sleep(.5)
    # Admission still checks every current owner, even if another fit wins the gap.
    result = run_job(str(ROOT/'specs/training-precision-gradient-v1.job.json'))
    assert result['returncode'] == 0, result


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'wait':
        wait_then_run(sys.argv[2])
    else:
        run()
