"""W4: one global 3D network at width 4096, otherwise the UC_W2048_D3 recipe (universality-capacity batch 2).

Same registration cell, graph, training role, update count, seed and rank policy as
openalex-A4000000-w2048-d3-s42; only hidden_dim changes. No learning-curve panels
(they read fitted/calibration rows). Exports the final state and dev-query / 4M
clean-reference coordinates.
"""
import hashlib, json, os, signal, sys, time
from pathlib import Path

import numpy as np

OUT = Path('/data2/latent-basemap-research/ruler-20261109/w4/fits')
B2 = Path('/data/latent-basemap/sandbox/universality-capacity-batch2-20261029')
REG = B2 / 'registrations/capacity-dimension-v1.json'
UPDATES = 650874
WIDTH = 4096
DEV = 4096
HOSTS = {ds: f'/data2/latent-basemap-research/next-20261105/shared/{ds}-reference/scratch/canonical.npy' for ds in ('openalex', 'monet')}
QUERIES = {ds: f'/data2/latent-basemap-research/universality-capacity-20261028/data/{ds}/evaluation-v1/queries.npz' for ds in HOSTS}


def run(ds):
    for k, v in dict(GROUPED_NEGATIVES='0', ENDPOINT_REUSE='0', PER_BATCH_EDGE_THRESHOLD='400000000').items():
        os.environ.setdefault(k, v)
    sys.path.insert(0, '/data/latent-basemap/parametric-umap06-site')
    from experiments.universality_capacity_20261029.common import read, checked, bind, sha
    from experiments.universality_capacity_20261029 import fits as b2fits
    from experiments.universality_capacity_20261028 import sources, observed_training
    from basemap.run_controller import GpuLease
    import torch
    from experiments.scale_explained_20261026.dose_fit import controlled_config, model_state_sha
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    from basemap.coarse.models import global_checkpoint, forward_global

    base = f'{ds}-A4000000-w2048-d3-s42'
    name = f'{ds}-A4000000-w{WIDTH}-d3-s42'
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'fit.json').exists():
        print('already complete', name); return
    r = read(REG); c = next(v for v in r['cells'] if v['id'] == base)
    ctl = read(B2 / 'artifacts/fits' / base / 'fit.json')
    lease = GpuLease(timeout=None, controller_id=f'ruler-w4-{name}'); lease.acquire()
    started = time.monotonic()
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.90); torch.cuda.reset_peak_memory_stats()
    source = sources.Source(ds); role = source.role(c['role'])
    assert bind(source.role_path) == r['roles'][ds]
    with b2fits.graph_bytes(c) as (edge, fr, gr):
        assert fr['status'] == gr['status'] == 'complete' and gr['actual_n'] == len(role)
        t = time.monotonic(); x = role.materialize(); load_seconds = time.monotonic() - t
        input_sha = hashlib.sha256(memoryview(x).cast('B')).hexdigest()
        assert input_sha == gr['normalized_input_sha256'] == ctl['full_input_sha256'], 'training input differs'
        assert sha(edge) == fr['edges']['sha256']
        manifest = checked(fr['manifest'])
        recipe = controlled_config(len(role), fr['edge_count'], 2, 768, seed=42, target_updates=UPDATES)
        recipe['dimension'] = c['dimension']; recipe['kwargs']['n_components'] = c['dimension']
        kwargs = dict(recipe['kwargs'], hidden_dim=WIDTH, gpu_resident_data=True, gpu_resident_vram_budget_gb=26,
                      require_graph_manifest=True, graph_manifest_path=str(manifest), graph_manifest_sha256=sha(manifest))
        policy = dict(clock='successful_updates', refresh_period=29813, rank_seed_base=271028, repulsion_scale=.5**.75, checkpoint_period=50000)
        diff_c = {k: (ctl['constructor'].get(k), kwargs.get(k)) for k in set(ctl['constructor']) | set(kwargs) if ctl['constructor'].get(k) != kwargs.get(k)}
        assert set(diff_c) == {'hidden_dim'}, diff_c
        cr = {k: v for k, v in ctl['recipe'].items() if k != 'kwargs'}; nr = {k: v for k, v in recipe.items() if k != 'kwargs'}
        diff_r = {k: (cr.get(k), nr.get(k)) for k in set(cr) | set(nr) if cr.get(k) != nr.get(k)}
        assert not diff_r, diff_r
        assert {k: v for k, v in ctl['recipe']['kwargs'].items() if k != 'hidden_dim'} == {k: v for k, v in recipe['kwargs'].items() if k != 'hidden_dim'}
        assert ctl['rank_policy'] == policy, (ctl['rank_policy'], policy)
        identity = dict(experiment='ruler-w4', cell=name, base_cell=base, width=WIDTH, seed=42, input_sha256=input_sha, graph=fr['graph'], fuzzy_graph=fr['edges'])
        observation = dict(curve_updates=[], export_updates=[UPDATES], checkpoint_dir=str(out), model_dir=str(out))
        Model = observed_training.factory(policy, identity, observation)
        torch.manual_seed(42); torch.cuda.manual_seed_all(42)
        model = Model(**kwargs)
        signal.signal(signal.SIGTERM, lambda *_: setattr(model, '_uc_stop_requested', True))
        resume = sorted(out.glob('ckpt-step*.pt'), key=lambda p: int(p.stem.split('step')[1]))
        t = time.monotonic()
        model.fit(x, precomputed_edges_path=str(edge), random_state=42, checkpoint_every_epochs=0, checkpoint_dir=str(out),
                  resume_from=str(resume[-1]) if resume else None, verbose=False)
        torch.cuda.synchronize(); fit_seconds = time.monotonic() - t
    stats = model._train_stats
    params = sum(p.numel() for p in model.model.parameters())
    print('parameters', params, flush=True)
    if int(stats['positive_lr_optimizer_steps']) != UPDATES:
        print('stopped early at', int(stats['positive_lr_optimizer_steps']), 'updates after', round(fit_seconds), 's'); lease.release(); return
    assert all(torch.isfinite(p).all() for p in model.model.parameters())
    final = out / f'model-u{UPDATES}.pt'
    loaded = ParametricUMAP.load(str(final), device='cuda'); assert model_state_sha(loaded.model) == model_state_sha(model.model)
    del loaded, model, x; torch.cuda.empty_cache()
    net, meta = global_checkpoint(final, 'cuda'); assert meta['dimension'] == 3 and meta['width'] == WIDTH
    q = np.load(QUERIES[ds]); t = time.monotonic()
    np.save(out / 'query.npy', forward_global(net, q['vectors'][:DEV]))
    refs = np.load(HOSTS[ds], mmap_mode='r'); assert refs.shape == (4000000, 768)
    dest = np.lib.format.open_memmap(out / 'reference.npy', mode='w+', dtype=np.float32, shape=(4000000, 3))
    for a in range(0, 4000000, 131072):
        dest[a:a + 131072] = forward_global(net, refs[a:a + 131072])
    dest.flush(); del dest
    proj_seconds = time.monotonic() - t
    summary = observed_training.clean({k: v for k, v in stats.items() if k not in ('uc_exposure', 'rank_sampling_control', 'uc_negative_rank_samples', 'uc_retired_checkpoints')})
    import subprocess
    freeze = subprocess.run(['/home/enjalot/.local/bin/uv', 'pip', 'freeze', '--python', sys.executable], capture_output=True, text=True).stdout
    (out / 'fit.json').write_text(json.dumps(dict(status='complete', cell=name, base_cell=base, dataset=ds, dimension=3, seed=42, width=WIDTH, updates=UPDATES,
        parameter_count=params, recipe=recipe, constructor=kwargs, rank_policy=policy, control_recipe_diff=dict(constructor=diff_c, recipe=diff_r),
        input_sha256=input_sha, model=dict(path=str(final), sha256=sha(final), bytes=final.stat().st_size),
        load_seconds=load_seconds, fit_seconds=fit_seconds, projection_seconds=proj_seconds, elapsed_seconds=time.monotonic() - started,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        environment_freeze_sha256=hashlib.sha256(freeze.encode()).hexdigest(), torch=torch.__version__, numpy=np.__version__,
        training_stats={k: v for k, v in summary.items() if len(json.dumps(v, default=str)) < 400}), indent=1, default=str))
    for p in out.glob('ckpt-step*.pt'):
        p.unlink()
    source.close(); lease.release()
    print('complete', name, f'{fit_seconds:.0f}s fit', flush=True)


if __name__ == '__main__':
    run(*sys.argv[1:])
