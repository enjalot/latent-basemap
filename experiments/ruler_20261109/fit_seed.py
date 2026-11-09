"""R3: one seed of the 2M-row width-1024 global network, in the structured controls' recipe.

Reuses the phase-a controls runner logic (structured_basemap_20261031/fits.py) with
three changes, all deliberate:
 - seed and output dimension are arguments; rank_seed_base is 271028 + 1000*(seed-42),
   so seed 42 keeps the controls' direction sequence and other seeds get their own;
 - no learning-curve panels (they read fitted/calibration queries and cost GPU time);
 - only the final inference state is exported.
"""
import json, os, signal, sys, time
from pathlib import Path

import numpy as np

ROOT = Path('/data2/latent-basemap-research/ruler-20261109/r3/fits')
PHASE_A = Path('/data2/latent-basemap-research/structured-basemap-20261031/phase-a')
UPDATES = 650874
DEV = 4096
HOSTS = {
    'openalex': '/data2/latent-basemap-research/next-20261105/shared/openalex-reference/scratch/canonical.npy',
    'monet': '/data2/latent-basemap-research/next-20261105/shared/monet-reference/scratch/canonical.npy',
}
QUERIES = {ds: f'/data2/latent-basemap-research/universality-capacity-20261028/data/{ds}/evaluation-v1/queries.npz' for ds in HOSTS}


def run(ds, dim, seed):
    dim, seed = int(dim), int(seed)
    for k, v in dict(GROUPED_NEGATIVES='0', ENDPOINT_REUSE='0', PER_BATCH_EDGE_THRESHOLD='400000000').items():
        os.environ[k] = v
    sys.path.insert(0, '/data/latent-basemap/parametric-umap06-site')
    from basemap.run_controller import GpuLease
    import torch
    from experiments.scale_explained_20261026.dose_fit import controlled_config, model_state_sha
    from experiments.structured_basemap_20261031 import sources
    from experiments.structured_basemap_20261031.common import bind, checked, read, write
    from experiments.universality_capacity_20261028 import observed_training
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    from basemap.coarse.models import global_checkpoint, forward_global

    name = f'{ds}-A2000000-w1024-d{dim}-s{seed}'
    out = ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'fit.json').exists():
        print('already complete', name)
        return
    lease = GpuLease(timeout=None, controller_id=f'ruler-r3-{name}')
    lease.acquire()
    started = time.monotonic()
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(26 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.reset_peak_memory_stats()

    graph_dir = PHASE_A / 'graphs' / f'{ds}-A-2000000-v1'
    fr = read(graph_dir / 'fuzzy.json'); gr = read(checked(fr['graph']))
    assert fr['status'] == gr['status'] == 'complete' and gr['actual_n'] == 2000000
    source = sources.Source(ds)
    role = source.role('train_A_2000000')
    t = time.monotonic(); x = role.materialize(); load_seconds = time.monotonic() - t
    import hashlib
    input_sha = hashlib.sha256(memoryview(x).cast('B')).hexdigest()
    assert input_sha == gr['normalized_input_sha256'], 'training input differs from graph input'
    edge = checked(fr['edges']); manifest = checked(fr['manifest'])

    recipe = controlled_config(2000000, fr['edge_count'], dim, 768, seed=seed, target_updates=UPDATES)
    from experiments.structured_basemap_20261031.common import sha
    kwargs = dict(recipe['kwargs'], hidden_dim=1024, gpu_resident_data=True, gpu_resident_vram_budget_gb=26,
                  require_graph_manifest=True, graph_manifest_path=str(manifest), graph_manifest_sha256=sha(manifest))
    policy = dict(clock='successful_updates', refresh_period=29813, rank_seed_base=271028 + 1000 * (seed - 42),
                  repulsion_scale=.5**.75, checkpoint_period=50000)

    # field-by-field recipe check against the seed-42 2D control of the same dataset
    ctl = read(PHASE_A / 'fits' / f'{ds}-A2000000-w1024-d2-s42' / 'fit.json')
    diff_c = {k: (ctl['constructor'].get(k), kwargs.get(k)) for k in set(ctl['constructor']) | set(kwargs) if ctl['constructor'].get(k) != kwargs.get(k)}
    assert set(diff_c) <= {'n_components'}, diff_c
    ctl_r = {k: v for k, v in ctl['recipe'].items() if k != 'kwargs'}
    new_r = {k: v for k, v in recipe.items() if k != 'kwargs'}
    diff_r = {k: (ctl_r.get(k), new_r.get(k)) for k in set(ctl_r) | set(new_r) if ctl_r.get(k) != new_r.get(k)}
    assert set(diff_r) <= {'dimension', 'seed'}, diff_r
    diff_p = {k: (ctl['rank_policy'].get(k), policy.get(k)) for k in set(ctl['rank_policy']) | set(policy) if ctl['rank_policy'].get(k) != policy.get(k)}
    assert set(diff_p) <= {'rank_seed_base'}, diff_p
    assert input_sha == ctl['full_input_sha256']

    identity = dict(experiment='ruler-r3', cell=name, seed=seed, dimension=dim, input_sha256=input_sha, fuzzy_graph=fr['edges'], graph=fr['graph'])
    observation = dict(curve_updates=[], export_updates=[UPDATES], checkpoint_dir=str(out), model_dir=str(out))
    Model = observed_training.factory(policy, identity, observation)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = Model(**kwargs)
    signal.signal(signal.SIGTERM, lambda *_: setattr(model, '_uc_stop_requested', True))
    resume = sorted(out.glob('ckpt-step*.pt'), key=lambda p: int(p.stem.split('step')[1]))
    t = time.monotonic()
    model.fit(x, precomputed_edges_path=str(edge), random_state=seed, checkpoint_every_epochs=0,
              checkpoint_dir=str(out), resume_from=str(resume[-1]) if resume else None, verbose=False)
    torch.cuda.synchronize(); fit_seconds = time.monotonic() - t
    stats = model._train_stats
    assert int(stats['positive_lr_optimizer_steps']) == UPDATES
    assert all(torch.isfinite(p).all() for p in model.model.parameters())
    final = out / f'model-u{UPDATES}.pt'
    loaded = ParametricUMAP.load(str(final), device='cuda')
    assert model_state_sha(loaded.model) == model_state_sha(model.model)
    del loaded, model, x
    torch.cuda.empty_cache()

    # project development queries and the 4M clean reference prefix
    net, meta = global_checkpoint(final, 'cuda')
    assert meta['dimension'] == dim and meta['width'] == 1024
    q = np.load(QUERIES[ds])
    t = time.monotonic()
    zq = forward_global(net, q['vectors'][:DEV])
    np.save(out / 'query.npy', zq)
    refs = np.load(HOSTS[ds], mmap_mode='r')
    assert refs.shape == (4000000, 768)
    dest = np.lib.format.open_memmap(out / 'reference.npy', mode='w+', dtype=np.float32, shape=(4000000, dim))
    for a in range(0, 4000000, 131072):
        dest[a:a + 131072] = forward_global(net, refs[a:a + 131072])
    dest.flush(); del dest
    proj_seconds = time.monotonic() - t
    summary = observed_training.clean({k: v for k, v in stats.items() if k not in ('uc_exposure', 'rank_sampling_control', 'uc_negative_rank_samples', 'uc_retired_checkpoints')})
    write(out / 'fit.json', dict(status='complete', cell=name, dataset=ds, dimension=dim, seed=seed, width=1024, updates=UPDATES,
                                 recipe=recipe, constructor=kwargs, rank_policy=policy, control_recipe_diff=dict(constructor=diff_c, recipe=diff_r, policy=diff_p),
                                 input_sha256=input_sha, model=dict(**bind(final), bytes=final.stat().st_size), coordinates=dict(query=str(out / 'query.npy'), reference=str(out / 'reference.npy')),
                                 load_seconds=load_seconds, fit_seconds=fit_seconds, projection_seconds=proj_seconds, elapsed_seconds=time.monotonic() - started,
                                 peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                                 training_stats={k: v for k, v in summary.items() if len(json.dumps(v)) < 400}))
    for p in out.glob('ckpt-step*.pt'):
        p.unlink()
    (out / 'exposure-not-retained.txt').write_text('Exposure arrays omitted; see the seed-42 control for the same-recipe exposure summary.\n')
    source.close()
    lease.release()
    print('complete', name, f'{fit_seconds:.0f}s fit')


if __name__ == '__main__':
    run(*sys.argv[1:])
