"""Qualify explicit negative locality/strength controls without map scoring."""
import importlib.util
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked
from monet_scale_fits import check
from monet_pinned_core import fuzzy_graph, continue_layout
from monet_full_context_core import continue_core
from monet_fit_canary import VENDOR
from umap import layouts

OUT = H/'monet-scale-optimizer-canary-v1'


def run():
    started = time.monotonic(); plan = read(H/'monet-scale-optimizer-canary-intent-v1.json'); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    for name, digest in read(VENDOR/'manifest.json').items(): checked(VENDOR/name, digest)
    spec = importlib.util.spec_from_file_location('prior_pinned_core', H/'code-v38/monet_pinned_core.py')
    prior = importlib.util.module_from_spec(spec); spec.loader.exec_module(prior)
    records = []
    for d in [2, 3]:
        key = f'{d}d-w00'; folder = OUT/key; folder.mkdir()
        parent = H/'monet-parent-fits-v1'/key; graph_root = H/'monet-local-graphs-v1'/key
        pr = read(parent/'complete.json'); gr = read(graph_root/'complete.json')
        for root, record in [(parent, pr), (graph_root, gr)]:
            for name, digest in record['files'].items(): checked(root/name, digest)
        initial = np.load(parent/'parent100-local.f32.npy'); n = len(initial); seed = 2026101950+d
        graph, _, _ = fuzzy_graph(np.load(graph_root/'neighbors-with-self.i32.npy'), np.load(graph_root/'cosdist-with-self.f32.npy'), seed)
        old, _ = prior.continue_layout(initial, graph, 10, seed, None, check)
        current, _ = continue_layout(initial, graph, 10, seed, None, check)
        np.testing.assert_array_equal(old, current)
        local_range = int(.2*n); correction = (local_range/n)**.75; cases = []
        owner = np.load(H/f'monet-full-context-fits-v1/{key}/complete-owner.i8.npy')
        core = np.flatnonzero(owner == 0).astype(np.int32)
        for label, negative_range, scale in [('full_unit', n, 1.), ('full_corrected', n, correction),
                                              ('local_unit', local_range, 1.), ('local_corrected', local_range, correction)]:
            check(); trace = []; original = layouts.optimize_layout_euclidean_single_epoch_adam
            def traced(*args, **kwargs):
                trace.append((int(args[14]), int(kwargs['negative_selection_range']), float(kwargs['negative_sample_scale'])))
                return original(*args, **kwargs)
            layouts.optimize_layout_euclidean_single_epoch_adam = traced
            try:
                whole, wr = continue_layout(initial, graph, 10, seed, None, check,
                    negative_range=negative_range, negative_scale=scale, adaptation_samples=0)
                allcore, ar = continue_core(initial, graph, np.arange(n, dtype=np.int32), 10, seed, check,
                    negative_range=negative_range, negative_scale=scale, adaptation_samples=0)
                partial, cr = continue_core(initial, graph, core, 10, seed, check,
                    negative_range=negative_range, negative_scale=scale, adaptation_samples=0)
            finally:
                layouts.optimize_layout_euclidean_single_epoch_adam = original
            np.testing.assert_array_equal(whole, allcore)
            assert len(trace) == 30
            assert all(row == (i % 10, negative_range, scale) for i, row in enumerate(trace))
            assert cr['context_outside_core_fixed_exactly'] and not np.array_equal(partial, initial[core])
            np.save(folder/f'{label}-whole.f32.npy', whole); np.save(folder/f'{label}-partial-core.f32.npy', partial)
            cases.append({'case': label, 'negative_range': negative_range, 'negative_scale': scale,
                          'allcore_matches_whole_bitexact': True, 'constant_parameters_all30epochs': True,
                          'partial_core_moves_outside_fixed_every_epoch': True, 'whole': wr, 'allcore': ar, 'partial': cr})
        result = {'status': 'complete', 'utc': now(), 'dimension': d, 'rows': n, 'old_default_bitexact': True,
                  'parent_receipt_sha256': sha(parent/'complete.json'), 'graph_receipt_sha256': sha(graph_root/'complete.json'),
                  'cases': cases, 'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'candidate_quality_computed': False}
        write(folder/'complete.json', result); records.append(result)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'dimensions': records, 'qualification_passed': True,
          'scope': 'Bothdimensions actual48Krawparent inputs. Newdefaultwrapperbitexactold;explicit2x2negative locality/strength controls matchallcoreandwhole,partialcorecontextfixed,traceeveryepoch. No1Mscalabilityorqualityclaim.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
