"""Actual pinned UMAP-kernel witnesses for the coordinate-free event counter."""
from .common import *
from . import compute_exposure_core as core
import ast
import copy
import inspect
import numpy as np
import numba

QUAL = ROOT/'reports/compute-exposure-qualification-v2.json'


def instrument():
    import umap.layouts as layouts
    original = layouts.optimize_layout_euclidean_single_epoch_adam
    tree = ast.parse(inspect.getsource(original.py_func))
    function = tree.body[0]
    assert isinstance(function, ast.FunctionDef)
    function.name = 'counted_large_adam_epoch'
    function.args.args.insert(0, ast.arg(arg='event_counts'))
    # Preserve every original argument type as well as numerical options.
    # The extra counter is the only change to the compiled signature.
    assert len(function.decorator_list) == 1
    decorator = function.decorator_list[0]
    assert isinstance(decorator, ast.Call)
    assert len(decorator.args) == 1 and isinstance(decorator.args[0], ast.Constant)
    signature = decorator.args[0].value
    assert signature.startswith('void(')
    decorator.args[0] = ast.Constant(signature.replace('void(', 'void(i8[:, ::1], ', 1))
    positive = negative = 0
    class AddCounters(ast.NodeTransformer):
        def visit_If(self, node):
            nonlocal positive
            self.generic_visit(node)
            if ast.unparse(node.test) == 'epoch_of_next_sample[raw_index] <= n':
                node.body.insert(0, ast.parse('event_counts[raw_index, 0] += 1').body[0])
                positive += 1
            return node

        def visit_Assign(self, node):
            nonlocal negative
            if any(isinstance(x, ast.Name) and x.id == 'n_neg_samples' for x in node.targets):
                negative += 1
                return [node, ast.parse('event_counts[raw_index, 1] += max(n_neg_samples, 0)').body[0]]
            return node
    tree = AddCounters().visit(tree)
    assert positive == negative == 1
    ast.fix_missing_locations(tree)
    environment = dict(original.py_func.__globals__)
    exec(compile(tree, '<counted-pinned-large-adam>', 'exec'), environment)
    counted = environment[function.name]
    return original, counted, hashlib.sha256(ast.dump(tree).encode()).hexdigest()


def run():
    import umap
    import umap.layouts as layouts
    import umap.umap_ as implementation
    from scipy.sparse import csr_matrix
    from experiments.benchmark_20261019.methods import umap_source_identity
    numba.set_num_threads(4)
    original, counted, instrumented_digest = instrument()
    rng = np.random.default_rng(2026102508)
    # Large-kernel path (>1024 rows), sparse enough to keep witnesses cheap.
    n = 1056
    rows = np.repeat(np.arange(n), 3)
    cols = np.column_stack([(np.arange(n)+d) % n for d in (1, 7, 29)]).ravel()
    choices = np.array([1., .5, .25, .1, .01, .005, np.nextafter(np.float32(.005), np.float32(1)), .004], np.float32)
    weights = rng.choice(choices, len(rows))
    graph = csr_matrix((weights, (rows, cols)), shape=(n, n))
    fixtures = []
    for rate, dimension in [(5, 2), (60, 2), (5, 3), (60, 3)]:
        initial = rng.normal(size=(n, dimension)).astype(np.float32)
        arguments = dict(data=None, graph=graph.copy(), n_components=dimension,
            initial_alpha=1., a=1.9328, b=.7905, gamma=1., negative_sample_rate=rate,
            n_epochs=200, init=initial.copy(), random_state=np.random.RandomState(42),
            metric='cosine', metric_kwds={}, densmap=False, densmap_kwds={}, output_dens=False,
            euclidean_output=True, parallel=False, verbose=False, compatibility_layout=False,
            optimizer='adam', negative_selection_range=384, negative_sample_scale=None,
            exclude_graph_neighbors=False, negative_sample_scale_adaptation_samples=128)
        reference = implementation.simplicial_set_embedding(**copy.deepcopy(arguments))[0]
        state = {}
        def witness(*args, **kwargs):
            bound = inspect.signature(original.py_func).bind(*args, **kwargs)
            bound.apply_defaults()
            values = bound.arguments
            if not state:
                state['counts'] = np.zeros((len(values['epochs_per_sample']), 2), np.int64)
                state['intervals'] = values['epochs_per_sample'].copy()
                state['neg_intervals'] = values['epochs_per_negative_sample'].copy()
                state['epochs'] = []
                state['indices'] = values['csr_indices'].copy()
                state['indptr'] = values['csr_indptr'].copy()
            state['epochs'].append(values['n'])
            counted(state['counts'], **values)
            state['final_positive'] = values['epoch_of_next_sample'].copy()
            state['final_negative'] = values['epoch_of_next_negative_sample'].copy()
        layouts.optimize_layout_euclidean_single_epoch_adam = witness
        try:
            received = implementation.simplicial_set_embedding(**copy.deepcopy(arguments))[0]
        finally:
            layouts.optimize_layout_euclidean_single_epoch_adam = original
        np.testing.assert_array_equal(received, reference)
        assert state['epochs'] == list(range(200))
        events, positive, negative = core.scheduled_events(state['intervals'], state['neg_intervals'], 200)
        np.testing.assert_array_equal(events, state['counts'])
        np.testing.assert_array_equal(positive, state['final_positive'])
        np.testing.assert_array_equal(negative, state['final_negative'])
        retained = graph.copy()
        retained.data[retained.data < retained.data.max()/200.] = 0
        retained.eliminate_zeros()
        np.testing.assert_array_equal(state['indices'], retained.indices)
        np.testing.assert_array_equal(state['indptr'], retained.indptr)
        unique, multiplicity = np.unique(retained.data, return_counts=True)
        totals = core.count(unique, multiplicity, 200, rate)
        assert totals['positive_edge_activations'] == int(state['counts'][:, 0].sum())
        assert totals['negative_candidate_attempts'] == int(state['counts'][:, 1].sum())
        fixtures.append(dict(rate=rate, dimension=dimension, rows=n, totals=totals,
            instrumented_and_original_coordinates_bitwise=True, all_event_counts_exact=True,
            terminal_clocks_bitwise=True, pruning_and_csr_order_exact=True))
    # Independent analytic boundaries: first activation at epoch1, no epoch200.
    for rate in [5, 60]:
        intervals = np.array([1., 2., 199., 200., np.nextafter(200., 0.)])
        ev, _, _ = core.scheduled_events(intervals, intervals/rate*1.5, 200)
        np.testing.assert_array_equal(ev[:, 0], [199, 99, 1, 0, 0])
    package = Path(implementation.__file__).parent
    immutable(QUAL, dict(status='passed', core=bind(core.__file__), source=bind(Path(__file__)),
        package_python_sources={str(p): sha(p) for p in sorted(package.rglob('*.py'))},
        umap_identity=umap_source_identity(), instrumented_ast_sha256=instrumented_digest,
        fixtures=fixtures, boundary_epoch_analytic_oracles=True,
        distinction='Scheduled positive edge activations and candidate negative attempts, not nonzero forces, gradient FLOPs, coordinate updates, or cross-method equivalent work. No fitted map or retrieval outcome was read.',
        previous_attempt=bind(ROOT/'jobs/compute-exposure-qualification-v1/receipt.json'),
        previous_attempt_scope='Qualification-only failure: removing the compiled argument signature did not preserve the kernel trajectory. No research fit was counted or modified. This version preserves every compiled argument type.',
        completed_utc=now()))
    print('Compute-exposure qualification passed', len(fixtures), flush=True)


if __name__ == '__main__': run()
