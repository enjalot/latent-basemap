"""Per-fit compute exposure: scheduled UMAP events and realized neural updates."""
from .common import *
from . import compute_exposure_core as core
from .qualify_compute_exposure_v2 import QUAL
from .benchmark_cost_scaling import measured
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
import numpy as np
import sys
import time

REG = ROOT/'registrations/benchmark-compute-exposure-v1.json'
BASE = ROOT/'reports/benchmark-compute-exposure'
UMAP_PYTHON = '/data/latent-basemap/umap06dev-env/bin/python'


def stage():
    q = read(QUAL)
    assert q['status'] == 'passed' and q['core'] == bind(core.__file__)
    forecast = ROOT/'registrations/benchmark-fit-cost-forecast-v1.json'
    conditions = []
    for c in read(forecast)['records']:
        fits = [dict(rows=h['training_rows'], fit=h['fit']['path'], review=h['review']['path'],
                     historical_fit=h['fit'], historical_review=h['review']) for h in c['historical']]
        fits.append(dict(rows=4000000, fit=c['target_fit'], review=c['target_review']))
        for item in fits:
            key = f"{c['dataset']}-{item['rows']}-{c['method']}"
            conditions.append(dict(index=len(conditions), key=key, dataset=c['dataset'], method=c['method'],
                output=str(BASE/(key+'.json')), **item))
    assert len(conditions) == 76 and len({c['fit'] for c in conditions}) == 76
    immutable(REG, dict(status='registered', qualification=bind(QUAL), core=bind(core.__file__),
        source=bind(Path(__file__)), accepted_fit_roster=bind(forecast), conditions=conditions,
        umap_scope='Pinned large-map Adam,200epochs,noncompatibility interval multiplier1.5; replay event clocks from the reviewed saved pruned fuzzy graph. Positive activations and attempted negative candidates are counted even when their force is zero. No inference about executed nonzero forces or coordinate updates.',
        neural_scope='Successful positive-learning-rate optimizer updates and their actual positive-pair count from the independently reviewed receipt. Configured batch size and positive rows per update retained. AMP skipped attempts and nonzero gradient work are unavailable in this receipt and are not invented.',
        comparison='Keep families separate. Per-point event exposure, within-method ratios and fit-time-per-event are descriptive. Total UMAP fit time includes spectral initialization; it is not a kernel throughput measurement. No common cross-method compute unit, equal-compute quality claim, new performance forecast or protected outcome access.',
        audit_resources=dict(max_seconds_per_fit=600, threads=4, memory_gib=8,
            graph_reads_only=True, new_coordinate_or_graph_artifacts=False), registered_utc=now()))
    for c in conditions:
        identifier = 'compute-exposure-'+c['key']+'-v1'
        job(identifier, [UMAP_PYTHON, '-m', MODULE+'.compute_exposure', 'run', c['index']],
            seconds=600, threads=4, memory=8, disk=.003, outputs=[c['output']],
            dependencies=[REG, QUAL, c['fit'], c['review']], priority=94)
        validate(read(ROOT/'specs'/(identifier+'.job.json')), read(ROOT/'campaign.json'))
    print('Compute-exposure audit registered', len(conditions), 'fits', flush=True)


def run(index):
    import numba
    from scipy.sparse import load_npz
    from experiments.benchmark_20261019.methods import umap_source_identity
    started = time.monotonic()
    numba.set_num_threads(4)
    reg = read(REG); q = read(QUAL)
    assert reg['source'] == bind(Path(__file__)) and reg['core'] == bind(core.__file__)
    assert reg['qualification'] == bind(QUAL) and q['core'] == reg['core']
    for path, digest in q['package_python_sources'].items():
        assert sha(path) == digest
    c = reg['conditions'][int(index)]
    if 'historical_fit' in c:
        assert bind(c['fit']) == c['historical_fit'] and bind(c['review']) == c['historical_review']
    audit = measured(c['fit'], c['review'])
    assert audit['training_rows'] == c['rows']
    fit = read(c['fit']); review = read(c['review'])
    if c['method'].startswith('U'):
        assert fit['umap_source_identity'] == q['umap_identity'] == umap_source_identity()
        assert review['effective_epochs'] == 200
        parameters = fit['parameters']
        assert parameters['negative_sample_rate'] == (60 if c['method'] == 'U2-n60' else 5)
        binding = fit['fit_state']
        assert sha(binding['path']) == binding['sha256']
        graph = load_npz(binding['path'])
        assert graph.format == 'csr' and graph.shape == (c['rows'], c['rows'])
        assert graph.nnz == binding['nnz'] == review['fuzzy_directed_edges']
        assert graph.data.dtype == np.float32 and graph.has_sorted_indices
        assert np.isfinite(graph.data).all() and (graph.data > 0).all()
        threshold = graph.data.max()/200.
        assert (graph.data >= threshold).all()
        weight_sum = float(graph.data.sum(dtype=np.float64))
        unique, counts = np.unique(graph.data, return_counts=True)
        exposure = core.count(unique, counts, 200, parameters['negative_sample_rate'])
        exposure.update(kind='umap_scheduled_edge_events', epochs=200,
            configured_negative_rate=parameters['negative_sample_rate'], negative_interval_multiplier=1.5,
            graph=bind(binding['path']), graph_weight_sum=weight_sum,
            nominal_directed_edge_epochs=200*graph.nnz,
            positive_activations_per_training_point=exposure['positive_edge_activations']/c['rows'],
            negative_attempts_per_training_point=exposure['negative_candidate_attempts']/c['rows'],
            positive_activation_fraction_of_nominal_edge_epochs=exposure['positive_edge_activations']/(200*graph.nnz),
            fit_seconds_per_million_scheduled_positives=1e6*audit['reported_fit_seconds']/exposure['positive_edge_activations'],
            nonzero_positive_forces=None, nonzero_negative_forces=None, coordinate_updates=None,
            trajectory_dependent_counts_unavailable=True)
    else:
        recipe = fit['binding']['recipe']; updates = fit['realized_positive_lr_updates']
        assert updates == fit['target_updates'] == recipe['horizon_updates']
        positive = fit['actual_positive_pairs']
        assert positive == updates*recipe['runtime_positive_rows_per_update']
        exposure = dict(kind='neural_successful_optimizer_updates', successful_positive_lr_updates=updates,
            positive_pairs=positive, positive_pairs_per_training_point=positive/c['rows'],
            positive_rows_per_update=recipe['runtime_positive_rows_per_update'],
            configured_batch_size=recipe['kwargs']['batch_size'],
            fuzzy_directed_edges=fit['binding']['edge_count'],
            fit_seconds_per_successful_update=audit['reported_fit_seconds']/updates,
            amp_skipped_attempts=None, nonzero_gradient_work=None,
            unavailable_note='Neither count is stored in the accepted fit receipt. No log-based imputation here.')
    immutable(c['output'], dict(status='complete', condition=c, registration=bind(REG), qualification=bind(QUAL),
        fit=bind(c['fit']), review=bind(c['review']), measured_cost=audit, exposure=exposure,
        source=bind(Path(__file__)), core=bind(core.__file__), protected_roles_opened=False,
        elapsed_seconds=time.monotonic()-started, completed_utc=now()))
    print('Compute exposure complete', c['key'], time.monotonic()-started, flush=True)


if __name__ == '__main__': {'stage': stage, 'run': run}[sys.argv[1]](*sys.argv[2:])
