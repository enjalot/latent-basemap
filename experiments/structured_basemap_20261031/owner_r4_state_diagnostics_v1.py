"""R4 full-support spectra and saved event exposure; no fitting or new gates."""
from pathlib import Path
import gc
import sys
import time
import traceback
from .durable_common import checked, read, write


def spectrum(binding, np):
    values = np.load(checked(binding), mmap_mode='r', allow_pickle=False)
    n, dimension = values.shape
    if n != 1000000 or dimension not in (2, 32):
        raise ValueError('Original full million-row 2D/32D code required')
    mean = np.zeros(dimension, np.float64)
    for start in range(0, n, 8192):
        mean += values[start:start + 8192].sum(axis=0, dtype=np.float64)
    mean /= n
    gram = np.zeros((dimension, dimension), np.float64)
    for start in range(0, n, 8192):
        centered = values[start:start + 8192].astype(np.float64) - mean
        gram += centered.T @ centered
    eigenvalues = np.linalg.eigvalsh(gram / n)[::-1]
    nonnegative = np.maximum(eigenvalues, 0)
    total = float(nonnegative.sum())
    probability = nonnegative / total if total else np.zeros_like(nonnegative)
    positive = probability > 0
    result = dict(input=binding, rows=n, dimensions=dimension, mean=mean.tolist(),
        covariance_eigenvalues=eigenvalues.tolist(), covariance_normalization='Centered X.T X / n; two passes, FP64 accumulation.',
        singular_values_of_centered_code=np.sqrt(nonnegative * n).tolist(), variance_fraction=probability.tolist(),
        participation_ratio=float(total * total / np.square(nonnegative).sum()) if total else None,
        entropy_effective_rank=float(np.exp(-np.sum(probability[positive] * np.log(probability[positive])))) if total else None,
        numerical_rank_relative_1e_12=int((nonnegative > nonnegative[0] * 1e-12).sum()) if total else 0,
        scope='Descriptive training-support code spectrum; fixed diagnostic numerical threshold is not a scientific gate or intrinsic/universal dimension estimate.')
    values._mmap.close()
    return result


def exposure(binding, completed, graph_binding, graph, families, np, torch):
    saved = torch.load(checked(binding), map_location='cpu', weights_only=False)
    stream = saved['stream']
    if (saved['successful_updates'] != 81920 or stream['successful_updates'] != 81920
            or saved['accepted_tape_sha256'] != completed['fit']['accepted_tape_sha256']
            or stream['hash_chain'] != completed['fit']['event_hash_chain']
            or stream['identity']['positive_graph'] != graph_binding
            or stream['identity']['families'] != graph['arrays']['families']):
        raise ValueError('Saved full event stream does not join the original completed fit')
    weights = np.load(checked(graph['arrays']['original_weights']), mmap_mode='r', allow_pickle=False)
    counts = stream['edge_counts'].numpy()
    if counts.shape != weights.shape or np.any(counts < 0):
        raise ValueError('Complete nonnegative edge exposure counters required')
    total_mass = visited_mass = 0.
    distinct_edges = 0
    for start in range(0, len(weights), 262144):
        w = weights[start:start + 262144].astype(np.float64)
        visited = counts[start:start + 262144] > 0
        total_mass += float(w.sum())
        visited_mass += float(w[visited].sum())
        distinct_edges += int(visited.sum())
    weights._mmap.close()
    population_families = len(np.unique(families))
    counters = {}
    union = np.zeros(len(families), bool)
    for key in ('anchor_counts', 'source_positive_counts', 'uniform_row_counts',
                'negative_anchor_counts', 'negative_endpoint_counts', 'empty_negative_anchor_counts'):
        count = stream[key].numpy()
        if count.shape != families.shape or np.any(count < 0):
            raise ValueError('Original source-row exposure counter shape required: ' + key)
        visited = count > 0
        if key != 'empty_negative_anchor_counts':
            union |= visited
        counters[key] = dict(total_incidences=int(count.sum()), visited_rows=int(visited.sum()),
            visited_families=int(len(np.unique(families[visited]))),
            count_quantiles={str(p): float(np.quantile(count, p, method='higher')) for p in (0, .5, .95, .99, 1)})
    result = dict(checkpoint=binding, graph=graph_binding, successful_updates=81920,
        event_tape_sha256=saved['accepted_tape_sha256'], event_hash_chain=stream['hash_chain'],
        population_rows=len(families), population_families=population_families, counters=counters,
        any_gradient_event_visited_rows=int(union.sum()), any_gradient_event_visited_families=int(len(np.unique(families[union]))),
        directed_edges=len(counts), directed_edges_visited=distinct_edges, positive_draws=int(counts.sum(dtype=np.int64)),
        total_original_graph_weight=total_mass, visited_original_graph_weight=visited_mass,
        visited_original_graph_weight_fraction=visited_mass / total_mass,
        negative_attempts=int(stream['negative_attempts']), empty_negative_events=int(stream['empty_negative_events']),
        scope='Shared accepted events for the two paired arms at full horizon. Original directed graph weight mass, not the uniform-anchor sampler probability mass. Family counts use existing full training source closure. Visitation does not establish convergence or useful geometry.')
    del saved, stream, counts
    gc.collect()
    return result


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    (out / 'scratch').mkdir(exist_ok=True)
    started = time.monotonic()
    try:
        from .owner_r4_worker_v2 import environment
        np, torch, guard = environment(False)
        cached = read(spec['source_cache_result'])['result']
        code = read(spec['code_result'])['result']
        router = read(spec['router_result'])['result']
        if code['graph'] != router['graph']:
            raise ValueError('Original shared source graph required')
        graph = read(checked(code['graph']))
        families = np.load(checked(graph['arrays']['families']), allow_pickle=False)
        source_families = np.load(checked(cached['roles']['train_A_1000000']['families']), allow_pickle=False)
        if not np.array_equal(families, source_families):
            raise ValueError('Code/router/cache source order differs')
        spectra = {}
        for d in (2, 32):
            for u in (40960, 81920):
                name = f'learned{d}-u{u}'
                spectra[name] = spectrum(cached['coordinates']['train_A_1000000'][name], np)
                write(out / 'progress.json', dict(spectra=list(spectra)))
        event_exposure = {}
        for stage, completed in [('code', code), ('router', router)]:
            event_exposure[stage] = exposure(spec['checkpoints'][stage], completed, code['graph'], graph, families, np, torch)
        write(out / 'result.json', dict(status='complete', result=dict(spectra=spectra, exposure=event_exposure,
            scientific=spec['scientific'], scope='Additive original spectrum/weighted-edge/router-family observations from frozen full-support coordinates and accepted checkpoint counters. No refit, gate or quality-based state selection.'), elapsed_seconds=time.monotonic() - started))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
              scientific_rejection=False, elapsed_seconds=time.monotonic() - started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
