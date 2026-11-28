"""Bounded A2 initial-gradient measurement at fixed lower backward scales.

The original high-scale audit remains authoritative evidence of overflow.
No optimizer update, new trained arm, changed forward or scientific gate.
"""
from pathlib import Path
import gc
import math
import resource
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def audit(trial, loss_scale, np, torch):
    from torch.nn import functional as F
    from .p4_components_v1 import radial_probability
    from .owner_m3_fast_cost_v9 import tensor_digest
    captured = {}
    original_features = trial.model.common.features
    original_gates = trial.model.common.gates

    def features(*args, **kwargs):
        value = original_features(*args, **kwargs)
        captured['forcing'], captured['query'], captured['bypass'] = value
        return value

    def gates(*args, **kwargs):
        value = original_gates(*args, **kwargs)
        captured['gates'] = value
        return value

    def decoder_input(module, args):
        captured['decoder_input'] = args[0]

    def norm(values):
        if any(value is None for value in values):
            return None
        if not all(bool(torch.isfinite(value).all()) for value in values):
            return None
        return math.sqrt(sum(float(value.double().square().sum()) for value in values))

    initial_state = tensor_digest(trial.model.state_dict())
    trial.model.common.features = features
    trial.model.common.gates = gates
    hook = trial.model.common.decoder[0].register_forward_pre_hook(decoder_input)
    parameters = list(trial.model.named_parameters())
    records, event_digests = [], []
    try:
        iter(trial.sampler)
        for pack in range(8):
            x, inverse, count, labels = next(trial.sampler)
            event_digests.append(tensor_digest(dict(
                left=trial.sampler._last_all_src, right=trial.sampler._last_all_dst,
                inverse=inverse, labels=labels, count=count)))
            with trial.components.batch_checks():
                coordinates = trial.model(x, trunk_amp=True)
                watched = [captured[k] for k in ('forcing', 'query', 'gates', 'decoder_input')]
                for scale in (0., .5, 1., 2.):
                    left, right = coordinates[inverse[:count]]*scale, coordinates[inverse[count:]]*scale
                    positive = labels.bool()
                    loss, detail = trial.components.objective(left, right, positive)
                    gradients = torch.autograd.grad(loss*loss_scale,
                        [p for _, p in parameters]+watched, retain_graph=scale != 2., allow_unused=True)
                    gradients = [None if value is None else value/loss_scale for value in gradients]
                    groups = {}
                    nonfinite = {}
                    for (name, _), gradient in zip(parameters, gradients):
                        group = '.'.join(name.split('.')[:2]) if name.startswith('common.') else 'mixer'
                        groups.setdefault(group, []).append(gradient)
                        nonfinite[name] = None if gradient is None else int((~torch.isfinite(gradient)).sum())
                    with torch.no_grad():
                        probability, _ = radial_probability(left, right, length=1.)
                        raw = F.binary_cross_entropy(probability, labels.float(), reduction='none')
                        clipped = torch.where(positive, raw, 4*torch.tanh(raw/4))
                        distance = torch.linalg.vector_norm(left-right, dim=1)
                        fog = (~positive) & (distance >= .1*detail['radius']) & (distance <= .4*detail['radius'])
                        weights = torch.where(positive, torch.ones_like(raw), torch.full_like(raw, .5**.75))+fog.float()
                        denominator = weights.sum()
                        terms = dict(positive=float(clipped[positive].sum()/denominator),
                            base_negative=float((clipped[~positive]*(.5**.75)).sum()/denominator),
                            fog_extra=float(clipped[fog].sum()/denominator))
                    force, slot = gradients[-4], gradients[-1]
                    records.append(dict(pack=pack, coordinate_multiplier=scale,
                        unique_rows=len(x), pairs=count, loss=float(loss), radius=float(detail['radius']),
                        fog_count=int(detail['fog_negative_count']), terms=terms,
                        parameter_gradient_norm=norm(gradients[:len(parameters)]),
                        group_gradient_norms={k: norm(v) for k, v in groups.items()},
                        forcing_slot_gradient_norms=None if force is None else
                            [norm([force[:len(x), j]]) for j in range(32)],
                        final_slot_decoder_gradient_norms=None if slot is None else
                            [norm([slot[:len(x), j*16:(j+1)*16]]) for j in range(32)],
                        finite_parameter_gradients=all(value == 0 for value in nonfinite.values()),
                        parameter_nonfinite_counts=nonfinite))
                    del gradients, groups, force, slot, gradient
            del coordinates, watched, x
            captured.clear()
    finally:
        hook.remove()
        trial.model.common.features, trial.model.common.gates = original_features, original_gates
    final_state = tensor_digest(trial.model.state_dict())
    if final_state != initial_state or trial.accepted or trial.attempted or trial.optimizer.state:
        raise AssertionError('Diagnostic changed initial weights or optimizer state')
    return dict(records=records, event_digests=event_digests, optimizer_updates=0,
        loss_scale=loss_scale, initial_model_sha256=initial_state, final_model_sha256=final_state,
        scope='Original first8 rank0 event packs and initial weights; unchanged AMP forward and objective. '
              'Only backward loss scaling changes, followed by matching unscale. No parameter updates. '
              'Finite norms do not establish exact gradients or geometry; cross-scale differences remain visible.')


def run(spec, out, np, torch):
    from .owner_m3_fast_cost_v9 import Trial
    from basemap.pumap.parametric_umap.datasets.edge_list_dataset import DeviceEdgeSampler
    from .p1_pipeline_v1 import clamp_known_import_effects
    thread_guard, import_thread_changes = clamp_known_import_effects()
    source = read(checked(spec['source_result']))['result']['datasets']
    original = read(checked(spec['original_audit']))['result']['records']
    registration = read(checked(spec['diagnostic_registration']))
    if registration['backward_loss_scales'] != [1024., 256.]:
        raise ValueError('Fixed diagnostic roster differs')
    results = {}
    for dataset in ('openalex', 'monet'):
        old = read(checked(original[dataset+'-A2']['initial_audit']))
        variants = []
        for loss_scale in registration['backward_loss_scales']:
            started = time.monotonic()
            trial = Trial(source[dataset], 'A2', dataset, np, torch)
            trial.rank()
            observed = audit(trial, loss_scale, np, torch)
            torch.cuda.synchronize()
            elapsed = time.monotonic()-started
            unchanged = ('pack', 'coordinate_multiplier', 'unique_rows', 'pairs', 'loss', 'radius', 'fog_count', 'terms')
            if len(old['records']) != len(observed['records']):
                raise AssertionError('Original eight-pack/four-multiplier roster differs')
            for expected, actual in zip(old['records'], observed['records']):
                if any(expected[key] != actual[key] for key in unchanged):
                    raise AssertionError('Backward-only diagnostic changed an original forward observation')
            observed['original_forward_records_exact'] = True
            path = out/'retained'/f'{dataset}-A2-loss-scale-{int(loss_scale)}.json'
            write(path, observed)
            variants.append(dict(audit=bind(path), seconds=elapsed, observations=observed,
                finite_records=sum(row['finite_parameter_gradients'] for row in observed['records'])))
            del trial
            gc.collect()
            torch.cuda.empty_cache()
            write(out/'progress.json', dict(dataset=dataset, loss_scale=loss_scale, completed=list(results)))
        first, second = [item['observations'] for item in variants]
        if (first['event_digests'] != second['event_digests'] or
                first['initial_model_sha256'] != second['initial_model_sha256']):
            raise AssertionError('Compared scales used different events or initial weights')
        comparisons = []
        for a, b in zip(first['records'], second['records']):
            differences = {}
            for group, value in a['group_gradient_norms'].items():
                other = b['group_gradient_norms'][group]
                differences[group] = None if value is None or other is None else dict(
                    absolute=abs(value-other), relative_to_1024=None if value == 0 else abs(value-other)/value)
            comparisons.append(dict(pack=a['pack'], coordinate_multiplier=a['coordinate_multiplier'],
                                    group_norm_differences=differences))
        results[dataset] = dict(original_audit=original[dataset+'-A2']['initial_audit'],
            original_nonfinite_records=sum(not row['finite_parameter_gradients'] for row in old['records']),
            variants=[{k: v for k, v in item.items() if k != 'observations'} for item in variants],
            same_events_and_weights=True, original_forward_exact=True,
            gradient_norm_comparisons=comparisons)
        del first, second, variants, observed
    return dict(records=results, optimizer_updates=0, scientific_change=False,
        import_thread_changes=import_thread_changes,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        host_process_maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        scope='Bounded initial A2 gradient diagnostic on both registered sources. Original overflow retained. '
              'The original trained models, scaler, horizons, utility profiles and gates are unchanged.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    from .owner_m3_fast_cost_v9 import configure
    configure(out)
    started = time.monotonic()
    try:
        from .owner_p4_worker_v1 import environment
        np, torch, guard = environment(spec)
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch._dynamo.config.recompile_limit = 64
        torch._dynamo.config.fail_on_recompile_limit_hit = True
        result = run(spec, out, np, torch)
        write(out/'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
            scientific_rejection=False, elapsed_seconds=time.monotonic()-started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
