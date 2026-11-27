"""Registered nine-block density inference on the fixed exposed 2048 families."""
from pathlib import Path
import copy
import hashlib
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_p1_profiles_v1 import unbundle
from . import p1_uncertainty_v2 as uncertainty
from experiments.benchmark_20261019.truth import array_sha256


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    start = time.monotonic()
    guard = threadpool_limits(1)
    samples = {}
    try:
        science = read(checked(spec['scientific']))
        result = read(spec['profiles_result'])['result']
        source = read(spec['source_result'])['result']
        expected = science['uncertainty']['draw_stream']
        for key, field in [('ids', 'query_ids'), ('families', 'families')]:
            v = np.load(checked(source['query'][key]), allow_pickle=False).astype(np.int64)
            if len(v) != 2048 or array_sha256(v) != expected['panel_identities']['clean'][field]:
                raise ValueError('Frozen density panel identity differs')
        profiles = {}
        points = {}
        for name, record in result['profiles'].items():
            if record.get('alias_of') is not None:
                continue
            p = unbundle(record['profile'])
            profiles[name] = {k: p[k] for k in ('coverage', 'recall', 'eligible_reference_count')}
            points[name] = uncertainty.profile_statistics(profiles[name])[0]
            samples[name] = np.lib.format.open_memmap(out/'retained'/(name+'-statistics.npy'), mode='w+', dtype=np.float64, shape=(65536, 16))
        if len(profiles) != 6:
            raise ValueError('Six unique profiles required')
        rng = np.random.Generator(np.random.PCG64(27310031))
        initial = copy.deepcopy(rng.bit_generator.state)
        digest = hashlib.sha256(b'P1-replicate-major-i64le-512-1536-512-v1\0')
        for first in range(0, 65536, 256):
            counts = np.empty((256, 2048), np.int32)
            for row in range(256):
                for part, size in enumerate((512, 1536, 512)):
                    draw = rng.integers(0, size, size=size, dtype=np.int64)
                    digest.update(draw.astype('<i8', copy=False).tobytes())
                    if part < 2:
                        offset = 0 if part == 0 else 512
                        counts[row, offset:offset+size] = np.bincount(draw, minlength=size)
            for name, profile in profiles.items():
                samples[name][first:first+256] = uncertainty.profile_statistics(profile, counts)
            if (first+256) % 8192 == 0:
                write(out/'progress.json', dict(completed_resamples=first+256, elapsed_seconds=time.monotonic()-start))
        if digest.hexdigest() != expected['draws_sha256'] or initial != expected['initial_state'] or rng.bit_generator.state != expected['final_state']:
            raise ValueError('Registered shared P1 draw stream changed')
        for value in samples.values():
            value.flush()
        blocks = {}
        gates = {}
        for contrast in science['contrasts']:
            ident = contrast['id']
            if contrast['kind'] == 'paired_absolute':
                a, b = contrast['candidate'], contrast['control']
                point = uncertainty.absolute_statistics(points[a][None, :], points[b][None, :])[0]
                replicates = uncertainty.absolute_statistics(samples[a], samples[b])
            else:
                names = [term['profile'] for term in contrast['coefficient_terms']]
                # Freeze the explicit difference-of-differences operation order.
                a, b, c, d = names
                point = (points[a][1:13]-points[b][1:13])-(points[c][1:13]-points[d][1:13])
                replicates = (samples[a][:, 1:13]-samples[b][:, 1:13])-(samples[c][:, 1:13]-samples[d][:, 1:13])
            destination = out/'retained'/(ident+'-replicates.npy')
            np.save(destination, replicates, allow_pickle=False)
            record = uncertainty.simultaneous_interval(point, replicates, block_count=9)
            record.update(endpoints_named=contrast['endpoints'], contrast=contrast, replicates=bind(destination))
            blocks[ident] = record
            if record['status'] != 'computed':
                gates[ident] = dict(status='unresolved', reason=record.get('reason'))
                continue
            lo, hi = record['lower'], record['upper']
            if contrast['useful_conditioning_gate']:
                parts = dict(B15_point_min=point[2] >= .005, B15_lower_positive=lo[2] > 0,
                             B250_retention=lo[3] >= -.005, B2000_retention=lo[4] >= -.005)
                gates[ident] = dict(status='passed' if all(parts.values()) else 'not_met', parts={k: bool(v) for k, v in parts.items()},
                    interpretation='Failure of a retention guard does not demonstrate harm or reject a family.',
                    broad_budget_evidence={name: ('supported_material_harm' if hi[j] < -.005 else 'supported_signed_decrease' if hi[j] < 0 else 'harm_direction_unresolved') for name, j in [('B250', 3), ('B2000', 4)]})
            elif contrast['kind'] == 'difference_of_paired_differences':
                gates[ident] = dict(primary_direction={name: ('supported_increase' if lo[j] > 0 else 'supported_decrease' if hi[j] < 0 else 'unresolved') for j, name in enumerate(('B15', 'B250'))},
                    interpretation='No useful-effect margin or automatic promotion gate was registered for interactions.')
        if len(blocks) != 9 or sum(v['endpoints'] for v in blocks.values()) != 143:
            raise ValueError('Complete fixed nine-block 143-endpoint family required')
        write(out/'result.json', dict(status='complete', result=dict(scientific=spec['scientific'], profiles=bind(spec['profiles_result']),
            draws=dict(generator='NumPy PCG64', seed=27310031, generated_replicates=65536, initial_state=initial, final_state=rng.bit_generator.state,
                draws_sha256=digest.hexdigest(), exact_registered_stream=True, fitted_data_read_or_scored=False),
            blocks=blocks, decisions=gates,
            profile_statistics={name: dict(point=points[name].tolist(), replicates=bind(out/'retained'/(name+'-statistics.npy'))) for name in profiles},
            scope='Conditional on fixed fits/support/seed and exposed 2048 families; approximate simultaneous 97.5% density-family inference. Cohorts/tails remain descriptive. No relative-family alpha transfer, no confirmation or independent-fit replication.'), elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(), scientific_rejection=False, elapsed_seconds=time.monotonic()-start))
        raise
    finally:
        for value in samples.values():
            value.flush()
            value._mmap.close()


if __name__ == '__main__':
    main(sys.argv[1])
