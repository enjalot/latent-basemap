"""Canonical singleton coordinates for every eligible M2 R3 core/auxiliary view."""
from pathlib import Path
import resource
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


class SpillGraph:
    def __init__(self, model, sigma, torch, batch=64):
        self.torch, self.batch = torch, batch
        self.h = torch.zeros((batch, 16), device='cuda:0')
        self.yhat = torch.zeros((batch, 2), device='cuda:0')
        self.root = torch.zeros((batch, 2), device='cuda:0')
        self.view = torch.zeros(batch, dtype=torch.int64, device='cuda:0')
        self.out = torch.empty((batch, 2), device='cuda:0')
        self.sigma = torch.tensor(sigma, dtype=torch.float32, device='cuda:0')

        def body():
            for row in range(batch):
                owner = self.view[row:row+1]
                point = model(self.h[row:row+1], self.yhat[row:row+1],
                              self.root[row:row+1], owner.clamp_min(0), self.sigma)
                self.out[row:row+1].copy_(torch.where((owner >= 0)[:, None], point,
                                                     self.root[row:row+1]))

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.no_grad():
            for _ in range(3):
                body()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(self.graph):
            body()
        torch.cuda.synchronize()

    def __call__(self, h, yhat, root, view, np):
        count = len(h)
        if not 0 < count <= self.batch:
            raise ValueError('Canonical singleton block must be in 1..64')
        for buffer, value in ((self.h, h), (self.yhat, yhat), (self.root, root), (self.view, view)):
            buffer.zero_()
            buffer[:count].copy_(self.torch.as_tensor(np.ascontiguousarray(value), device='cuda:0'))
        self.graph.replay()
        result = self.out[:count].cpu().numpy().copy()
        if not np.isfinite(result).all():
            raise FloatingPointError('Nonfinite canonical spill coordinate')
        return result


def run(spec, out, np, torch):
    from .m2_spill_components_v1 import Head
    prepared = read(spec['preparation_result'])['result']
    fit = read(spec['fit_result'])['result']
    pilot = spec['operation'] == 'projection-cost'
    if prepared['scientific'] != spec['scientific'] or fit['preparation'] != bind(spec['preparation_result']):
        raise ValueError('Scientific or preparation identity differs')
    if pilot != fit['pilot']:
        raise ValueError('Pilot and production artifacts cannot be substituted')
    if not pilot and fit['successful_updates_each'] != spec['successful_updates']:
        raise ValueError('All three complete selected horizons required')

    def array(b):
        return np.load(checked(b), allow_pickle=False)

    endpoints = [None] if pilot else ([16384, 65536] if spec['successful_updates'] == 65536 else [16384])
    roles = ['train'] if pilot else ['train', 'reference', 'query', 'calibration']
    coordinates, times, parity, model_bindings = {}, {}, {}, {}
    for endpoint in endpoints:
        for arm in ('B', 'T', 'O'):
            name = arm if pilot else f'{arm}-u{endpoint}'
            begun = time.monotonic()
            saved = torch.load(checked(fit['exports'][name]), map_location='cpu', weights_only=False)
            if saved['arm'] != arm or saved['scientific'] != spec['scientific']:
                raise ValueError('Saved head identity differs')
            model = Head()
            model.load_state_dict(saved['model'])
            model = model.to('cuda:0').eval().requires_grad_(False)
            graph = SpillGraph(model, prepared['statistics']['sigma'], torch)
            coordinates[name], parity[name] = {}, {}
            times[name] = {'load_capture_seconds': time.monotonic()-begun}
            slots = 1 if arm == 'B' else 2
            for role in roles:
                values = {key: array(prepared['normalized'][role][key]) for key in ('h', 'yhat', 'root')}
                core = array(prepared['routes'][role]['core']).astype(np.int64)
                views = [core]
                if arm != 'B':
                    auxiliary = array(prepared['routes'][role]['auxiliary_TON'])[:, ('T', 'O').index(arm)]
                    views.append(auxiliary.astype(np.int64))
                count = min(4096, len(core)) if pilot else len(core)
                path = out/'retained'/f'{name}-{role}.npy'
                placed = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=(count, slots, 2))
                begun = time.monotonic()
                for slot, view in enumerate(views):
                    for first in range(0, count, 64):
                        last = min(first+64, count)
                        placed[first:last, slot] = graph(*(values[key][first:last] for key in ('h', 'yhat', 'root')),
                                                        view[first:last], np)
                torch.cuda.synchronize()
                elapsed = time.monotonic()-begun
                times[name][role] = dict(rows=count, slots=slots, seconds=elapsed,
                                         seconds_per_slot=elapsed/(count*slots))
                with torch.no_grad():
                    for slot, view in enumerate(views):
                        for row in range(32):
                            expected = values['root'][row]
                            if view[row] >= 0:
                                expected = model(*(torch.as_tensor(values[key][row:row+1], device='cuda:0')
                                                   for key in ('h', 'yhat', 'root')),
                                                 torch.tensor([int(view[row])], device='cuda:0'), graph.sigma).cpu().numpy()[0]
                            if not np.array_equal(expected.view(np.uint32), placed[row, slot].view(np.uint32)):
                                raise AssertionError(f'Canonical singleton mismatch: {name}/{role}/{slot}/{row}')
                        index = np.array([0, 7, 0, 15, 31])
                        actual = graph(*(values[key][index] for key in ('h', 'yhat', 'root')), view[index], np)
                        if not np.array_equal(actual.view(np.uint32), placed[index, slot].view(np.uint32)):
                            raise AssertionError('Mixed/repeated insertion differs')
                placed.flush()
                placed._mmap.close()
                coordinates[name][role] = bind(path)
                parity[name][role] = dict(eager_singleton_bits=True, mixed_duplicate_bits=True,
                                         missing_auxiliary_is_ineligible_root_placeholder=True)
                write(out/'progress.json', dict(completed=coordinates, times=times))
            model_bindings[name] = fit['exports'][name]
            del model, graph
            torch.cuda.empty_cache()
    forecast = None
    if pilot:
        rate = max(times[name]['train']['seconds_per_slot'] for name in times)
        fixed = sum(times[name]['load_capture_seconds'] for name in times)
        forecast = dict(full65536=2*fixed+1.25*rate*2005120*10,
                        short16384=fixed+1.25*rate*2005120*5,
                        measured_worst_seconds_per_slot=rate, headroom=1.25,
                        scope='Four roles total2,005,120 rows; B1/T2/O2 slots, both saved endpoints for full; missing auxiliary slots still costed.')
    return dict(scientific=spec['scientific'], preparation=bind(spec['preparation_result']), fit=bind(spec['fit_result']),
                pilot=pilot, coordinates=coordinates, models=model_bindings, times=times, parity=parity,
                forecast=forecast, resources=dict(host_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                    CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(), CUDA_peak_reserved_bytes=torch.cuda.max_memory_reserved()),
                scope='One canonical singleton program per point and requested eligible view, grouped only by CUDA graph launch. Core and auxiliary coordinates use their own view tokens; a spilled reference is scored in the selected query view. Invalid slots are placeholders and never candidates. All saved production endpoints exported without quality selection.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    started = time.monotonic()
    try:
        np, torch, guard = environment(spec)
        torch.cuda.reset_peak_memory_stats()
        result = run(spec, out, np, torch)
        write(out/'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
                                     scientific_rejection=False, elapsed_seconds=time.monotonic()-started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
