"""Bounded P3 computation qualification and original-event cost measurements.

The eager reference is measured before choosing any faster implementation.
Pilots retain raw restart states, effective heads, and training coordinates.
They are not production fits or development-quality comparisons.
"""
from pathlib import Path
import gc
import json
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def qualify(spec, out, np, torch):
    from .p3_qualification_v1 import qualify as check
    from .p1_pipeline_v1 import clamp_known_import_effects
    guard, _ = clamp_known_import_effects()
    return check(torch.device('cpu'))


def cost(spec, out, np, torch):
    from torch.utils.checkpoint import checkpoint
    from . import p3_components_v1 as model
    from .philox_events_v1 import P3Events
    from .p3_qualification_v1 import check_ordered_conversions, check_field_gradient
    from .p2_training_v4 import clone_tree, finite_tensors, optimizer_finite
    from .p4_training_v5 import atomic_torch_save
    from .owner_r4_assets_v1 import save_array
    from .p1_pipeline_v1 import clamp_known_import_effects
    guard, _ = clamp_known_import_effects()
    started = time.monotonic()
    scientific = read(checked(spec['scientific']))
    choices = read(checked(spec['execution_choices']))
    source = read(checked(spec['source_result']))['result']
    if source['dataset'] != scientific['dataset'] or source['source_identity'] != scientific['source_identity']:
        raise ValueError('P3 source identity differs')
    if choices['training_precision'] != 'FP32 without AMP or TF32' or spec['tile_rows'] != 512:
        raise ValueError('Cost path differs from prospective execution choice')
    device = torch.device('cuda:0')
    torch.cuda.set_per_process_memory_fraction(22 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    native = dict(conversions=check_ordered_conversions(device), finite_backward=check_field_gradient(device))
    write(out/'retained/native-computation.json', native)
    prototypes = torch.from_numpy(np.load(checked(source['source']['prototypes']), allow_pickle=False))
    temperatures = torch.from_numpy(np.load(checked(source['source']['temperatures']), allow_pickle=False))
    learned, static = model.initial_pair(prototypes, temperatures)
    roots = dict(L=learned.to(device), S=static.to(device))
    optimizers = {arm: model.optimizer(root) for arm, root in roots.items()}
    counts = {arm: sum(p.numel() for p in root.parameters()) for arm, root in roots.items()}
    if counts != {'L': 3583658, 'S': 3605255}:
        raise ValueError('P3 parameter roster differs')
    arrays = {key: torch.from_numpy(np.load(checked(value), allow_pickle=False)).to(device)
              for key, value in source['graph_arrays'].items()}
    ordered_ids = torch.from_numpy(np.load(checked(source['roles']['ids']), allow_pickle=False)).to(device)
    events = P3Events(arrays['left'], arrays['right'], arrays['weight'], rows=1000000,
                     dataset_id={'openalex': 0, 'monet': 1}[source['dataset']], identity=source['source_identity'])
    canonical = np.load(checked(source['canonical_input']), mmap_mode='r', allow_pickle=False)
    identity = dict(scientific=spec['scientific'], execution_choices=spec['execution_choices'],
                    implementation=spec['sources'], source=spec['source_result'],
                    scope='Cost-only original full-event pilot; no production continuation or quality selection.')
    fixed = torch.from_numpy(np.array(canonical[:32], dtype=np.float32, copy=True)).to(device)
    records = []
    accepted = 0
    coordinate_records = {}

    def persist(update):
        outputs = {}
        for arm, root in roots.items():
            root.eval()
            with torch.no_grad():
                effective = root.export_effective()
                raw_output = root(fixed)[0]
                exported_output = effective(fixed)[0]
                if not torch.equal(raw_output, exported_output):
                    raise ValueError('Raw/effective P3 pilot export differs: ' + arm)
                path = out/'retained'/arm
                path.mkdir(exist_ok=True)
                atomic_torch_save(path/f'model-u{update}.pt', dict(arm=arm, successful_updates=update,
                    model=clone_tree(root.state_dict()), effective=clone_tree(effective.state_dict()), identity=identity))
                outputs[arm] = dict(model=bind(path/f'model-u{update}.pt'),
                    coordinates=save_array(path/f'training32-state-u{update}.npy', exported_output.cpu().numpy()),
                    raw_effective_parity=True)
            root.train()
        atomic_torch_save(out/'retained'/f'paired-checkpoint-u{update}.pt', dict(successful_updates=update,
            models={arm: clone_tree(root.state_dict()) for arm, root in roots.items()},
            optimizers={arm: clone_tree(opt.state_dict()) for arm, opt in optimizers.items()},
            torch_cpu_rng=torch.get_rng_state().clone(), torch_cuda_rng=torch.cuda.get_rng_state().cpu(),
            event_witnesses=[r['event_sha256'] for r in records], identity=identity))
        return outputs

    try:
        coordinate_records = persist(0)
        write(out/'retained/initialization.json', dict(parameters=counts, exports=coordinate_records,
            choices=spec['execution_choices'], source=spec['source_result']))
        setup_seconds = time.monotonic()-started
        for update in range(2):
            # An unfinished pair supplies no full-pair estimate. The last
            # complete restart remains on disk if the external bound fires.
            if time.monotonic()-started > spec['seconds']-45:
                break
            before = time.monotonic()
            pack = events.events(update)
            unique, inverse = torch.unique(torch.cat((pack.left, pack.right)), sorted=True, return_inverse=True)
            left, right = inverse[:16384], inverse[16384:]
            indices = unique.cpu().numpy()
            x = torch.from_numpy(np.array(canonical[indices], dtype=np.float32, order='C', copy=True)).to(device)
            record = dict(update=update, unique_forward_rows=len(indices), original_events=16384,
                          event_sha256=pack.digest(ordered_ids), arm_seconds={}, losses={})
            write(out/'progress.json', dict(successful_paired_updates=accepted, stage='full_pair', record=record))
            for arm, root in roots.items():
                arm_start = time.monotonic()
                optimizer = optimizers[arm]
                optimizer.zero_grad(set_to_none=True)
                for group in optimizer.param_groups:
                    group['lr'] = model.learning_rate(update)
                chunks = []
                for first in range(0, len(x), spec['tile_rows']):
                    def forward(block, network=root):
                        return network(block)[0]
                    chunks.append(checkpoint(forward, x[first:first+spec['tile_rows']],
                                             use_reentrant=False, preserve_rng_state=True))
                states = torch.cat(chunks)
                loss = model.pair_loss(states, left, right, pack.targets)
                loss.backward()
                finite_tensors([p.grad for p in root.parameters()], 'P3 pilot gradients')
                optimizer.step()
                finite_tensors(list(root.parameters()), 'P3 pilot parameters')
                optimizer_finite(optimizer)
                torch.cuda.synchronize()
                record['losses'][arm] = float(loss.detach())
                record['arm_seconds'][arm] = time.monotonic()-arm_start
                write(out/'progress.json', dict(successful_paired_updates=accepted, stage='full_pair', record=record))
                del chunks, states, loss
            record['complete_pair_seconds'] = time.monotonic()-before
            records.append(record)
            accepted += 1
            coordinate_records = persist(accepted)
            write(out/'progress.json', dict(successful_paired_updates=accepted, records=records))
            del pack, unique, inverse, left, right, indices, x
            gc.collect()
        return dict(dataset=source['dataset'], successful_paired_updates=accepted, required_pilot_pairs=2,
            records=records, setup_seconds=setup_seconds, exports=coordinate_records,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            projected_variable_seconds_for_this_dataset=(1.25*163840*sum(v['complete_pair_seconds'] for v in records)/len(records)) if records else None,
            scope='Implementation compute cost only. Both complete163840 fits and second dataset still required; no scientific rejection or production admission.')
    finally:
        canonical._mmap.close()


def main(path):
    from .owner_p4_worker_v1 import environment
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    begun = time.monotonic()
    try:
        np, torch, guard = environment(spec)
        result = globals()[spec['operation']](spec, out, np, torch)
        write(out/'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic()-begun))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
            elapsed_seconds=time.monotonic()-begun, scientific_rejection=False))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
