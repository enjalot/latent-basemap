"""One fixed control: original direct FP32 recurrence versus the same FP64 oracle."""
from pathlib import Path
import sys, time, traceback
from .durable_common import read, checked, bind, write


def diagnose(spec, out, np, torch):
    from . import p3_algebraic_v2 as fast
    from .philox_events_v1 import P3Events
    from .p3_same_input_diagnostics_v1 import direct_path, errors
    from .owner_r4_assets_v1 import save_array
    source = read(checked(spec['source_result']))['result']
    def array(b): return np.load(checked(b), allow_pickle=False)
    proto = torch.from_numpy(array(source['source']['prototypes']))
    temps = torch.from_numpy(array(source['source']['temperatures']))
    model = fast.initial_pair(proto, temps)[0].cuda()
    edges = {k: torch.from_numpy(array(b)).cuda() for k, b in source['graph_arrays'].items()}
    stream = P3Events(edges['left'], edges['right'], edges['weight'], rows=1000000,
        dataset_id={'openalex': 0, 'monet': 1}[source['dataset']], identity=source['source_identity'])
    pack = stream.events(0)
    unique = torch.unique(torch.cat((pack.left, pack.right)), sorted=True)
    positions = unique.cpu().numpy()
    canonical = np.load(checked(source['canonical_input']), mmap_mode='r', allow_pickle=False)
    x = torch.as_tensor(np.array(canonical[positions], copy=True), device='cuda:0')
    canonical._mmap.close()
    cached = np.load(checked(spec['source_cache']), mmap_mode='r', allow_pickle=False)
    distances = torch.as_tensor(np.array(cached[positions], copy=True), device='cuda:0')
    cached._mmap.close()
    with torch.no_grad(), fast.batch_checks():
        _, d = model(x, distances=distances)
    selected = torch.div(torch.arange(16, device=x.device)*(len(x)-1), 15, rounding_mode='floor')
    values = [d['warm'][selected], d['locations'], d['delta'][selected], *[v[selected] for v in d['weights']], d['steps']]
    names = ['warm35', 'locations', 'delta', 'weights16', 'weights64', 'weights128', 'eta6']
    inputs = {name: save_array(out/'retained'/(name+'.npy'), value.cpu().numpy()) for name, value in zip(names, values)}
    records = {}
    for label in ('hidden', 'display'):
        incoming = torch.zeros((16, 35), device=x.device, dtype=torch.float64)
        if label == 'hidden': incoming[:, :32] = torch.where(torch.arange(32, device=x.device)%2 == 0, 1., -1.)/32
        else: incoming[:, 32:] = torch.tensor([1., -1., 1.], device=x.device, dtype=torch.float64)/3
        gradients = {}
        for mode in ('direct64_original_incoming', 'direct64_rounded_incoming', 'direct32', 'algebraic32'):
            dtype = torch.float32 if mode.endswith('32') else torch.float64
            leaves = [v.to(dtype).clone().requires_grad_() for v in values]
            with fast.batch_checks():
                if mode == 'algebraic32': y = fast.field_path(*leaves[:3], leaves[3:6], leaves[6])[0]
                else: y = direct_path(*leaves[:3], leaves[3:6], leaves[6])[0]
                cotangent = incoming.float().double() if mode == 'direct64_rounded_incoming' else incoming.to(dtype)
                g = torch.autograd.grad((y*cotangent).sum(), leaves)
            gradients[mode] = [v.detach() for v in g]
        record = {}
        for comparison, mode, reference in [
            ('direct32_vs_original64', 'direct32', 'direct64_original_incoming'),
            ('algebraic32_vs_original64', 'algebraic32', 'direct64_original_incoming'),
            ('direct32_vs_matched_incoming64', 'direct32', 'direct64_rounded_incoming'),
            ('algebraic32_vs_matched_incoming64', 'algebraic32', 'direct64_rounded_incoming')]:
            checks = {}
            for index, name in enumerate(names):
                a = gradients[mode][index]
                b = gradients[reference][index].float()
                if 3 <= index <= 5:
                    a = a-a.mean(1, keepdim=True)
                    b = b-b.mean(1, keepdim=True)
                checks[name] = errors(a, b)
            record[comparison] = checks
        records[label] = record
    return dict(dataset=source['dataset'], event_index=0, retained_captured_inputs=inputs, comparisons=records,
        scope='One predeclared direct-FP32 control and literal-cotangent representation diagnostic on the already fixed sixteen rows. Original v3 failed comparisons remain unchanged. No candidate optimization, tolerance change, production authority or family rejection.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec = read(path); out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True); (out/'scratch').mkdir(exist_ok=True)
    started = time.monotonic()
    try:
        np, torch, guard = environment(spec)
        result = diagnose(spec, out, np, torch)
        write(out/'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(), scientific_rejection=False, elapsed_seconds=time.monotonic()-started)); raise


if __name__ == '__main__': main(sys.argv[1])
