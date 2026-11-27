"""Bounded unchanged-candidate replay diagnosis; never a pass waiver or a fit."""
from pathlib import Path
import copy
import itertools
import json
import resource
import sys
import time
import traceback
from .durable_common import bind, checked, read, write
from .owner_m3_fast_cost_v6 import Trial, configure, compile_counts, tensor_digest


def main(spec_path):
    spec = read(spec_path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    configure(out)
    started = time.monotonic()
    try:
        from .owner_p4_worker_v1 import environment
        from .p4_training_v5 import atomic_torch_save
        from .numpy_checkpoint_v1 import stream_arrays
        np, torch, guard = environment(spec)
        torch.use_deterministic_algorithms(True, warn_only=False)
        request = read(checked(spec['prior_request']))
        original = read(checked(spec['prior_record']))
        source = read(spec['source_result'])['result']['datasets'][request['dataset']]
        trial = Trial(source, request['arm'], request['dataset'], np, torch)
        state64 = torch.load(checked(request['checkpoint']), map_location='cpu', weights_only=False)
        trial.restore(state64)
        restored = trial.state()
        restored_fields = {k: tensor_digest(v) for k, v in restored.items()}
        input_fields = {k: tensor_digest(v) for k, v in state64.items()}
        restore_differences = [k for k in input_fields if input_fields[k] != restored_fields[k]]
        del restored
        actual = trial.canonical(trial.resident[:4096])[:32].cpu().numpy()
        expected = np.load(checked(request['coordinates']), allow_pickle=False)
        after_serving = trial.state()
        serving_fields = {k: tensor_digest(v) for k, v in after_serving.items()}
        serving_mutations = [k for k in serving_fields if serving_fields[k] != restored_fields[k]]
        del after_serving
        traces = []
        compile_before = compile_counts()
        while trial.accepted < 72:
            traces.append(trial.step())
        state72 = trial.state()
        digest = tensor_digest(state72)
        expected_traces = original['same_process_replay']['trials']
        diffs = []
        for i in range(max(len(traces), len(expected_traces))):
            actual_trace = traces[i] if i < len(traces) else {}
            expected_trace = expected_traces[i] if i < len(expected_traces) else {}
            changes = {k: dict(expected=expected_trace.get(k), actual=actual_trace.get(k))
                       for k in sorted(set(actual_trace) | set(expected_trace))
                       if k != 'seconds' and actual_trace.get(k) != expected_trace.get(k)}
            if changes:
                diffs.append(dict(index=i, changes=changes))
        rng_keys = ['torch_rng', 'cuda_rng', 'numpy_rng', 'python_rng']
        rng_mutations = [k for k in rng_keys if tensor_digest(state64[k]) != tensor_digest(state72[k])]
        # Counterfactual hashes diagnose incidental global RNG effects only; they do
        # not alter the executed trajectory or count as a successful replay.
        matched_global_rng_substitutions = []
        for n in range(1, len(rng_mutations)+1):
            for keys in itertools.combinations(rng_mutations, n):
                view = dict(state72)
                for key in keys:
                    view[key] = state64[key]
                if tensor_digest(view) == request['expected72']:
                    matched_global_rng_substitutions.append(list(keys))
        atomic_torch_save(out/'scratch/actual-state72.pt', stream_arrays(state72))
        detail = dict(status='diagnostic-complete', scope='Unchanged A2 candidate64-to72. No waived gate or production admission.',
            canonical32_exact=bool(np.array_equal(actual, expected)), restore_field_differences=restore_differences,
            serving_field_mutations=serving_mutations, original_full_state72_sha256=request['expected72'],
            actual_full_state72_sha256=digest, full_state_exact=digest == request['expected72'],
            source_state64_fields=input_fields, restored_state64_fields=restored_fields,
            after_serving_state64_fields=serving_fields, state72_fields={k: tensor_digest(v) for k, v in state72.items()},
            actual_model72_tensors={k: tensor_digest(v) for k, v in state72['model'].items()},
            actual_optimizer72_entries={str(k): tensor_digest(v) for k,v in state72['optimizer']['state'].items()},
            first_trace_difference=diffs[0] if diffs else None, all_trace_differences=diffs,
            actual_traces=traces, expected_traces=expected_traces,
            global_rng_mutations_since64=rng_mutations,
            matched_global_rng_substitutions=matched_global_rng_substitutions,
            actual_state72=bind(out/'scratch/actual-state72.pt'), compile_before=compile_before,
            compile_after=compile_counts(), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            host_process_maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            elapsed_seconds=time.monotonic()-started)
        write(out/'retained/diagnostic.json', detail)
        write(out/'result.json', dict(status='complete', result=detail, production_authorized=False))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
            scientific_rejection=False, elapsed_seconds=time.monotonic()-started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
