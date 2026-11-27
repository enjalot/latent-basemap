"""Resolve historical relative array paths through already reviewed hashes."""
from .common import *
from . import recall_budget_audit as original
from .queue_phase_v11 import injected
from .stage_benchmarks import job
import numpy as np
import sys


QUAL = ROOT/'reports/recall-budget-legacy-adapter-qualification-v2.json'
REG = ROOT/'registrations/recall-budget-legacy-adapter-v2.json'
CANCEL = ROOT/'registrations/recall-budget-legacy-cancellations-v1.json'


def validation(input_record):
    evidence = input_record['admission_evidence']
    assert bind(evidence['path']) == evidence
    inventory = read(evidence['path'])
    matches = [r for r in inventory['scores'] if r['summary'] == input_record['score']]
    assert len(matches) == 1
    b = matches[0]['validation']; assert bind(b['path']) == b
    value = read(b['path'])
    assert value['status'] == 'passed' and value['score'] == input_record['score']
    assert value['all_six_budget_arithmetic_replayed'] and not value['protected_roles_opened']
    return b, value


def normalize(path, score, reviewed):
    result = dict(score, arrays=dict(score['arrays']))
    assert reviewed['score'] == bind(path)
    for key in original.KEYS:
        value = score['arrays'][key]
        if isinstance(value, str):
            location = Path(path).parent/value
            assert location.resolve().is_relative_to(Path(path).parent.resolve())
            binding = reviewed['arrays'][key]
            assert Path(binding['path']).resolve() == location.resolve()
            assert bind(location) == binding
            result['arrays'][key] = binding
        else:
            assert value == reviewed['arrays'][key] and bind(value['path']) == value
    assert {k: v for k, v in result.items() if k != 'arrays'} == {k: v for k, v in score.items() if k != 'arrays'}
    return result


def qualify():
    original.validate(); witnesses = []
    for row in read(CANCEL)['rows']:
        rp = row['input_registration']; assert bind(rp['path']) == rp
        r = read(rp['path']); p = Path(r['input']['score']['path'])
        b, v = validation(r['input']); score = read(p); normalized = normalize(p, score, v)
        arrays = {key: np.load(normalized['arrays'][key]['path']) for key in original.KEYS}
        np.testing.assert_allclose(original.core.recall_at(arrays, arrays['requested_budget']),
            arrays['recall'], rtol=0, atol=2e-15)
        for key in original.KEYS:
            np.testing.assert_array_equal(arrays[key], np.load(p.parent/score['arrays'][key]))
        witnesses.append(dict(input_registration=rp, reviewed_validation=b,
            relative_and_bound_array_loads_bitwise=True, original_six_budgets_replayed=True))
    assert injected(original.run).__code__ is original.run.__code__
    immutable(QUAL, dict(status='passed', source=bind(Path(__file__)), original=bind(original.__file__),
        core_qualification=bind(original.QUAL), cancellations=bind(CANCEL), witnesses=witnesses,
        original_run_code_object_preserved=True, inverse_numerical_core_unchanged=True,
        no_new_target_budget_outcomes_read=True, completed_utc=now()))
    print('Historical inverse-budget path adapter qualified on', len(witnesses), 'reviewed inputs', flush=True)


def stage():
    q = read(QUAL)
    assert q['status'] == 'passed' and q['source'] == bind(Path(__file__))
    assert q['original'] == bind(original.__file__)
    rows = read(CANCEL)['rows']
    immutable(REG, dict(status='registered', source=bind(Path(__file__)), qualification=bind(QUAL),
        original_registration=bind(original.REG), rows=rows,
        correction='Normalize only required historical relative array filenames to the same arrays bound by the existing independent baseline validation. Preserve every source byte, original input registration, inversion function and output path. The failed original receipt remains charged and available.',
        registered_utc=now()))
    for row in rows:
        rp = Path(row['input_registration']['path']); r = read(rp)
        state = ROOT/'jobs'/row['original_job']/'state.json'
        if state.exists(): assert read(state)['status'] in ['failed', 'complete']
        assert not Path(r['output']).exists()
        job(row['original_job']+'-legacy-v2', [PYTHON, '-m', MODULE+'.recall_budget_legacy_v2', 'run', rp],
            seconds=120, threads=1, memory=2, disk=.002, outputs=[r['output']],
            dependencies=[rp, REG, QUAL, r['input']['score']['path']], priority=95)
    print('Qualified historical inputs restaged:', len(rows), flush=True)


def run(path):
    q = read(QUAL); reg = read(REG)
    assert q['source'] == reg['source'] == bind(Path(__file__)) and reg['qualification'] == bind(QUAL)
    assert q['original'] == bind(original.__file__)
    rp = Path(path); assert bind(rp) in [r['input_registration'] for r in reg['rows']]
    r = read(rp); score_path = Path(r['input']['score']['path']); vb, reviewed = validation(r['input'])
    def adapted_read(p):
        value = read(p)
        return normalize(score_path, value, reviewed) if Path(p) == score_path else value
    def publish(p, value):
        assert Path(p) == Path(r['output'])
        immutable(p, dict(value, metadata_adapter=bind(REG), metadata_adapter_qualification=bind(QUAL),
            reviewed_array_bindings=vb, numerical_inversion_unchanged=True))
    function = injected(original.run, read=adapted_read, immutable=publish)
    assert function.__code__ is original.run.__code__
    function(str(rp))


if __name__ == '__main__':
    {'qualify': qualify, 'stage': stage, 'run': run}[sys.argv[1]](*sys.argv[2:])
