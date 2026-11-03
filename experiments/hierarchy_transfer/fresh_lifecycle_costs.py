"""Resolve frozen lifecycle evidence and count query dependencies exactly once.

No cost is invented for a missing measurement. Recorded call sums retain their
original scope; they are not relabeled as isolated end-to-end runtime.
"""
import csv
import math
from pathlib import Path
from common import read

COMPONENTS = {'fitting', 'source_and_graph', 'reference_projection', 'payload',
              'preprocessing', 'query_placement'}
RUNTIME_METRICS = {'query_placement_seconds', 'query_scoring_seconds'}


def number(value):
    if value is None or value == '': return None
    assert not isinstance(value, bool)
    value = float(value)
    assert math.isfinite(value) and value >= 0
    return value


def dependency_labels(recipes, candidate, operation='placement'):
    assert operation in ['placement', 'scoring']
    available = {r['label']: r for r in recipes}
    assert len(available) == len(recipes) and candidate in available
    contexts = {(r['name'], r['dimension']) for r in recipes}; assert len(contexts) == 1
    name, d = next(iter(contexts)); prefix = f'{name}-{d}d/'
    active, done, result = set(), set(), []
    def visit(label):
        assert label not in active, 'Cyclic query dependency'
        if label in done: return
        assert label in available, 'Missing query dependency'
        active.add(label); r = available[label]
        if r.get('composition') and operation == 'placement':
            c = r['composition']
            for field in ['parent_recipe_key', 'local_recipe_key']:
                assert c[field].startswith(prefix), 'Cross-case dependency'
                visit(c[field][len(prefix):])
        elif r['kind'] == 'fine_parent_policy':
            for parent in dict.fromkeys(r['policy'].values()):
                if parent != 'exclusive_fine': visit(parent)
        else: assert r['kind'] in ['static', 'retained_incumbent']
        active.remove(label); done.add(label); result.append(label)
    visit(candidate); return result


def resolve_metric(reader, spec):
    assert spec['unit'] and spec['scope']
    kind = spec['kind']
    if kind == 'unknown':
        assert spec['reason']; return None
    descriptor = spec['artifact']; reader.bind(descriptor['path'], descriptor['sha256'])
    path = Path(descriptor['path'])
    if kind == 'csv_cell':
        assert spec['where']
        with path.open() as f:
            parser = csv.DictReader(f)
            assert spec['column'] in parser.fieldnames and set(spec['where']) <= set(parser.fieldnames)
            matches = [r for r in parser if all(r[k] == str(v) for k,v in spec['where'].items())]
        assert len(matches) == 1, 'Cost row must be unique'
        return number(matches[0][spec['column']])
    assert kind == 'json_number'
    value = read(path)
    assert spec['keys']
    for key in spec['keys']: value = value[key]
    return number(value)


def resolve(reader, specification, recipes, label, placement_receipts, scoring_receipts):
    assert set(specification['components']) == COMPONENTS
    assert specification['scope'] and specification['metrics']
    assert not (set(specification['metrics']) & RUNTIME_METRICS), 'Query costs come from actual dependency receipts'
    for component, descriptor in specification['components'].items():
        assert descriptor['scope']
        if component == 'query_placement':
            assert descriptor['runtime'] == 'unique_main_evaluation_dependencies'
        else:
            assert descriptor['artifacts'], 'Each lifecycle component requires its bound evidence'
            for artifact in descriptor['artifacts']: reader.bind(artifact['path'], artifact['sha256'])
            assert descriptor.get('measured_metrics') or descriptor.get('unmeasured_reason')
            assert set(descriptor.get('measured_metrics', [])) <= set(specification['metrics'])
    metrics = {k: resolve_metric(reader, spec) for k,spec in specification['metrics'].items()}
    dependencies = dependency_labels(recipes, label)
    scoring_dependencies = dependency_labels(recipes, label, operation='scoring')
    assert set(dependencies) <= set(placement_receipts) and set(scoring_dependencies) <= set(scoring_receipts)
    contributions = []
    for dep in dependencies:
        placement = number(placement_receipts[dep]['placement_seconds'])
        contributions.append({'label':dep,'placement_seconds':placement})
    score_contributions = [{'label':dep,'score_seconds':number(scoring_receipts[dep]['score_seconds'])}
                           for dep in scoring_dependencies]
    for metric, values in [
            ('query_placement_seconds',[r['placement_seconds'] for r in contributions]),
            ('query_scoring_seconds',[r['score_seconds'] for r in score_contributions])]:
        metrics[metric] = None if any(v is None for v in values) else math.fsum(values)
    unknown_metrics = [k for k,v in metrics.items() if v is None]
    unknown_components = {k:d['unmeasured_reason'] for k,d in specification['components'].items() if d.get('unmeasured_reason')}
    return {'metrics':metrics,'query_dependencies_counted_once':dependencies,'query_contributions':contributions,
        'scoring_dependencies_counted_once':scoring_dependencies,'scoring_contributions':score_contributions,
        'unknown_metrics':unknown_metrics,'unmeasured_components':unknown_components,
        'metric_units':{**{k:v['unit'] for k,v in specification['metrics'].items()},
                        'query_placement_seconds':'seconds for the current query batch',
                        'query_scoring_seconds':'seconds for the current query batch'},
        'scope':specification['scope'],
        'limits':'Query timings include the complete dependency closure once, even for composites and reused wide coordinates. Shared preparation and unmeasured phases remain explicit. Recorded fit/projection call sums are not isolated end-to-end time; coordinate payload excludes other data unless its bound source explicitly includes them.'}
