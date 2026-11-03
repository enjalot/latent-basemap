"""Bound annotation/caption corrections; preserve all reported statistics."""
from .common import *
from .jobs import enqueue
from .scheduler import alive
from . import report_bundle as parent
import ast
import copy
import difflib
import sys
import time


REG = ROOT/'registrations/report-presentation-v2.json'
PREVIEW = ROOT/'delivery/evidence-preview-v5'
COST = ROOT/'reports/construction-cost-inventory-v2.json'


def build():
    tree = ast.parse(Path(parent.__file__).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'factorial_figure')
    original = ast.unparse(node)
    other = 'values[(4000000 if support == 2000000 else 2000000, x)][b] * 100'
    edits = [
        ('xytext=(0, 7 if i else -14)',
         f'xytext=(0, 9 if (v > {other} or (v == {other} and i == 0)) else -17), color=COLORS[i]'),
        ('The original relative rank window and epoch refresh policy vary with support.',
         'The absolute rank window and number of epoch-based refreshes vary with support; the window fraction is fixed at 25%.')]
    revised = original
    for before, after in edits:
        assert revised.count(before) == 1, before
        revised = revised.replace(before, after)
    namespace = dict(parent.__dict__)
    exec(compile(ast.parse(revised), __file__+':presentation-adapter', 'exec'), namespace)
    return namespace['factorial_figure'], dict(parent=bind(parent.__file__), source=bind(__file__),
        original_function_sha256=hashlib.sha256(original.encode()).hexdigest(),
        revised_function_sha256=hashlib.sha256(revised.encode()).hexdigest(),
        exact_replacements=[dict(before=before, after=after) for before, after in edits],
        diff=''.join(difflib.unified_diff(original.splitlines(True), revised.splitlines(True),
            fromfile='original-factorial-figure', tofile='annotation-and-caption-correction')))


def preview():
    assert not PREVIEW.exists()
    assert read(parent.REG)['source'] == bind(parent.__file__)
    draw, adaptation = build()
    report = ROOT/'reports/support-update-factorial-v1.json'
    value = read(report); assert value['status'] == 'complete'
    parent.style()
    figure = draw(value, PREVIEW)
    previous = ROOT/'delivery/evidence-preview-v4/manifest.json'
    retained = ROOT/'code/objects'/read(previous)['source']['sha256']
    assert sha(retained) == read(previous)['source']['sha256']
    immutable(PREVIEW/'manifest.json', dict(status='complete', source=bind(__file__),
        original_renderer=bind(parent.__file__), adaptation=adaptation, report=bind(report),
        figures=[figure], statistics_unchanged=True,
        scope='Move each label above the higher endpoint or below the lower endpoint, color it by support, and clarify absolute versus fractional window. Plot coordinates and numerical text use the original function unchanged.',
        replaces_preview=bind(previous), retained_previous_source=bind(retained), completed_utc=now()))
    print(json.dumps(dict(image=figure['png'], caption=figure['caption'])))


def register():
    _, adaptation = build()
    shown = read(PREVIEW/'manifest.json')
    assert shown['source'] == bind(__file__) and shown['adaptation'] == adaptation
    old_path = ROOT/'queue/final-evidence-bundle-v2.json'
    retired = ROOT/'queue-cancelled/final-evidence-bundle-v2.json'
    old = read(old_path); old_spec = read(checked(old['spec']))
    assert not parent.OUT.exists() and not retired.exists() and not REG.exists()
    assert not (ROOT/'jobs/final-evidence-bundle-v2/receipt.json').exists()
    assert not (ROOT/'jobs/final-evidence-bundle-v2/state.json').exists()
    assert read(COST)['status'] == 'complete'
    # Retire only during a fresh verified sleep, after the controller's file loop.
    deadline = time.monotonic()+45
    while True:
        c = read(ROOT/'controller.json'); assert alive(c)
        age = (datetime.now(timezone.utc)-datetime.fromisoformat(c['updated_utc'])).total_seconds()
        channel = Path('/proc')/str(c['pid'])/'wchan'
        if channel.exists() and channel.read_text().strip() == 'hrtimer_nanosleep' and 0 <= age < 5:
            break
        assert time.monotonic() < deadline, 'No fresh controller sleep window; queue unchanged'
        time.sleep(.1)
    old_path.rename(retired)
    immutable(REG, dict(status='registered', source=bind(__file__), parent=bind(parent.REG),
        original_renderer=bind(parent.__file__), adaptation=adaptation,
        preview=bind(PREVIEW/'manifest.json'), preview_visually_checked=True,
        retired_unexecuted_queue=bind(retired), retired_spec=old['spec'],
        corrected_construction_cost_inventory=bind(COST),
        scope='Presentation only: two exact substitutions in factorial_figure; add revision and corrected construction-cost bindings to the final manifest. Keep all data extraction, statistics, other figures, CSV exports, output paths, dependency status corrections and resource limits unchanged.',
        registered_utc=now()))
    value = copy.deepcopy(old_spec); value['id'] = 'final-evidence-bundle-v3'
    assert value['argv'][2] == MODULE+'.report_bundle'
    value['argv'][2] = MODULE+'.report_presentation'
    enqueue(value, dependencies=old['dependencies']+[{**bind(REG), 'status':'registered'}])
    print(json.dumps(dict(status='registered', job=value['id'], output=str(parent.OUT))))


def run():
    reg = read(REG); assert reg['source'] == bind(__file__)
    checked(reg['parent']); checked(reg['original_renderer'])
    checked(reg['corrected_construction_cost_inventory'])
    draw, adaptation = build(); assert adaptation == reg['adaptation']
    original_draw, original_publish = parent.factorial_figure, parent.immutable
    def publish(path, value):
        assert Path(path) == parent.OUT
        original_publish(path, dict(value, presentation_revision=bind(REG),
            presentation_source=bind(__file__),
            supplemental_inputs={'construction-cost-inventory-v2': reg['corrected_construction_cost_inventory']}))
    parent.factorial_figure, parent.immutable = draw, publish
    try:
        parent.run()
    finally:
        parent.factorial_figure, parent.immutable = original_draw, original_publish


if __name__ == '__main__':
    globals()[sys.argv[1]]()
