"""Explicit bounded jobs; dependency failures never count as completion."""
from .common import *
import subprocess


def spec(name, module, args, *, threads=4, memory=8, seconds=3600,
         gpu=False, disk=1, fit=False, outputs=(), python=PYTHON,
         card, experiment, registration, sources, category='screen_initial'):
    return dict(id=name, argv=[python, '-m', module, *map(str, args)],
                threads=threads, memory_gib=memory, seconds=seconds,
                gpu=gpu, disk_gib=disk, is_fit=fit,
                expected_outputs=list(map(str, outputs)),card=card,
                experiment_id=experiment,budget_category=category,
                registration=bind(registration),source_bindings=[bind(p) for p in sources])


def enqueue(value, dependencies=()):
    from .scheduler import validate
    validate(value, read(ROOT/'campaign.json'))
    if any(not isinstance(d,dict) or not isinstance(d.get('path'),str) for d in dependencies):
        raise TypeError('Queue dependencies require artifact-path dictionaries, with optional status/sha256.')
    path = ROOT / 'specs' / (value['id'] + '.job.json')
    immutable(path, value)
    immutable(ROOT / 'queue' / (value['id'] + '.json'),
              dict(spec=bind(path), dependencies=list(dependencies)))
    return path


def start_controller():
    from .scheduler import alive
    state = ROOT / 'controller.json'
    if state.exists() and alive(read(state)):
        return read(state)
    with (ROOT / 'controller.log').open('ab', buffering=0) as log:
        child = subprocess.Popen([PYTHON, '-m', MODULE + '.queue'], cwd=REPO,
                                 stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
    return {'pid': child.pid, 'status': 'starting'}
