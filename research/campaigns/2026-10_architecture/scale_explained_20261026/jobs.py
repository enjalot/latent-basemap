"""Explicit bounded jobs; dependency failures never count as completion."""
from .common import *
import subprocess


def spec(name, module, args, *, threads=4, memory=8, seconds=3600,
         gpu=False, disk=1, fit=False, outputs=(), python=PYTHON):
    return dict(id=name, argv=[python, '-m', module, *map(str, args)],
                threads=threads, memory_gib=memory, seconds=seconds,
                gpu=gpu, disk_gib=disk, is_fit=fit,
                expected_outputs=list(map(str, outputs)))


def enqueue(value, dependencies=()):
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
