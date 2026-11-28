"""Read-only access to retained, hash-bound OpenAlex placement mathematics."""
import ast
import gc
import importlib
import importlib.util
import sys
from types import SimpleNamespace
import numpy as np
from common import H, C, PRIOR, guard, read, write, now, sha

LEGACY = PRIOR/'code-v120'


def checked(path, digest):
    guard()
    assert sha(path) == digest, str(path)


def legacy(name):
    manifest = read(LEGACY/'manifest.json')
    for filename, digest in manifest.items():
        checked(LEGACY/filename, digest)
    # Append: the current campaign's common/projection modules must retain priority.
    if str(LEGACY) not in sys.path:
        sys.path.append(str(LEGACY))
    module = importlib.import_module(name)
    assert str(module.__file__).startswith(str(LEGACY)+'/')
    if hasattr(module, 'check'):
        module.check = guard
    return module


def validate_dependencies():
    directories = ['priority-code-v1', 'native-local-cap-code-v1', 'native-init-tsne-code-v2',
                   'native-init-tsne-audit-code-v1', 'native-refinement-transport-math-code-v1',
                   'affine-totalcap-3d200-code-v1', 'affine-partial-tsne-code-v1',
                   'affine-bounded-code-v1', 'affine-bounded-3d200-code-v1']
    for directory in directories:
        for filename, digest in read(C/directory/'manifest.json').items():
            checked(C/directory/filename, digest)
    namespace = {'C': C, 'np': np, 'importlib': importlib}
    retained_functions(LEGACY/'openalex_evaluation.py', ['math_module', 'controls', 'csr'], namespace)
    return SimpleNamespace(**namespace)


def retained_functions(path, names, namespace):
    """Compile unchanged named function ASTs, excluding obsolete driver imports."""
    manifest = read(path.parent/'manifest.json')
    checked(path, manifest[path.name])
    tree = ast.parse(path.read_text(), filename=str(path))
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert sorted(node.name for node in selected) == sorted(names)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), namespace)


def pure_module(path, name):
    checked(path, read(path.parent/'manifest.json')[path.name])
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def conditional_math(dimension, evaluation):
    # Legacy evaluation imports a different top-level common.py. Compile only
    # its unchanged pure functions; never replace this campaign's module state.
    pc = pure_module(C/'affine-partial-tsne-code-v1/partial_core.py', 'retained_partial_math')
    cap = pure_module(C/'affine-totalcap-3d200-code-v1/totalcap.py', 'retained_totalcap_math')
    namespace = {'C': C, 'np': np, 'gc': gc, 'read': read, 'sha': sha, 'check': guard,
                 'math_module': evaluation.math_module, 'csr': evaluation.csr, 'pc': pc,
                 'totalcap': cap.totalcap, 'scalar_cap': cap.scalar_cap}
    filename = 'openalex_confirmation_incumbent.py' if dimension == 2 else 'openalex_confirmation3d_incumbent.py'
    retained_functions(LEGACY/filename, ['place'], namespace)
    return SimpleNamespace(**namespace)


def bind_files(folder, receipt='summary.json'):
    record = read(folder/receipt)
    for filename, digest in record['files'].items():
        checked(folder/filename, digest)
    return record
