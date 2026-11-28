"""Review changing workspace files against retained execution dependency snapshots."""
from .common import *
import ast
import hashlib
import importlib.util
import sys
from functools import lru_cache


def module_for(path):
    parts = path.removesuffix('.py').split('/')
    return '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)


@lru_cache(None)
def syntax(digest):
    path = ROOT/'code/objects'/digest
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == digest
    return ast.parse(data, filename=digest)


@lru_cache(None)
def direct_imports(digest, package):
    refs, unknown = [], []
    for node in ast.walk(syntax(digest)):
        if isinstance(node, ast.Import):
            refs.extend(name.name for name in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ''
            if node.level:
                base = importlib.util.resolve_name('.'*node.level+base, package)
            refs.append(base)
            refs.extend(base+'.'+name.name for name in node.names if name.name != '*')
        elif isinstance(node, ast.Call):
            fn = node.func
            importer = isinstance(fn, ast.Name) and fn.id == '__import__'
            importer |= isinstance(fn, ast.Attribute) and fn.attr in ('import_module', 'run_module', 'run_path')
            if importer:
                arg = node.args[0] if node.args else None
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    refs.append(arg.value)
                else:
                    unknown.append(dict(line=node.lineno, expression=ast.unparse(node)))
    return tuple(refs), tuple(unknown)


def dependencies(entry, snapshot):
    files = snapshot['files']
    modules = {module_for(path): path for path in files}
    queue, visited, dynamic = [entry], set(), []
    def add(module):
        if module in modules:
            queue.append(module)
        parts = module.split('.')
        for i in range(1, len(parts)):
            parent = '.'.join(parts[:i])
            if parent in modules and modules[parent].endswith('/__init__.py'):
                queue.append(parent)
    while queue:
        module = queue.pop()
        if module in visited or module not in modules:
            continue
        visited.add(module)
        path = modules[module]
        package = module if path.endswith('/__init__.py') else module.rsplit('.', 1)[0]
        refs, unknown = direct_imports(files[path], package)
        for ref in refs:
            add(ref)
        dynamic.extend(dict(file=path, **item) for item in unknown)
    return {modules[module] for module in visited}, dynamic


def run(tag):
    records, unresolved = [], []
    specifications = {hashlib.sha256(json.dumps(read(path), sort_keys=True).encode()).hexdigest(): path for path in (ROOT/'specs').glob('*.json')}
    for path in sorted((ROOT/'jobs').glob('*/receipt.json')):
        receipt = read(path)
        state = read(path.parent/'state.json')
        spec = state['spec']
        assert receipt['spec_sha256'] in specifications
        assert read(specifications[receipt['spec_sha256']]) == spec
        argv = spec['argv']
        assert '-m' in argv
        entry = argv[argv.index('-m')+1]
        before = read(receipt['source_snapshot_before']['path'])
        after = read(receipt['source_snapshot_after']['path'])
        for snap in (before, after):
            identity = hashlib.sha256(json.dumps(snap['files'], sort_keys=True).encode()).hexdigest()
            assert identity == snap['identity_sha256']
        left, ld = dependencies(entry, before)
        right, rd = dependencies(entry, after)
        changed = receipt.get('source_files_changed_during_job', [])
        actual_changes = sorted(p for p in set(before['files']) | set(after['files']) if before['files'].get(p) != after['files'].get(p))
        assert sorted(changed) == actual_changes
        intersection = sorted(set(changed) & (left | right))
        dynamic = list({json.dumps(d, sort_keys=True): d for d in ld+rd}.values())
        record = dict(id=receipt['id'], status=receipt['status'], receipt=bind(path), entry=entry,
            static_dependency_count=len(left | right), changed_files=changed,
            changed_static_dependencies=intersection, unresolved_dynamic_imports=dynamic,
            static_source_unchanged=not intersection)
        if intersection or dynamic:
            unresolved.append(record)
        records.append(record)
    baseline_path = ROOT/'reports/interim-0628-v2-source-snapshot-audit.json'
    baseline = read(baseline_path)
    by_id = {row['id']: row for row in records}
    for row in baseline['records']:
        assert by_id[row['id']] == row, f'previous audit replay mismatch: {row["id"]}'
    write(ROOT/'reports'/f'{tag}-source-snapshot-audit.json', dict(status='review_required' if unresolved else 'passed',
        jobs=len(records), source_objects_hash_checked=True, snapshot_identity_replayed=True,
        cached_direct_imports_only=True, prior_audit_replayed_records=len(baseline['records']), prior_audit=bind(baseline_path),
        approach='Conservative AST import closure including imports in function bodies, package initializers and literal dynamic imports, evaluated on both retained snapshots. Unknown dynamic imports are surfaced. External package versions/hashes remain individual runner responsibilities.',
        records=records, unresolved=unresolved, source=bind(Path(__file__)), completed_utc=now()))
    print('SOURCE SNAPSHOT AUDIT', len(records), 'unresolved', len(unresolved), flush=True)
    for item in unresolved:
        print(item['id'], item['changed_static_dependencies'], item['unresolved_dynamic_imports'], flush=True)


if __name__ == '__main__':
    run(sys.argv[1])
