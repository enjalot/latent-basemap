"""Identity-only freshness audit and reservation; never opens embedding values."""
from .common import *
from .jobs import enqueue, spec
import numpy as np
import sys
import time

REG = ROOT / 'registrations' / 'fresh-query-identity-audit-v1.json'
RESULT = ROOT / 'reports' / 'fresh-query-identity-audit-v1.json'
DATA = BENCH / 'datasets/openalex-denseon'


def register():
    from experiments.benchmark_20261019 import audit_roles
    manifest = DATA / 'roles-rowwise-v1/manifest.json'
    original = read(manifest)
    sources = [bind(p) for p in sorted(DATA.glob('*/manifest.json'))]
    audit = original['identity_audit']
    key_paths = [v['path'] for v in audit['family_ids'].values()] + [audit['exact_vector_digests']['path']]
    bindings = {b['path']:b for b in audit['sidecars']}
    for p in key_paths:
        checked(bindings[p])
    immutable(REG, dict(status='registered', source=bind(__file__),
        audit_core=bind(audit_roles.__file__), historical_role_manifests=sources,
        identity_keys=[bindings[p] for p in key_paths],
        protected=bindings[audit['protected_exclusions']['path']],
        protection_receipt=bind(audit['protected_exclusions']['registry_receipt']),
        candidates=bindings[original['source']['source_index_path']],
        canonical_ids=bindings[original['source']['row_id_path']],
        candidate_rows=original['source']['shape'][0],
        query_count=4096, reserve_count=4096, seed=20261026,
        closure='Full candidate-store transitive union of OpenAlex W-ID, nonmissing normalized DOI, and exact-vector hash; exclude every component appearing in any bound historical role or protected registry.',
        selection='Uniform seeded row permutation among remaining qualified rows; take first8192 distinct components, then split into4096 primary and4096 reserve. Identity-only reservation does not authorize numerical outcome opening.',
        freshness_scope='Disjoint from all three retained benchmark OpenAlex role manifests and the v3 historical protection inventory. Unrecorded prior exposure cannot be ruled out. Embedding-model pretraining is outside this scope.',
        confirmation_gate='A separate immutable method/metric contract must be registered before primary numerical outcomes; reserve stays closed until a separately justified registration.'))
    enqueue(spec('fresh-query-identity-audit-v1', MODULE + '.fresh_identity', ['run'],
        threads=2, memory=12, seconds=1800, disk=1, outputs=[RESULT]),
        dependencies=[{**bind(REG), 'status':'registered'}])


def run():
    from experiments.benchmark_20261019 import audit_roles
    reg = read(REG)
    assert reg['source'] == bind(__file__) and reg['audit_core'] == bind(audit_roles.__file__)
    start = time.monotonic()
    n = reg['candidate_rows']
    edges = []
    for binding in reg['identity_keys']:
        keys = np.load(checked(binding), mmap_mode='r')
        assert len(keys) == n
        edge = audit_roles.key_edges(keys)
        edges.append(edge)
        print('identity key', Path(binding['path']).name, 'duplicate edges', len(edge[0]), flush=True)
    components, iterations = audit_roles.component_labels(n, edges)
    excluded = np.zeros(n, bool)
    oldroles = []
    for binding in reg['historical_role_manifests']:
        path = checked(binding)
        manifest = read(path)
        assert manifest['source']['shape'][0] == n
        assert manifest['source']['embedding_path'].endswith('candidate-pool/embeddings.f16.npy')
        for role, filename in manifest['role_arrays'].items():
            rows_path = path.parent / filename
            assert sha(rows_path) == manifest['role_array_sha256'][role]
            rows = np.load(rows_path, mmap_mode='r')
            assert rows.ndim == 1 and rows.min() >= 0 and rows.max() < n
            excluded[components[rows]] = True
            oldroles.append(dict(manifest=binding, role=role, rows=len(rows), selector=bind(rows_path)))
    protected = np.load(checked(reg['protected']), mmap_mode='r')
    excluded[components[protected]] = True
    candidates = np.load(checked(reg['candidates']), mmap_mode='r')
    assert candidates.ndim == 1 and candidates.max() < n
    eligible = candidates[~excluded[components[candidates]]]
    rng = np.random.default_rng(reg['seed'])
    order = rng.permutation(len(eligible))
    chosen, seen = [], set()
    total = reg['query_count'] + reg['reserve_count']
    for position in order:
        row = int(eligible[position]); component = int(components[row])
        if component in seen:
            continue
        seen.add(component); chosen.append(row)
        if len(chosen) == total:
            break
    assert len(chosen) == total and not excluded[components[chosen]].any()
    canonical = np.load(checked(reg['canonical_ids']), mmap_mode='r')
    folder = ROOT / 'data/fresh-queries'; folder.mkdir(parents=True, exist_ok=True)
    roles = {}
    for name, rows in [('primary', chosen[:reg['query_count']]), ('reserve', chosen[reg['query_count']:])]:
        rows = np.asarray(rows, np.int64)
        saved = {}
        for key, values in [('store_rows', rows), ('stable_ids', canonical[rows]), ('components',components[rows])]:
            path = folder / (name + '.' + key + '.npy')
            assert not path.exists(); np.save(path, values)
            saved[key] = bind(path)
        roles[name] = dict(count=len(rows), arrays=saved, numerical_outcomes_opened=False)
    assert len(np.unique(components[chosen])) == total
    # Inventory names only: do not deserialize old sealed numerical outcomes.
    sealed_paths = sorted(str(p) for p in BENCH.rglob('*')
        if p.is_file() and 'openalex' in str(p).lower()
        and ('sealed' in str(p).lower() or 'test_queries' in str(p).lower()))
    inventory = folder / 'prior-sealed-path-inventory.json'
    immutable(inventory, dict(paths=sealed_paths, inspected='filenames only; no numerical contents read'))
    immutable(RESULT, dict(status='complete', registration=bind(REG), historical_roles=oldroles,
        roles=roles, qualified_candidates=len(candidates), eligible_rows_after_full_closure=len(eligible),
        excluded_qualified_rows=len(candidates)-len(eligible), component_propagation_iterations=iterations,
        identity_duplicate_edges=[len(edge[0]) for edge in edges],
        distinct_selected_components=total, prior_sealed_path_inventory=bind(inventory),
        all_reserved_queries_family_disjoint_from_bound_historical_roles=True,
        embeddings_or_numerical_scores_opened=False,
        freshness_scope=reg['freshness_scope'], seconds=time.monotonic()-start, completed_utc=now()))
    print(json.dumps({'status':'complete','eligible':len(eligible),'reserved':total}))


if __name__ == '__main__':
    globals()[sys.argv[1]]()
