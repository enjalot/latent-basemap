"""Use audited fitted-query families in secondary UMAP bootstrap comparisons."""
from .common import *
from .jobs import enqueue, spec
from . import umap_evaluation as parent
import ast
import difflib
import sys
import numpy as np


REG = ROOT/'registrations/umap-fitted-family-resampling-v1.json'
QUAL = ROOT/'reports/umap-fitted-family-resampling-qualification-v1.json'
BASE = ROOT/'data/umap-fitted-families-v1'
AUDITS = {
    'openalex-denseon':'openalex-rowwise-role-independent-audit-v1',
    'jina-fineweb-en':'fineweb-rowwise-role-independent-audit-v1',
}


def canonical_groups(values):
    """Code groups by first appearance, retaining arange for unique-row panels."""
    _, first, inverse = np.unique(values, return_index=True, return_inverse=True)
    mapping = np.empty(len(first), np.int64)
    mapping[np.argsort(first, kind='stable')] = np.arange(len(first))
    return mapping[inverse]


def adapted(groups):
    tree = ast.parse(Path(parent.__file__).read_text())
    original = ast.unparse(next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name=='report'))
    before, after = 'np.arange(4096)', 'fitted_groups[dataset]'
    assert original.count(before) == 2
    changed = original.replace(before, after)
    def publish(path, value):
        assert Path(path) == parent.REPORT
        immutable(path, dict(value, fitted_family_resampling_revision=bind(REG),
            fitted_query_family_counts={d:len(np.unique(g)) for d,g in groups.items()}))
    namespace = dict(parent.__dict__, fitted_groups=groups, immutable=publish)
    exec(compile(ast.parse(changed), __file__+':family-report', 'exec'), namespace)
    proof = dict(parent=bind(parent.__file__), source=bind(__file__),
        original_function_sha256=hashlib.sha256(original.encode()).hexdigest(),
        adapted_function_sha256=hashlib.sha256(changed.encode()).hexdigest(),
        substitutions=2, diff=''.join(difflib.unified_diff(original.splitlines(True), changed.splitlines(True),
            fromfile='umap_evaluation.report', tofile='umap_family_report.report')),
        preserved='All score arrays, means, primary development groups, scale groups, bootstrap arithmetic, draw count, seed and fit/score qualification requirements.',
        rebound_globals=['fitted_groups: audited first-appearance family codes', 'immutable: append revision provenance'])
    return namespace['report'], proof


def register():
    assert not parent.REPORT.exists()
    for condition in read(parent.REG)['conditions']:
        if condition['kind']=='new4m':
            assert not list((parent.BASE/condition['id']).glob('*/*/summary.json'))
    old_queue = ROOT/'queue/umap-window-evaluation-report-v1.json'
    old = read(old_queue)
    old_spec = read(checked(old['spec']))
    assert not (ROOT/'jobs'/old_spec['id']/'state.json').exists()
    assert not BASE.exists()
    BASE.mkdir(parents=True)
    metadata = read(PRIOR/'registrations/public-dev-metadata-v1.json')['datasets']
    records, groups = {}, {}
    for dataset, name in AUDITS.items():
        audit_path = BENCH/'reports'/f'{name}.json'
        audit = read(audit_path)
        assert audit['status']=='passed' and not audit['failures']
        manifest_path = checked(metadata[dataset]['manifest'])
        assert audit['manifest_path']==str(manifest_path) and audit['manifest_sha256']==sha(manifest_path)
        manifest = read(manifest_path)
        fitted = audit['query_identity_groups']['fitted_queries']
        raw_binding = {k:fitted[k] for k in ['path','sha256']}
        raw = np.load(checked(raw_binding))
        assert raw.shape==(4096,) and fitted['prefix_count']==4096 and fitted['source_role']=='train_512k'
        ids, bindings = {}, {}
        for role in ['train_512k','train_2m','train_4m']:
            path = Path(manifest['role_id_arrays'][role])
            path = path if path.is_absolute() else (manifest_path.parent/path).resolve()
            binding = dict(path=str(path), sha256=manifest['role_id_sha256'][role])
            array = np.load(checked(binding),mmap_mode='r')
            ids[role] = np.array(array[:4096],copy=True)
            bindings[role] = binding
            array._mmap.close()
        assert bindings['train_512k']['sha256']==fitted['parent_ids_sha256']
        for role in ids:
            np.testing.assert_array_equal(ids[role],ids['train_512k'])
        codes = canonical_groups(raw)
        unique, counts = np.unique(codes,return_counts=True)
        assert len(unique)==fitted['components'] and int(counts.max())==fitted['largest_query_component']
        path = BASE/(dataset+'.npy');np.save(path,codes);groups[dataset]=codes
        records[dataset] = dict(audit=bind(audit_path), manifest=bind(manifest_path),
            original_groups=raw_binding, canonical_groups=bind(path), families=len(unique),
            repeated_families=int((counts>1).sum()), largest_family=int(counts.max()),
            training_role_ids=bindings, all_training_prefix_ordered_ids_equal=True,
            unchanged_arange_for_unique_families=bool(np.array_equal(codes,np.arange(4096))))
    assert records['openalex-denseon']['families']==4096
    assert records['jina-fineweb-en']['families']==4090
    immutable(REG,dict(status='registered',source=bind(__file__), parent_registration=bind(parent.REG),
        datasets=records, adaptation=adapted(groups)[1],
        retired_queue=dict(path=str(ROOT/'queue-cancelled'/old_queue.name),sha256=sha(old_queue)),
        reason='Pre-outcome review found that the secondary fitted/reinserted Fineweb panel contains six repeated identity families. The parent report used row identities for these secondary bootstrap draws. Replace only these two group arguments with audited family codes.',
        outcome_access='The original report has not run and no new4M window fit score exists. Historical control outcomes were already public development evidence. The correction is based only on retained identity audits.',
        scope='Primary independent-development contrasts, historical scale contrasts, training runs, placements, means and all scoring remain unchanged. OpenAlex fitted families are all distinct and retain the exact original arange coding. Fineweb fitted intervals resample4090 identity families instead of4096 rows.',
        registered_utc=now()))
    enqueue(spec('umap-fitted-family-resampling-qualification-v1', MODULE+'.umap_family_report', ['qualify'],
        threads=1,memory=2,seconds=180,disk=.01,outputs=[QUAL]),dependencies=[{**bind(REG),'status':'registered'}])
    retired = ROOT/'queue-cancelled'/old_queue.name
    assert not retired.exists()
    os.replace(old_queue, retired)
    enqueue(spec('umap-window-evaluation-family-report-v1', MODULE+'.umap_family_report', ['report'],
        threads=2,memory=4,seconds=600,disk=.02,outputs=[parent.REPORT]),
        dependencies=[*old['dependencies'], {**bind(REG),'status':'registered'},dict(path=str(QUAL),status='passed')])


def validate():
    reg=read(REG);assert reg['source']==bind(__file__);checked(reg['parent_registration'])
    groups={d:np.load(checked(v['canonical_groups'])) for d,v in reg['datasets'].items()}
    assert reg['adaptation']==adapted(groups)[1]
    return reg,groups


def qualify():
    reg,groups=validate()
    raw=np.array([10,7,10,9,7,11,15,11,20,30,40,41])
    coded=canonical_groups(raw)
    np.testing.assert_array_equal(coded,[0,1,0,2,1,3,4,3,5,6,7,8])
    values=np.arange(len(raw)*6,dtype=np.float64).reshape(len(raw),6)/8
    observed=parent.paired(values,coded)
    n=int(coded.max())+1;counts=np.array([(coded==i).sum() for i in range(n)])
    totals=np.array([values[coded==i].sum(0) for i in range(n)])
    rng=np.random.default_rng(20261026);draws=[]
    for _ in range(10000):
        selection=rng.integers(0,n,n)
        draws.append(totals[selection].sum(0)/counts[selection].sum())
    np.testing.assert_array_equal(observed['ci95'],np.quantile(draws,[.025,.975],axis=0))
    np.testing.assert_array_equal(observed['mean'],values.mean(0))
    unique=canonical_groups(np.arange(len(raw))[::-1]*17)
    np.testing.assert_array_equal(unique,np.arange(len(raw)))
    assert parent.paired(values,unique)==parent.paired(values,np.arange(len(raw)))
    np.testing.assert_array_equal(groups['openalex-denseon'],np.arange(4096))
    immutable(QUAL,dict(status='passed',registration=bind(REG),source=bind(__file__),
        synthetic_family_bootstrap_matches_explicit_weighted_draws=True,
        unique_family_coding_and_intervals_unchanged=True,
        openalex_fitted_groups_equal_original_arange=True,fineweb_fitted_family_count=4090,
        primary_development_group_arguments_unchanged=True,completed_utc=now()))
    print('UMAP fitted-family bootstrap qualification passed')


def report():
    _,groups=validate();assert read(QUAL)['status']=='passed'
    adapted(groups)[0]()


if __name__=='__main__':
    globals()[sys.argv[1]]()
