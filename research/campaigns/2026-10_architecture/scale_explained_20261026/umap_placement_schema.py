"""Match the retained UMAP receipt's config and ordered-ID hash conventions."""
from .common import *
from .jobs import enqueue,spec
from . import umap_evaluation as parent
import ast
import inspect
import sys

REG=ROOT/'registrations/umap-placement-schema-v1.json'


def publish(path,value):immutable(path,dict(value,receipt_schema_adapter=bind(REG)))


def build():
    original=inspect.getsource(parent.place);changed=original
    for before,after in [
        ("fit['config_sha256']==c['fit_spec']['sha256']","fit['config_sha256']==umap_fit._sha_json(value)"),
        ("train_identity=fit['role_identity']['train']", "train_identity={'ids_path': fit['role_identity']['train']['ids_path'], 'ids_sha256': fit['role_identity']['train']['ordered_ids_sha256']}"),
    ]:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after)
    namespace=dict(parent.__dict__,immutable=publish)
    exec(compile(ast.parse(changed),__file__,'exec'),namespace)
    return namespace['place'],dict(parent=bind(parent.__file__),
        original_function_sha256=hashlib.sha256(original.encode()).hexdigest(),
        adapted_function_sha256=hashlib.sha256(changed.encode()).hexdigest(),
        changes=['Compare config_sha256 with the canonical JSON hash used by the fit producer; checked(fit_spec) separately verifies exact file bytes.',
            'Expose the retained ordered_ids_sha256 under the insertion validator name ids_sha256; retain the exact path/hash comparison.'])


def register():
    _,adaptation=build();r=read(parent.REG);witnesses=[]
    for dataset,c in r['datasets'].items():
        fit=read(checked(c['fit_control']));value=read(fit['config_path'])
        assert fit['config_sha256']==parent.umap_fit._sha_json(value)
        identity=fit['role_identity']['train'];assert identity['ordered_ids_sha256']==sha(identity['ids_path'])
        search=read(c['projections']['dev_queries']['search_receipt_path'])
        assert search['reference_identity']['ids_path']==identity['ids_path']
        assert search['reference_identity']['ids_sha256']==identity['ordered_ids_sha256']
        witnesses.append(dict(dataset=dataset,fit=c['fit_control'],canonical_config_and_ordered_ids_match=True))
    immutable(REG,dict(status='registered',source=bind(__file__),evaluation=bind(parent.REG),adaptation=adaptation,
        witnesses=witnesses,reason='Pre-execution schema review found canonical JSON hashes distinct from file hashes and ordered-ID metadata named differently by fit and insertion producers. No numerical operation, data identity, method or threshold changes.',registered_utc=now()))
    for c in r['conditions']:
        if c['kind']!='new4m':continue
        path=ROOT/'queue'/('umap-window-place-'+c['id']+'.json')
        assert not (ROOT/'jobs'/('umap-window-place-'+c['id'])/'receipt.json').exists()
        if path.exists():path.rename(ROOT/'queue-cancelled'/path.name)
        enqueue(spec('umap-window-place-schema-'+c['id'],MODULE+'.umap_placement_schema',['place',c['id']],
            threads=4,memory=6,seconds=1800,disk=.03,python=parent.UMAP_PYTHON,outputs=[c['projection']]),
            dependencies=[{**bind(REG),'status':'registered'},dict(path=str(parent.QUAL),status='passed'),dict(path=c['fit'],status='complete')])
    print('Qualified UMAP placement receipt schemas before numerical execution',flush=True)


def place(key):
    r=read(REG);assert r['source']==bind(__file__) and r['adaptation']==build()[1]
    checked(r['evaluation']);build()[0](key)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
