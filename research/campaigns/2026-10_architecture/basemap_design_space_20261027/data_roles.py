"""Freeze family-closed pilot roles using identity sidecars only."""
from .common import *
from .jobs import enqueue, spec
import numpy as np
import sys
import time

REG = ROOT/'registrations/data-roles-v1.json'
OUT = ROOT/'reports/data-roles-v1.json'


def family_prefix(order, components, target):
    """Retain complete families among the allowed parent-role rows."""
    if target < 1 or len(order) < target:
        raise ValueError('insufficient role rows')
    selected = np.unique(components[order[:target]])
    return np.asarray(order[np.isin(components[order], selected)], np.int64)


def register():
    from experiments.benchmark_20261019 import audit_roles
    base = RANK/'specs/oa-2000000-N2-common-v3.json'
    b = read(base)
    manifest = Path(b['role_manifest_path'])
    m = read(manifest)
    identity = m['identity_audit']
    bindings = {p['path']: p for p in identity['sidecars']}
    keypaths = [v['path'] for v in identity['family_ids'].values()] + [identity['exact_vector_digests']['path']]
    value = dict(status='registered',experiment_id='BDS-DATA-01',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),portfolio=bind(ROOT/'registrations/portfolio-v1.json'),
        source=bind(__file__),identity_core=bind(audit_roles.__file__),base_spec=bind(base),
        manifest=bind(manifest),identity_keys=[{k:v for k,v in bindings[p].items() if k in ['path','sha256']} for p in keypaths],
        source_universe_rows=m['source']['shape'][0],
        parent_roles={role:dict(store_rows=dict(path=b['roles'][role]['store_rows'],sha256=m['role_array_sha256'][b['roles'][role]['manifest_role']]),
            ids=dict(path=b['roles'][role]['ids'],sha256=m['role_id_sha256'][b['roles'][role]['manifest_role']]))
            for role in ['train','dev_queries','ref_heldout']},
        targets=dict(student_fit=262144,student_validation=16384,old_support=131072,development=1024),
        seed=2026102701,
        allocation='Recompute identity closure across entire source store, including unselected bridge rows, from W-ID/DOI/exact-vector keys. Permute allowed2M row positions once. Select16384 validation prefix with full within2M family closure. From remaining permuted positions select262144 fit prefix with family closure; old131072 uses same ordered fit prefix with closure. No family is cut to hit a count.',
        development='Fixed evenly spaced1024 positions in existing exposed4096, selected without embedding or score access. Full heldout1M stays unchanged.',
        exposure='The inherited2M overview saw internal validation rows. They are excluded from new student fitting; teacher/target exposure must be reported separately. External development and heldout remain excluded from training.',
        protected_policy='Identity-only read of training/dev/heldout roles and full-source identity keys; never open predecessor fresh/reserve numerical arrays. No new confirmation role is authorized.',
        qualification='family closure, no fit/validation overlap by identity components, nested old/new supports; external dev/heldout components excluded; selected counts and hashes frozen before numerical producers.',
        outputs=[str(OUT)])
    immutable(REG,value)
    enqueue(spec('data-roles-v1',MODULE+'.data_roles',['run'],threads=2,memory=10,
        seconds=1200,disk=.1,outputs=[OUT],card='shared',experiment='BDS-DATA-01',
        registration=REG,sources=[__file__,audit_roles.__file__,Path(__file__).with_name('common.py')]),
        dependencies=[dict(path=str(ROOT/'reports/controller-qualification-v1.json'),status='passed')])


def run():
    from experiments.benchmark_20261019 import audit_roles
    start = time.monotonic()
    r=read(REG)
    checked(r['source']);checked(r['identity_core']);checked(r['base_spec']);checked(r['manifest'])
    edges=[]
    for b in r['identity_keys']:
        keys=np.load(checked(b),mmap_mode='r')
        assert len(keys)==r['source_universe_rows']
        edges.append(audit_roles.key_edges(keys))
        print('Identity edges',Path(b['path']).name,len(edges[-1][0]),flush=True)
    components,iterations=audit_roles.component_labels(r['source_universe_rows'],edges)
    roles={k:{a:np.load(checked(b),mmap_mode='r') for a,b in v.items()} for k,v in r['parent_roles'].items()}
    train=roles['train']['store_rows'];tc=components[train]
    order=np.random.default_rng(r['seed']).permutation(len(train))
    val=family_prefix(order,tc,r['targets']['student_validation'])
    eligible=order[~np.isin(tc[order],tc[val])]
    fit=family_prefix(eligible,tc,r['targets']['student_fit'])
    old=family_prefix(fit,tc,r['targets']['old_support'])
    dev=np.linspace(0,len(roles['dev_queries']['store_rows'])-1,r['targets']['development'],dtype=np.int64)
    assert not np.intersect1d(tc[val],tc[fit]).size
    assert np.isin(old,fit).all()
    chosen_components=np.unique(tc[np.r_[fit,val]])
    for role in ['dev_queries','ref_heldout']:
        assert not np.intersect1d(chosen_components,components[roles[role]['store_rows']]).size
    # Every selected family member present in the allowed2M must be selected.
    for chosen in [val,fit,old]:
        assert np.isin(tc,np.unique(tc[chosen])).sum()==len(chosen)
    out=ROOT/'data/roles-v1';out.mkdir(exist_ok=False)
    arrays={}
    def save(name,arr):
        p=out/(name+'.npy');np.save(p,arr);arrays[name]=bind(p)
    for name,idx in [('fit',fit),('validation',val),('old',old)]:
        save(name+'.parent_positions',idx)
        save(name+'.store_rows',np.asarray(train[idx]))
        save(name+'.stable_ids',np.asarray(roles['train']['ids'][idx]))
        save(name+'.components',tc[idx])
    save('parent_train.components',tc)
    save('dev.parent_positions',dev)
    save('dev.store_rows',np.asarray(roles['dev_queries']['store_rows'][dev]))
    save('dev.stable_ids',np.asarray(roles['dev_queries']['ids'][dev]))
    save('dev.components',components[roles['dev_queries']['store_rows'][dev]])
    immutable(OUT,dict(status='complete',experiment_id='BDS-DATA-01',registration=bind(REG),
        arrays=arrays,counts=dict(fit=len(fit),validation=len(val),old=len(old),dev=len(dev),references=len(roles['ref_heldout']['store_rows'])),
        parent_train_rows=len(train),identity_edge_counts=[len(e[0]) for e in edges],
        closure_iterations=iterations,whole_family_selection=True,external_role_disjoint=True,
        inherited_parent_saw_internal_validation=True,embedding_values_opened=False,
        predecessor_fresh_or_reserve_values_opened=False,new_confirmation_admitted=False,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print(json.dumps(dict(status='complete',counts=read(OUT)['counts'])),flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
