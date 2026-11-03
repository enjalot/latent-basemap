"""UNADMITTED deterministic P1/R4 evaluation-role preparation.

This producer reads existing ID/selector/family arrays only after B admission.
It never reads embeddings, scores or protected evaluation roles. A completed
task receipt and the exact scientific registration remain caller obligations.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .durable_common import ROOT, bind, checked, immutable, now, read
from .p1_source_assets_v1 import authenticate, save_array


POLICY = {
    'primary': 'First2048 entries of the frozen dev role; require2048 distinct families.',
    'unseen_fitted': 'First512 entries of that same primary query role.',
    'fitted': 'Exact existing512-row fitted_A role, sampled uniformly without replacement from train_A_1000000; require512 distinct families and actual inclusion in that fitting role.',
    'reference_clean': 'First1000000 entries of frozen reference_clean order.',
    'reference_fitted': 'All exact train_A_1000000 entries in frozen order.',
    'exclusions': 'Exclude self and the entire query family before all source/map ranking; source truth uses full reference population.',
    'weights': 'One query per family in each panel; equal family/point weights within each panel.',
    'selection': 'Fixed before candidate quality; all roles remain exposed development, never confirmation.',
}
SELECTIONS={
    'query_primary':('dev',2048),
    'query_unseen_fitted':('dev',512),
    'query_fitted':('fitted_A',512),
    'reference_clean':('reference_clean',1000000),
    'reference_fitted':('train_A_1000000',1000000),
}


def fitted_pairs_match(fitted,training):
    order=np.argsort(training.rows,kind='stable');ordered=training.rows[order]
    positions=np.searchsorted(ordered,fitted.rows)
    if np.any(positions>=len(training)) or not np.array_equal(ordered[positions],fitted.rows):return False
    return np.array_equal(training.ids[order[positions]],fitted.ids)


def prepare(source, identity, registration, output):
    """Freeze the complete three-panel query/reference roster and exposure.

    ``registration`` is an authenticated scientific record with this exact
    prospective policy. No result-dependent substitutions are permitted.
    """
    scientific=read(checked(registration))
    if scientific.get('p1_role_policy')!=POLICY or scientific.get('p1_source_identity')!=identity:
        raise ValueError('Exact prospective evaluation-role policy and source identity required')
    training,new_families,_=authenticate(source,identity)
    output=Path(output)
    if output.resolve()!=output or not output.is_relative_to(ROOT/'phase-b') or output.exists():
        raise ValueError('A new canonical owned phase-b output scope is required')
    output.mkdir(parents=True)
    components=np.load(checked(identity['components']),mmap_mode='r',allow_pickle=False)
    roles=source.roles['records']
    root=source.role('train_A_4000000')
    if len(root)!=4000000 or not roles['train_A_4000000']['complete_families']:
        raise ValueError('Exact inherited4M root exposure is required')
    dev=source.role('dev');clean=source.role('reference_clean',1000000);fitted=source.role('fitted_A')
    if len(dev)!=4096 or not roles['reference_clean']['all_potential_training_families_excluded']:
        raise ValueError('Existing development and clean-reference roles changed')
    for role in (training,root,dev,clean,fitted):
        if role.rows.ndim!=1 or role.ids.ndim!=1 or role.rows.dtype.kind not in 'iu' or role.ids.dtype.kind not in 'iu':
            raise ValueError('One-dimensional integer source rows and stable IDs required')
        if len(role.rows)!=len(role.ids) or np.any(role.rows<0) or np.any(role.rows>=len(components)):
            raise ValueError('Role selectors outside the complete family map')
        if len(np.unique(role.rows))!=len(role) or len(np.unique(role.ids))!=len(role):
            raise ValueError('Duplicate source rows or stable IDs in a role')
    root_families=np.asarray(components[root.rows],np.uint32)
    dev_families=np.asarray(components[dev.rows],np.uint32)
    clean_families=np.asarray(components[clean.rows],np.uint32)
    fitted_families=np.asarray(components[fitted.rows],np.uint32)
    if len(np.unique(root_families))!=roles['train_A_4000000']['families']:
        raise ValueError('Inherited fitting-family count changed')
    if len(np.unique(dev_families))!=4096:
        raise ValueError('The frozen dev role no longer has one query per family')
    if np.isin(dev_families,new_families).any():
        raise ValueError('New-code development and fitting families overlap')
    if np.isin(clean_families,new_families).any() or np.isin(clean_families,root_families).any():
        raise ValueError('Clean references intersect known fitting families')
    if (len(fitted)!=512 or len(np.unique(fitted_families))!=512 or
        roles['fitted_A'].get('sampling')!='uniformrowamong1Mprefix' or
        not fitted_pairs_match(fitted,training)):
        raise ValueError('Exact512-family fitted_A sample must belong to actual1M fitting support')
    selected={
        'query_primary':(dev,np.arange(2048,dtype=np.int64),'dev'),
        'query_unseen_fitted':(dev,np.arange(512,dtype=np.int64),'dev'),
        'query_fitted':(fitted,np.arange(512,dtype=np.int64),'fitted_A'),
        'reference_clean':(clean,np.arange(1000000,dtype=np.int64),'reference_clean'),
        'reference_fitted':(training,np.arange(1000000,dtype=np.int64),'train_A_1000000'),
    }
    records={}
    for name,(role,positions,parent) in selected.items():
        rows=np.asarray(role.rows[positions]).copy();ids=np.asarray(role.ids[positions]).copy()
        family=np.asarray(components[rows],np.uint32).copy()
        arrays={key:save_array(output/(name+'.'+key+'.npy'),value) for key,value in
                [('positions',positions),('rows',rows),('ids',ids),('families',family)]}
        overlap={}
        for label,known,known_family in [('new_fit_1M',training,new_families),('inherited_root_4M',root,root_families)]:
            matched_families=np.isin(family,known_family)
            overlap[label]=dict(source_rows=int(np.isin(rows,known.rows).sum()),
                stable_ids=int(np.isin(ids,known.ids).sum()),family_overlap_rows=int(matched_families.sum()),
                distinct_overlapping_families=len(np.unique(family[matched_families])))
        records[name]=dict(rows=len(rows),distinct_families=len(np.unique(family)),
            parent_role=parent,parent_record=roles[parent],arrays=arrays,known_training_overlap=overlap)
    exposure=dict(inherited_root_rows=len(root),new_fit_rows=len(training),
        known_source_row_union=len(np.union1d(root.rows,training.rows)),
        known_stable_id_union=len(np.union1d(root.ids,training.ids)),
        known_family_union=len(np.union1d(root_families,new_families)),
        unknown_upstream_embedding_exposure='Unknown; not inferred from these role disjointness checks.')
    result=dict(schema='p1-evaluation-roles-v1',status='complete',dataset='openalex',
        scientific_registration=registration,source_identity=identity,selection_policy=POLICY,
        records=records,exposure=exposure,panels={
            'primary':dict(query='query_primary',reference='reference_clean'),
            'fitted':dict(query='query_fitted',reference='reference_fitted'),
            'unseen_fitted':dict(query='query_unseen_fitted',reference='reference_fitted')},
        population_scope='Exposed development; no independent fit/support replication or confirmation.',
        completed_utc=now())
    immutable(output/'complete.json',result)
    return result


def load_role(source, producer_binding, name):
    """Recheck exact selections against their authenticated existing parent."""
    producer=read(checked(producer_binding))
    if producer.get('schema')!='p1-evaluation-roles-v1' or producer.get('status')!='complete':
        raise ValueError('Complete P1 role producer required')
    if (producer['selection_policy']!=POLICY or set(producer['records'])!=set(SELECTIONS) or
        name not in SELECTIONS or producer.get('dataset')!='openalex'):
        raise ValueError('Undeclared evaluation selection')
    scientific=read(checked(producer['scientific_registration']))
    if scientific.get('p1_role_policy')!=POLICY or scientific.get('p1_source_identity')!=producer['source_identity']:
        raise ValueError('Scientific role policy or source identity differs')
    if source.ds!='openalex' or bind(source.role_path)!=producer['source_identity']['roles']:
        raise ValueError('Evaluation reader identity differs')
    training,_,_=authenticate(source,producer['source_identity'])
    record=producer['records'][name]
    parent_name,count=SELECTIONS[name]
    if record['parent_role']!=parent_name or record['rows']!=count or set(record['arrays'])!={'positions','rows','ids','families'}:
        raise ValueError('Saved role does not implement the exact declared selection')
    parent=source.role(parent_name)
    if source.roles['records'][record['parent_role']]!=record['parent_record']:
        raise ValueError('Parent role record changed')
    arrays={k:np.load(checked(v),mmap_mode='r',allow_pickle=False) for k,v in record['arrays'].items()}
    for key,value in arrays.items():
        binding=record['arrays'][key]
        if list(value.shape)!=binding['shape'] or str(value.dtype)!=binding['dtype'] or value.nbytes!=binding['logical_bytes']:
            raise ValueError('Saved evaluation-array schema changed')
    positions=arrays['positions']
    if (positions.shape!=(count,) or positions.dtype!=np.int64 or
        not np.array_equal(positions,np.arange(count,dtype=np.int64)) or count>len(parent)):
        raise ValueError('Evaluation selection outside its parent role')
    if (arrays['rows'].shape!=(count,) or arrays['ids'].shape!=(count,) or
        arrays['rows'].dtype!=parent.rows.dtype or arrays['ids'].dtype!=parent.ids.dtype or
        not np.array_equal(arrays['rows'],parent.rows[positions]) or not np.array_equal(arrays['ids'],parent.ids[positions])):
        raise ValueError('Saved evaluation selection differs from the parent identity')
    components=np.load(checked(producer['source_identity']['components']),mmap_mode='r',allow_pickle=False)
    family=arrays['families']
    if family.shape!=(count,) or family.dtype!=np.uint32 or not np.array_equal(family,components[arrays['rows']]):
        raise ValueError('Saved families differ from the exact complete family closure')
    if len(np.unique(family))!=record['distinct_families'] or (name.startswith('query_') and record['distinct_families']!=count):
        raise ValueError('Saved distinct-family population changed')
    if name=='query_fitted' and not fitted_pairs_match(parent,training):
        raise ValueError('Fitted query row/ID pairs differ from their training entries')
    return type(parent)(source,name,arrays['rows'],arrays['ids']),arrays['families'],record
