"""Audit declared density/shape/tissue production across the combined roster."""
from .common import *


def run():
    catalog=ROOT/'registrations/benchmark-density-catalog-v1.json'
    extension=ROOT/'registrations/openalex4m-U3-d-matrix-extension-v1.json'
    conditions=list(read(catalog)['conditions'])
    assert read(extension)['status']=='registered'
    conditions.append(dict(key='openalex-denseon-4000000-U3-d',dataset='openalex-denseon',method='U3-d',training_rows=4000000))
    assert len(conditions)==76 and len({c['key'] for c in conditions})==76
    assert sum(c['training_rows']==4000000 for c in conditions)==26
    producers={}
    for path in (ROOT/'queue').glob('*.json'):
        item=read(path)
        if (ROOT/'queue-cancelled'/(item['id']+'.json')).exists(): continue
        spec=read(item['job']['path'])
        for output in spec['expected_outputs']:
            producers.setdefault(output,[]).append(dict(id=item['id'],queue=bind(path),spec=item['job']))
    records=[]
    for c in conditions:
        train={524288:'train_512k',2000000:'train_2m',4000000:'train_4m'}[c['training_rows']]
        for role in [train,'ref_heldout']:
            relative=Path('benchmark-density')/c['key']/(role+'.json')
            paths=dict(density=ROOT/'reports'/relative,
                shape=ROOT/'reports/density-shape'/relative,
                tissue=ROOT/'reports/map-tissue-mass-v2'/relative,
                anchor_policy=ROOT/'reports/density-anchor-policy/benchmark'/c['key']/(role+'.json'))
            record=dict(key=c['key'],dataset=c['dataset'],method=c['method'],training_rows=c['training_rows'],role=role,metrics={})
            for kind,path in paths.items():
                hits=producers.get(str(path),[])
                assert len(hits)==1,(kind,str(path),len(hits))
                status=read(path)['status'] if path.exists() else 'pending'
                assert status in ['complete','passed','pending'],(str(path),status)
                record['metrics'][kind]=dict(output=str(path),producer=hits[0],status=status,
                    report=bind(path) if path.exists() else None)
            records.append(record)
    contrasts=ROOT/'registrations/canonical-density-contrasts-v1.json'
    comparisons=read(contrasts)['comparisons']; assert len(comparisons)==102
    extra=[v for v in comparisons if 'openalex-denseon-4000000-U3-d' in [v['control_key'],v['candidate_key']]]
    assert len(extra)==2 and {v['kind'] for v in extra}=={'canonical_training_size','canonical_dimension'}
    totals={kind:dict(declared=len(records),complete=sum(r['metrics'][kind]['status'] in ['complete','passed'] for r in records),
        at4m_declared=sum(r['training_rows']==4000000 for r in records)) for kind in ['density','shape','tissue','anchor_policy']}
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    path=ROOT/'reports/benchmark-metric-coverage'/(stamp+'.json')
    immutable(path,dict(status='passed',catalog=bind(catalog),extension=bind(extension),conditions=76,
        conditions_at4m=26,records=records,totals=totals,paired_density_roster=bind(contrasts),
        paired_density_comparisons=102,openalex4m_umap3d_paired_contrasts=extra,
        scope='Metadata-only production coverage. A declared producer is not a completed or valid metric result. '
              'Canonical retrieval/FFR panels and dynamically admitted score-bound geometry/purity maps are counted in their separate inventories. '
              'The UMAP3D extension is additive to the original 75-condition density catalog.',
        source=bind(Path(__file__)),protected_roles_opened=False,observed_utc=now()))
    write(ROOT/'reports/benchmark-metric-coverage-latest.json',dict(report=bind(path),totals=totals))
    print(json.dumps(dict(report=str(path),totals=totals)))


if __name__=='__main__': run()
