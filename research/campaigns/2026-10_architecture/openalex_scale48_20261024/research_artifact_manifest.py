"""Bound research artifacts and direct half-open containment replay for R30 winners."""
from .common import *
from experiments.openalex_windows_20261024.scale_geometry import Rectangles
import numpy as np


def checked(binding):
    assert bind(binding['path'])==binding
    return binding


def run():
    pointer=read(ROOT/'reports/query-racing-delivery-latest.json')['report'];checked(pointer)
    report=read(pointer['path']);cases=[]
    for row in report['metrics']:
        if row['view']!='global' or row['arm']!='halving8to4':continue
        sp=Path(row['score']);s=read(sp);fb=checked(s['identity']['fit']);f=read(fb['path'])
        assert not f['query_interactions'] and f['query_rows_in_affinities']==f['query_rows_in_repulsion']==0
        pb=checked(f['partition']);p=read(pb['path']);n=row['reference_rows']
        assert f['fitted_rows']==n and f['source_support_rows']==row['support_rows']
        assert p['query_offset']==n and p['point_count']==n+4096
        for k in ['ids','owner','lower','upper','original_teacher','original_partition','source_role_manifest']:checked(p[k])
        parent=read(p['original_partition']['path']);coarse=checked(parent['parent'])
        # The accepted corrected common-v3 neural teacher is retained explicitly.
        assert '/correction/oa-'+str(row['support_rows'])+'-N2-common-v3/' in coarse['path']
        owner=np.load(p['owner']['path'],mmap_mode='r');ids=np.load(p['ids']['path'],mmap_mode='r')
        lo=np.load(p['lower']['path']);hi=np.load(p['upper']['path']);geo=Rectangles(p)
        assert owner.shape==(n+4096,) and ids.shape==(n+4096,)
        assert s['reference_coordinates']==[f['coordinates']] and len(s['query_coordinates'])==1
        bindings=[checked(f['coordinates']),checked(s['query_coordinates'][0])]
        counts=[]
        for label,binding,begin,count in [('references',bindings[0],0,n),('queries',bindings[1],n,4096)]:
            coordinates=np.load(binding['path'],mmap_mode='r');assert coordinates.shape==(count,2)
            outside=violations=0
            for offset in range(0,count,65536):
                x=np.asarray(coordinates[offset:offset+65536]);o=np.asarray(owner[begin+offset:begin+offset+len(x)])
                assert np.isfinite(x).all() and (o>=0).all() and (o<len(lo)).all()
                outside+=int(np.any((x<lo[o])|(x>=hi[o]),axis=1).sum())
                routed,_,_=geo.route(x)
                violations+=int(np.any(routed!=np.column_stack([np.zeros(len(o),np.int64),o,np.zeros(len(o),np.int64)]),axis=1).sum())
            assert outside==violations==0
            counts.append(dict(population=label,rows=count,outside_half_open_bounds=outside,changed_owners=violations))
        qb=checked(bind(Path(bindings[1]['path']).with_suffix('.json')));q=read(qb['path'])
        assert q['fit']==fb and q['coordinates']==bindings[1] and not q['selection_uses_global_evaluation_truth']
        assert not q['query_interactions'] and not q['shared_model_parameters_fitted']
        assert q['reference_coordinates_unchanged']
        case=dict(support_rows=row['support_rows'],reference_rows=n,reference_role=p['reference_role'],
            method=row['method'],score=bind(sp),fit=fb,reference_coordinates=bindings[0],query_coordinates=bindings[1],
            query_placement=qb,partition=pb,stable_ids=p['ids'],owner=p['owner'],lower=p['lower'],upper=p['upper'],
            reference_selection=p['reference_selection'],source_role_manifest=p['source_role_manifest'],source_roles=p['source_roles'],
            original_local_teacher=p['original_teacher'],original_partition=p['original_partition'],corrected_coarse_teacher=coarse,
            placement_preparation=q['preparation'],placement_registration=q['registration'],placement_source=q['source'],
            placement_core=q['core'],placement_qualification=q['qualification'],containment_replay=counts,
            B15=row['B15'])
        cases.append(case)
    assert len(cases)==4
    out=ROOT/'delivery/best-experiment-artifacts.json'
    write(out,dict(status='complete',cases=cases,source=bind(__file__),input=pointer,
        limitations='Research artifact manifest, not a self-contained deployment bundle. The source store, role manifests, parent models, lookups and pinned execution environments remain dependencies. Query arrays are the public development sample; references were fitted independently. Coordinates are FP64 and ownership uses half-open rectangles. No conversion to a different tile or storage format is implied.',
        observed_utc=now()))
    lines=['# Research artifacts for selective query search','',
        'The manifest binds all four matched cells for the primary halving-eight-to-four query inserter. It names the fitted reference coordinates, public query coordinates, ordered stable IDs, owner labels, half-open rectangle bounds, corrected coarse teacher and executable placement provenance. All file digests and all reference/query owner assignments were replayed while building it.','',
        '| Actual support | Fitted references | Reference role | B15 | Replayed reference / query rows |','|---:|---:|---|---:|---:|']
    for c in cases:lines.append(f"| {c['support_rows']//1000000}M | {c['reference_rows']//1000000}M | {c['reference_role']} | {100*c['B15']:.3f}% | {c['reference_rows']:,} / 4,096 |")
    lines+=['',
        'All four maps have zero nonfinite positions, zero points outside their original half-open owner bounds and zero changed owners in this replay. The parent bindings resolve to the corrected common-v3 OpenAlex N2 teachers at the declared actual support sizes. Reference fitting excludes the public queries from affinities and repulsion; query placement changes no reference position and uses no global evaluation truth for candidate selection.','',
        'For each cell, the stable-ID and owner arrays have `reference_rows + 4096` entries. The first `reference_rows` align with the reference-coordinate array; the final 4,096 align with the public-query array. The lower/upper arrays are indexed by the owner label. The partition JSON carries the rectangle tree. Source-role arrays may be larger than the fitted prefix; the explicit reference selection and count govern alignment.','',
        'These are research artifacts with external data and environment dependencies, not a standalone serving package. The manifest preserves FP64 coordinates and exact original ownership; it does not silently quantize, re-tile or move points. Routing policies and density transports retain their separate artifacts and were not all composed with this inserter.','',
        '[Artifact manifest](best-experiment-artifacts.json) · [Complete search results](query-racing.md) · [Broad metric comparison](query-racing-broad-metrics.md) · [Current campaign overview](README.md)','']
    doc=ROOT/'delivery/best-experiment-artifacts.md';doc.write_text('\n'.join(lines))
    write(ROOT/'reports/best-experiment-artifacts-latest.json',dict(status='complete',manifest=bind(out),document=bind(doc),source=bind(__file__),observed_utc=now()))
    print('Bound and replayed',len(cases),'research artifact cells',flush=True)


if __name__=='__main__':run()
