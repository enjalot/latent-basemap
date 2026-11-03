"""Describe density association within and between fixed reference owners."""
from .common import *
from . import density_owner_core as core
from . import qualify_density_owner as qualification
from .stage_benchmarks import job
import numpy as np
import sys
import time

REG=ROOT/'registrations/density-owner-decomposition-v1.json'
BASE=ROOT/'reports/density-owner-decomposition'


def validate():
    q=read(qualification.QUAL);r=read(REG)
    assert q['status']=='passed' and q['core']==r['core']==bind(core.__file__)
    assert q['source']==bind(qualification.__file__) and r['source']==bind(Path(__file__))
    assert r['qualification']==bind(qualification.QUAL)
    assert q['density_core']==bind(REPO/'experiments/metrics/density_v3.py')


def sweep():
    validate();added=retained=excluded=0
    for folder in ['density','scale-density']:
        for dp in sorted((ROOT/'reports'/folder).glob('**/*.json')):
            d=read(dp);dr=read(d['registration']['path'])
            if 'fit' not in dr:excluded+=1;continue
            f=read(dr['fit']['path']);n=f.get('reference_count')
            if n is None or n!=f.get('fitted_rows') or n!=d['reference_count'] or f.get('query_interactions') is not False:
                excluded+=1;continue
            p=read(f['partition']['path']);s=read(d['source_radii']['path'])
            if not all(k in p for k in ['source_roles','source_role_manifest','owner','ids','original_teacher']):
                excluded+=1;continue
            role=s['role']
            if role not in p['source_roles'] or p.get('reference_role')!=role or f.get('reference_role')!=role:
                excluded+=1;continue
            assert p['source_role_manifest']==s['role_manifest']
            teacher=read(p['original_teacher']['path']);support=teacher['training_rows']
            for obj in [f,p]:
                if 'source_support_rows' in obj:assert obj['source_support_rows']==support
            key=hashlib.sha256((str(dp)+'|'+sha(dp)+'|'+f['partition']['sha256']).encode()).hexdigest()[:24]
            rp=ROOT/'registrations/density-owner-decomposition'/(key+'.json')
            if rp.exists():retained+=1;continue
            output=BASE/key/'summary.json'
            immutable(rp,dict(status='registered',registration=bind(REG),density=bind(dp),density_registration=d['registration'],
                source_radii=d['source_radii'],fit=dr['fit'],partition=f['partition'],teacher=p['original_teacher'],
                labels=dict(dataset=s['dataset'],model=f['name'],support_rows=support,reference_rows=n,
                    reference_role=role,dimension=f['dimension']),output=str(output),registered_utc=now()))
            job('density-owner-'+key,[PYTHON,'-m',MODULE+'.density_owner','run',rp],
                seconds=120,threads=1,memory=2,disk=.005,outputs=[output],dependencies=[rp,REG,qualification.QUAL,dp],priority=94)
            added+=1
    print('Density owner decomposition:',added,'new,',retained,'retained,',excluded,'outside the bound reference-fit scope.',flush=True)


def run(path):
    from experiments.openalex_windows_20261024.scale_geometry import Rectangles
    validate();start=time.monotonic();rp=Path(path);r=read(rp);assert r['registration']==bind(REG)
    for key in ['density','density_registration','source_radii','fit','partition','teacher']:
        assert bind(r[key]['path'])==r[key]
    d,dr,s,f,p,t=[read(r[k]['path']) for k in ['density','density_registration','source_radii','fit','partition','teacher']]
    assert d['status']==s['status']==f['status']=='complete'
    assert d['registration']==r['density_registration'] and dr['fit']==r['fit'] and f['partition']==r['partition']
    assert d['source_radii']==r['source_radii'] and bind(dr['source_radii'])==r['source_radii']
    if 'source_radii_binding' in dr:assert dr['source_radii_binding']==r['source_radii']
    assert d['coordinates']==dr['coordinates']==f['coordinates']
    assert f['query_rows_in_affinities']==f['query_rows_in_repulsion']==0 and not f['query_interactions']
    n=f['reference_count'];assert n==f['fitted_rows']==p['reference_count']==s['reference_count']==d['reference_count']
    role=s['role'];assert role==p['reference_role']==f['reference_role'] and role in ['ref_heldout','proj_8m','proj_4m','proj_1m']
    assert p['source_role_manifest']==s['role_manifest'] and p['original_teacher']==r['teacher']
    assert t['training_rows']==r['labels']['support_rows']
    bindings=[s['ids'],s['radii'],d['map_radii'],p['owner'],p['ids'],p['source_roles'][role]['ids'],f['coordinates']]
    for b in bindings:assert bind(b['path'])==b
    positions,h,l,owners,ids,role_ids,xy=[np.load(b['path'],mmap_mode='r') for b in bindings]
    assert h.shape==l.shape==positions.shape and positions.ndim==1
    assert (np.diff(positions)>0).all() and (positions>=0).all() and (positions<n).all()
    assert len(xy)==n and len(owners)==len(ids)==n+4096
    np.testing.assert_array_equal(ids[:n],role_ids[:n])
    np.testing.assert_array_equal(Rectangles(p).route(xy[positions])[0][:,1],owners[positions])
    selected=np.flatnonzero(h>.001)[:8000];group=np.asarray(owners[positions[selected]],np.int64)
    if len(selected)>=3:
        result=core.compute(h[selected],l[selected],group)
        primary=d['density']['0.001']
        if result['rank']['correlation'] is not None:
            assert primary['n_anchors']==len(selected)
            np.testing.assert_allclose(result['rank']['correlation'],primary['spearman'],rtol=0,atol=1e-14)
        else:assert primary.get('status')=='undefined'
    else:result=dict(rank=dict(status='undefined',reason='Fewer than three source-eligible anchors.'),log_radius=dict(status='undefined',reason='Fewer than three source-eligible anchors.'))
    immutable(r['output'],dict(status='complete',registration=bind(REG),input_registration=bind(rp),labels=r['labels'],
        density=r['density'],fit=r['fit'],partition=r['partition'],result=result,anchors=len(selected),
        eligible_position_sha256=hashlib.sha256(positions[selected].tobytes()).hexdigest(),
        ordered_reference_ids_and_anchor_routes_replayed=True,original_density_spearman_replayed=True,
        no_new_coordinates_or_source_distances=True,no_new_gate_or_uncertainty_claim=True,
        source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Density owner decomposition complete:',r['labels']['model'],flush=True)


def stage():
    q=read(qualification.QUAL);assert q['status']=='passed' and q['core']==bind(core.__file__)
    immutable(REG,dict(status='registered',source=bind(Path(__file__)),core=bind(core.__file__),qualification=bind(qualification.QUAL),
        scope='Completed public reference-refitted density maps with an exact ordered role prefix, saved reference ownership and bound original teacher. Frozen-support inference and canonical maps without matching reference owners are outside this initial audit.',
        selection='All eligible completed density reports, independent of their numerical quality; the same sweep includes later maps.',
        anchors='Exactly the original first 8000 source-radius>0.001 pool rows; map zeros retained in ranks. No per-map source mask.',
        primary='Pearson on global average-tie source/map radius ranks equals within-owner centered cross-product plus the owner-mean cross-product, each normalized by the original total-rank standard deviations. Their signed components sum to the original Spearman.',
        companion='Within-centered and population-weighted owner-mean correlations, rank variance fractions and owner anchor counts. Unwinsorized natural-log radius decomposition is separate; any map zero leaves this log view undefined, without dropping anchors.',
        limitations='Descriptive law-of-total-covariance identity on a fixed anchor sample. Components are not causal effects, explained variance, per-owner Spearman averages, independent scales, or guaranteed gains from rescaling a tile. Small owner samples affect observed between-owner variation. No new fit, selection threshold, confidence interval or primary-metric change.',
        registered_after_earlier_public_quality_outcomes=True,protected_roles_opened=False,registered_utc=now()))
    sweep()


if __name__=='__main__':{'stage':stage,'sweep':sweep,'run':run}[sys.argv[1]](*sys.argv[2:])
