"""Expanded-row oracles and original-map identity checks for tile resampling."""
from .common import *
from . import density_owner_bootstrap as producer
from . import density_owner_bootstrap_core as core
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
from scipy.stats import rankdata
import numpy as np
import copy


def expanded(h,l,weights):
    h=np.repeat(h,weights);l=np.repeat(l,weights)
    if len(h)<3:return np.nan
    x,y=rankdata(h),rankdata(l)
    if np.ptp(x)==0 or np.ptp(y)==0:return np.nan
    return float(np.corrcoef(x,y)[0,1])


def run():
    rng=np.random.default_rng(321826);fixtures=0
    for n in [3,8,17,64,127]:
        for _ in range(24):
            h=rng.integers(0,9,n).astype(float);maps=[rng.integers(0,11,n).astype(float),-h,2*h+3]
            weights=rng.integers(0,5,n);weights[0]=max(1,weights[0]);source=core.RankIndex(h)
            actual=core.correlations(source,[core.RankIndex(v) for v in maps],weights)
            expected=np.array([expanded(h,v,weights) for v in maps]);np.testing.assert_allclose(actual,expected,rtol=0,atol=2e-14,equal_nan=True)
            order=rng.permutation(n)
            reverse=core.correlations(core.RankIndex(h[order]),[core.RankIndex(v[order]) for v in maps],weights[order])
            np.testing.assert_allclose(reverse,actual,rtol=0,atol=2e-14,equal_nan=True);fixtures+=1
    for values in [[np.nan,1,2],[1,np.inf,2],[]]:
        try:core.RankIndex(values)
        except AssertionError:pass
        else:raise AssertionError('Invalid values accepted')
    index=core.RankIndex([1,2,3])
    for w in [np.array([-1,1,1]),np.array([.5,1.,1.]),np.array([1,1])]:
        try:index.centered(w)
        except AssertionError:pass
        else:raise AssertionError('Invalid multiplicity accepted')
    assert np.isnan(core.correlations(index,[index],np.zeros(3,np.int64))).all()
    boot_fixtures=[]
    for counts in [[8]*8,[1,2,3,5,8,13,21,34]]:
        owners=np.repeat(np.arange(len(counts))*7+11,counts);n=len(owners)
        h=rng.integers(0,17,n).astype(float)+1;maps=[rng.integers(0,13,n).astype(float),h[::-1],h.copy()]
        result=core.compute(h,maps,owners,128,2026102518);labels,groups=np.unique(owners,return_inverse=True)
        draw_rng=np.random.default_rng(2026102518);expanded_draws=[];anchor_counts=[]
        for _ in range(128):
            selection=draw_rng.integers(len(labels),size=len(labels));weights=np.bincount(selection,minlength=len(labels))[groups]
            expanded_draws.append([expanded(h,v,weights) for v in maps]);anchor_counts.append(weights.sum())
        np.testing.assert_allclose(result['bootstrap_correlations'],expanded_draws,rtol=0,atol=2e-14,equal_nan=True)
        np.testing.assert_array_equal(result['bootstrap_anchor_counts'],anchor_counts)
        jackknife=[[expanded(h,v,(groups!=k).astype(np.int64)) for v in maps] for k in range(len(labels))]
        np.testing.assert_allclose(result['jackknife_correlations'],jackknife,rtol=0,atol=2e-14,equal_nan=True)
        replay=core.compute(h,maps,owners,128,2026102518)
        for key in result:np.testing.assert_array_equal(result[key],replay[key])
        np.testing.assert_array_equal(result['bootstrap_correlations'][:,2],np.ones(128))
        boot_fixtures.append(dict(owner_sizes=counts,draws_replayed=128,weighted_and_literal_samples_agree=True))
    summary=core.describe([.2],[[.1],[np.nan],[.3]],[[.19],[.21]])[0]
    assert summary['defined_bootstrap_draws']==2 and summary['interval95'] is None and summary['leave_owner_out_range']==[.19,.21]
    collapsed=core.compute(np.arange(16)+1,[np.ones(16)],np.repeat(np.arange(4),4),16,22)
    summary=core.describe(collapsed['estimates'],collapsed['bootstrap_correlations'],collapsed['jackknife_correlations'])[0]
    assert summary['estimate'] is None and summary['defined_bootstrap_draws']==0 and summary['maximum_absolute_leave_owner_out_shift'] is None
    witnesses=[]
    intent=read(producer.INTENT)
    for c in intent['cases']:
        x=producer.context(c);values=core.correlations(core.RankIndex(x['source']),[core.RankIndex(v) for v in x['map_radii']],np.ones(len(x['source']),np.int64))
        for j,name in enumerate(x['names']):
            reference=read(c['models'][name]['density']['path'])['density']['0.001']['spearman']
            np.testing.assert_allclose(values[j],reference,rtol=0,atol=2e-14)
        witnesses.append(dict(key=c['key'],models=x['names'],anchors=len(x['source']),observed_owners=len(np.unique(x['owners'])),
            source_support_rows=c['support_rows'],reference_count=c['reference_rows'],decompositions=x['inherited_decompositions'],
            original_density_spearman_replayed=True,common_mask_source_radii_and_owners=True))
    captured=[];saved={}
    def capture(identifier,argv,**kwargs):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=False,is_fit=False,
            seconds=kwargs['seconds'],threads=kwargs['threads'],memory_gib=kwargs['memory'],disk_gib=kwargs['disk'],
            expected_outputs=list(map(str,kwargs['outputs'])),env={})
        validate_job(spec,read(ROOT/'campaign.json'));captured.append(spec)
    fake_q=dict(status='passed',core=bind(core.__file__),producer=bind(producer.__file__))
    injected(producer.stage,read=lambda p:fake_q if Path(p)==producer.QUAL else read(p),
        bind=lambda p:dict(path=str(p),sha256='fixture') if Path(p)==producer.QUAL else bind(p),
        immutable=lambda p,v:saved.update({str(p):copy.deepcopy(v)}),validate=lambda:None,job=capture)()
    assert len(captured)==4 and all(s['seconds']==600 and s['threads']==1 and s['memory_gib']==3 for s in captured)
    immutable(producer.QUAL,dict(status='passed',core=bind(core.__file__),producer=bind(producer.__file__),
        source=bind(Path(__file__)),intent=bind(producer.INTENT),
        bound_sources=[bind(producer.inherited.__file__),bind(producer.inherited.core.__file__),bind(producer.inherited.qualification.QUAL)],
        frequency_weighted_rank_oracles=fixtures,paired_bootstrap_and_delete_owner_fixtures=boot_fixtures,
        tied_values_zero_weights_and_negative_correlations=True,invalid_input_rejected=True,
        undefined_draws_not_dropped=True,collapsed_map_remains_undefined=True,
        actual_point_estimate_witnesses=witnesses,virtual_jobs=len(captured),
        no_actual_new_cluster_resampling_outcome_opened=True,no_production_jobs_written=True,completed_utc=now()))
    print('Owner-bootstrap qualified:',fixtures,'weighted-rank fixtures,256literal cluster draws,14original density maps.',flush=True)


if __name__=='__main__':run()
