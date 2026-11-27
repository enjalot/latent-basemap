from .common import *
from .stage_benchmarks import job


def run():
    parent=ROOT/'fits/reference1m-projection-N2-fixed512-cold1000-s42/fit.json'
    held=read(ROOT/'fits/reference1m-N2-fixed512-cold1000-s42/fit.json')['partition']['path']
    rp=ROOT/'registrations/round05-tile-updates-v1.json';qual=ROOT/'reports/tile-update-repair-qualification-v2.json'
    assert read(qual)['status']=='passed'
    immutable(rp,dict(status='registered',round=5,seed=20261024,parent_fit=str(parent),
        two_million_partition=str(ROOT/'partitions/reference-prefix2000000-fixed512-v2/partition.json'),heldout_partition=held,
        question='What quality,movement,payload andlatency tradeoff follows10% local arrivals in immutable owners?',
        selection='Owners at25th/50th/90th1M-prefix population quantiles among256to10000-row owners,andthe4closest owner centroids to the median owner. Selection uses noquality outcomes.',
        incoming='Allold1M-prefix members plusfirstceil(.1*old_count) members in the next1M projection prefix withsameowner.',
        evaluation='128independent public heldout-role queries perowner selected bystable-ID hash;up to256old and256incoming fitted-reference probes. Exact local cosine source15withallcutoffties;FP64maprank andsixbudgets. Local scope is explicit.',
        arms=dict(frozen_insert='Keepoldpositions bitwise;independent source10%microchart forarrivals.',
            warm250='Density-scaled inverse oldchart initialization;250ordinary qualifiedBarnes-Hut heavy-tail updates;isotropic pack sameowner.',
            cold1000='Qualified250exaggerated plus750ordinary Barnes-Hut updates fromcoarsecoordinates;isotropic pack sameowner.',
            restricted512='Activearrivals plusnearestoldsourceanchor for eacharrival;allotheroldpositions fixed.512Adamsteps,batch64uniform alltileanchors,fulltilecardinality15occupancy,tau.1,lr.0025cosine,penalty.01,trustcap1initialmap15radius clipped.25to4timesownermedian.'),
        unusual_idea=dict(name='Restricted nonlinear subdomain correction',
            adaptation='Borrow the restriction of local corrections to owned active variables fromnonlinearSchwarz methods. Complete tile coordinates provide fixed context;onlyarrivals andselectedoldanchors can move. This is aranking-loss adaptation,not aPDEsolver orconvergence claim.',
            sources=['https://www.mcs.anl.gov/papers/P2010-0112.pdf']),
        timing='Perowner compute andpayload;separately replay median single tile and4-tile parallel batch bitwise. Preserve existing nonselected ownerpayloads.',
        no_global_benchmark_or_full4m_transfer_claim=True,protected_roles_opened=False,repair_qualification=bind(qual),
        source=bind(Path(__file__)),registered_utc=now()))
    data=ROOT/'data/tile-updates/complete.json';cpu=ROOT/'reports/tile-update-cpu-fits-v1.json';gpu=ROOT/'reports/tile-update-restricted-fits-v1.json'
    job('r05-tile-update-prepare',[PYTHON,'-m',MODULE+'.tile_update_data'],seconds=1800,threads=4,memory=8,disk=.3,
        outputs=[data],dependencies=[parent,rp],priority=37)
    py='/data/latent-basemap/sandbox/hier-relayout-20261017/env/bin/python'
    job('r05-tile-update-cpu-fits',[py,'-m',MODULE+'.tile_update_fit','run'],fit=True,seconds=1800,threads=4,memory=6,disk=.02,
        outputs=[cpu],dependencies=[data],priority=39)
    job('r05-tile-update-restricted-fits',[PYTHON,'-m',MODULE+'.tile_update_repair_v2','run'],gpu=True,fit=True,seconds=1200,threads=2,memory=6,disk=.02,
        outputs=[gpu],dependencies=[data,qual],priority=39)
    timing=ROOT/'reports/tile-update-single-batch-timing-v1.json'
    job('r05-tile-update-timing-replay',[py,'-m',MODULE+'.tile_update_fit','timings'],fit=True,seconds=1200,threads=4,memory=6,disk=.01,
        outputs=[timing],dependencies=[cpu],priority=42)
    score=ROOT/'reports/tile-update-score-index-v1.json'
    job('r05-tile-update-scores',[PYTHON,'-m',MODULE+'.tile_update_score','run'],seconds=900,threads=4,memory=6,disk=.04,
        outputs=[score],dependencies=[cpu,gpu],priority=40)
    out=ROOT/'reports/round05-tile-update-readout-v1.json'
    job('r05-tile-update-readout',[PYTHON,'-m',MODULE+'.tile_update_score','readout'],seconds=600,threads=2,memory=4,disk=.02,
        outputs=[out],dependencies=[score,timing],priority=43)


if __name__=='__main__':run()
