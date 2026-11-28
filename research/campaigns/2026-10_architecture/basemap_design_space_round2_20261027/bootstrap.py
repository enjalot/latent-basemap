"""Prospective authorization and inherited-budget boundary for round2."""
from .common import *
import shutil

def main():
    old=read(PHASE1/'campaign.json');close=read(PHASE1/'reports/campaign-closeout-v1.json')
    assert close['status']=='complete'
    for name in ['reports','registrations','accounting','jobs','specs','queue','audits','data','fits','scores','figures']:
        (ROOT/name).mkdir(parents=True,exist_ok=True)
    c={**old,'schema':'basemap-design-space-round2-v1','round':2,'created_utc':now(),
       'name':'Basemap Design Space — round2 exploratory mechanisms',
       'authorization':'Owner October27: execute all four next directions; cross-dataset exploration preferred over replication. Original seven-day envelope is not reset.',
       'phase1_closure':bind(PHASE1/'reports/campaign-closeout-v1.json'),
       'phase1_contract':bind(PHASE1/'campaign.json'),'phase1_charges':close['resources'],
       'original_resource_caps':old['resources'],
       'resources':{**old['resources'],
          'gpu_stage_hours_cap':old['resources']['gpu_stage_hours_cap']-close['resources']['gpu_stage_hours'],
          'cpu_core_hours_cap':old['resources']['cpu_core_hours_cap']-close['resources']['cpu_core_hours'],
          'initial_working_disk_bytes_cap':35*GIB},
       'screening_status':'Completed in phase1 at1.62094 GPU/10.07885CPU; all round2 jobs are followup/closeout, no reallocation to initial screen.',
       'sequence':['Audit and freeze public roles across OpenAlex, FineWeb and MONET','Independent teacher placement, calibrated propagation, growth arrival, retrieval serving investigations','One bounded changed-hypothesis continuation per unresolved mechanism, separately registered'],
       'source':bind(__file__),
       'scientific_stop_policy':'Run all four independent questions. No new seed replication phase. Dataset effects are exploratory, not confirmation. One fixed initial roster per question, then bounded changed-hypothesis diagnostics with new identities; no unchanged sweeps. No promotion or general family rejection from this round.',
       'resource_policy':old['resource_policy']+' Scheduler uses remaining CPU/GPU caps after phase1 charges, but measures BOTH round artifact roots and runtime/docs against original35GiB. Phase1 sources/registrations/closure stay immutable.'}
    immutable(ROOT/'campaign.json',c)
    immutable(ROOT/'registrations/round2-portfolio-v1.json',dict(status='registered',experiment_id='BDS-R2-portfolio-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),
        directions={
          'BDS-R2-teacher-v1':dict(card='P2A',hypothesis='Sparse local support and inconsistent global placement can conceal useful local relational supervision. Cross fitted/unseen query and reference placement; compare local oracle, relational student, native and globally anchored student.',datasets=['openalex-denseon','jina-fineweb-en','monet-dino-full']),
          'BDS-R2-propagation-v1':dict(card='P3',hypothesis='Propagation target prevalence explains part of apparent scale effect and poor learning; calibrate only on training pairs, preserve within-time ordering, compare distinct/averaged learned scales and constant/native controls.',datasets=['openalex-denseon','jina-fineweb-en','monet-dino-full']),
          'BDS-R2-growth-v1':dict(card='P6',hypothesis='Exact old anchoring trades new tight recovery against broad tails differently for interleaved and domain-coherent arrivals; actual active-row work may improve cost.',datasets=['jina-fineweb-en','monet-dino-full','openalex-denseon']),
          'BDS-R2-serving-v1':dict(card='P5',hypothesis='Compressed retrieval remains useful with an actual index and unchanged native2 display; quantization and approximate-search losses have separable costs.',datasets=['monet-dino-full','jina-fineweb-en','openalex-denseon'])},
        roles='Only existing train_2m/train_4m, exposed dev_queries and ref_heldout. Deterministic identity/selection roster is frozen before numeric outcomes. Training subset validation is family-disjoint. No predecessor fresh arrays or sealed reserve.',
        dependencies='Role/source qualification shared; four questions independent. Failing teacher/propagation does not block growth or serving. Experiment-specific executable contracts are required before outcomes.',
        forecast=dict(initial_four_max_gpu_stage_h=12,initial_four_max_cpu_core_h=160,diagnostic_reserve_gpu_h=8,diagnostic_reserve_cpu_h=80,round2_peak_additional_gib=8,closeout_cpu_h=12,closeout_additional_gib=.5),
        limits='Forecast ceilings, not targets. Storage admission independently checks current retained total plus concurrent reservations. No extension of original deadline. 60GPU/1200CPU/35GiB/60GiB free remain aggregate caps.',
        decisions='Report validity, mechanism, utility and promotion separately. No replication or confirmation phase. Confidence intervals quantify query-family sampling conditional on one fit and the stated population, not dataset/seed universality. Original gates remain historical.'))
    from .scheduler import campaign_disk_used
    immutable(ROOT/'audits/opening-resource-v1.json',dict(created_utc=now(),combined_disk_bytes=campaign_disk_used(ROOT),free_bytes={p:shutil.disk_usage(p).free for p in ['/','/data','/data2']},phase1_resources=close['resources'],inherited_dependencies=close['resources']['inherited'],cloud_spend=0))
    # Conservative administrative CPU charge includes startup inspection/source compilation.
    immutable(ROOT/'accounting/opening-administration.json',dict(category='followup',card='shared',cpu_seconds=120,gpu_stage_seconds=0,basis='Conservative120CPU-second allowance for round2 planning/metadata inspection/bootstrap before numerical jobs; inherited phase1 charged separately.'))
    docs=DOCS/'round2';docs.mkdir(exist_ok=True)
    (docs/'README.md').write_text('''# Basemap Design Space — round 2

**Active October 27, 2026.** The owner requested all four directions, emphasizing exploratory tests across existing datasets rather than seed replication. The original campaign clock, November 3 deadline, and aggregate caps remain binding. Phase 1 closure is preserved as an initial-phase record.

The four questions are local teacher/global placement, propagation target calibration, anchored growth under different arrivals, and compressed retrieval with retained native display. Each receives an independent investigation; a failed target cannot block the others.

- [Live operations and resources](operations.md)
- [Round 2 research report](report.md)
- [Hypotheses and experiments](register.md)
- [Learning journal](journal.md)
- [Original campaign entry](../README.md)

Artifacts: `gsv:/data2/latent-basemap-research/basemap-design-space-20261027/round2/`. Runtime: `gsv:/home/enjalot/code/latent-basemap/experiments/basemap_design_space_round2_20261027/`. Immutable campaign and portfolio contracts live in the artifact root. Existing development exposure stays development; no fresh or sealed reserve is opened.
''')
    (docs/'report.md').write_text('# Round 2 research report\n\nNo new numerical outcomes yet. The four questions are admitted for development exploration; phase1 results are the historical baseline.\n')
    (docs/'register.md').write_text('# Round 2 hypotheses and follow-ups\n\nThe executable portfolio is `gsv:'+str(ROOT/'registrations/round2-portfolio-v1.json')+'`.\n\n|Identity|Question|Status|\n|---|---|---|\n|BDS-R2-teacher-v1|Local-to-global teacher transfer|Registered direction; implementation qualification next|\n|BDS-R2-propagation-v1|Prevalence-controlled propagation learning|Registered direction; implementation qualification next|\n|BDS-R2-growth-v1|Arrival structure and hard anchoring|Registered direction; implementation qualification next|\n|BDS-R2-serving-v1|Actual index quality/cost with native display|Registered direction; implementation qualification next|\n\nAll E01–E12 and P1–P6 dispositions remain in the [original register](../register.md); this round reopens only the four specified mechanisms under new identities. No original gate is changed. Numerical executable specifications and roles must be bound before each experiment.\n')
    (docs/'journal.md').write_text('# Round 2 learning journal\n\n## 2026-10-27 — all four directions reopened\n\nWhat changed: the owner requested execution of all four next investigations. Cross-dataset idea tests take precedence over seed replication. We retain the original clock and charge phase1 first. No new scientific conclusions yet. The next observation is whether existing public roles and source/model identities support comparable experiments without exceeding storage.\n')
    for filename in ['README.md','report.md','resources.md','next-investments.md']:
        p=DOCS/filename;s=p.read_text();intro='**October 27: [Round 2 is active](round2/README.md), authorized for all four directions with cross-dataset exploration. The original deadline and aggregate budgets remain binding.**\n\n'
        pos=s.find('\n')+1;p.write_text(s[:pos]+'\n'+intro+s[pos:].lstrip('\n'))
    coord=LABS/'coordination/gpu-basemap-design-space.json';v=read(coord);v.update(status='active_round2',updated=now(),notes='Owner-authorized round2 after preserved phase1 closure; same original clock and total caps. All other coordination entries read, no live/pending owners. CPU evaluation independent of serial GPU lease.');write(coord,v)

if __name__=='__main__':main()
