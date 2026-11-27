"""Apply frozen advancement rules after required population checks and audits."""
from .common import *

def retention(v):
    return all(v['retention'][k] for k in ('b2000_lower_at_least_minus_3pp',
        'supported_cohort_b250_lower_at_least_minus_3pp','zero_b250_upper_at_most_2pp'))

def run():
    numeric=ROOT/'reports/numerical-final-v1.json';source=ROOT/'reports/source-change-review-final-v1.json'
    assert read(numeric)['status']=='passed' and read(source)['status']=='passed'
    large=[]
    for dataset,d in [('openalex-denseon',2),('monet-dino-pca768',2),('openalex-denseon',3)]:
        folder=ROOT/'comparisons'/f'{dataset}-2000000-N{d}-s42'
        primary=read(folder/'projection-8000000.json');mixed=read(folder/'mixed-10000000.json');fixed=read(folder/'heldout-1000000.json')
        key=f'{dataset}-2000000-N{d}-ghost-s42';review=read(ROOT/'reports'/f'{key}-fit-review-v1.json')
        fit=read(ROOT/'fits'/key/'fit_receipt.json')
        assert review['status']=='passed' and fit['root_exact_branch']
        assert fit['actual_updates']==32768 and fit['binding']['train_rows']==2000000
        assert all(a['ownership_violations']==0 for role in review['ownership'].values() for a in role.values())
        for i,z in enumerate((2,3)):
            a,b,c=primary['levels'][i],mixed['levels'][i],fixed['levels'][i]
            checks=dict(primary_benefit=a['candidate_vs_control']['benefit_passed'],
                primary_retention_vs_control=retention(a['candidate_vs_control']),
                mixed_retention_vs_control=retention(b['candidate_vs_control']),
                primary_retention_vs_parent=retention(a['candidate_vs_parent']),
                mixed_retention_vs_parent=retention(b['candidate_vs_parent']),
                inference_at_most_2x_parent=review['latency'][str(z)]['parent_ratio']<=2,
                root_unchanged_and_zero_ownership_violations=True)
            large.append(dict(dataset=dataset,dimensions=d,level=z,checks=checks,advances=all(checks.values()),
                primary=a,mixed=b,fixed_1m=c,primary_panel=bind(folder/'projection-8000000.json'),
                mixed_panel=bind(folder/'mixed-10000000.json'),fixed_1m_panel=bind(folder/'heldout-1000000.json'),
                inference_parent_ratio=review['latency'][str(z)]['parent_ratio']))
    repeats=[]
    for dataset in ('openalex-denseon','monet-dino-pca768'):
        arms=[read(ROOT/'comparisons'/f'{dataset}-262144-N2-s{seed}/heldout-262144.json') for seed in (42,43)]
        for i,z in enumerate((2,3)):
            budget='B250' if z==2 else 'B15';v=[a['levels'][i]['candidate_vs_control'] for a in arms]
            repeats.append(dict(dataset=dataset,level=z,budget=budget,seeds=[42,43],fixed_parent_seed=42,
                differences=[a['budgets'][budget]['difference'] for a in v],
                same_positive_direction=all(a['budgets'][budget]['difference']>0 for a in v),
                both_pass_benefit=all(a['benefit_passed'] for a in v),
                scope='adapter-seed replication conditional on the same trained parent, graph and immutable grid'))
    initial=read(ROOT/'reports/small65k-mechanism-readout-v1.json')
    repair=read(ROOT/'reports/small65k-feature-reuse-readout-v1.json')
    teacher=read(ROOT/'reports/coordinate-teacher-readout-v1.json');teacher_leads=[]
    for r in teacher['parent_comparisons']:
        b15,b250,broad=[r['budgets'][k] for k in ('B15','B250','B2000')]
        passed=((b15['difference']>=.005 and b15['ci95'][0]>0) or (b250['difference']>=.01 and b250['ci95'][0]>0)) and broad['difference']>=-.03
        if passed:teacher_leads.append(dict(model=r['candidate_key'],level=r['candidate_level'],comparison=r,
            scope='65K free-coordinate/insertion diagnostic; not a neural forward or a large-scale validation'))
    neural_advances=[r for r in large if r['advances']]
    teacher_replication=read(ROOT/'reports/coordinate-teacher262-readout-v1.json')
    replicated_geometry=[r for r in teacher_replication['leads'] if r['passes']]
    write(ROOT/'reports/research-decision-v1.json',dict(status='complete',created_utc=now(),
        decision='condition_specific_tile_or_voxel_residual_lead' if neural_advances else 'do_not_advance_tested_shared_tile_residual_recipe',
        large_results=large,intermediate_repeats=repeats,coordinate_teacher_leads=teacher_leads,
        coordinate_teacher262_leads=replicated_geometry,
        coordinate_replication=bind(ROOT/'reports/coordinate-teacher262-readout-v1.json'),
        insertion_control=bind(ROOT/'reports/coordinate-insertion-control-readout-v1.json'),
        next_research_direction='Validate the fixed-owner coordinate/insertion layout at 2M/8M with cached training context and measured offline preprocessing cost; consider distillation if fast new-point inference is needed.' if replicated_geometry else 'Retain the 65K coordinate lead; diagnose its larger-support retention before another neural design.',
        small_initial=bind(ROOT/'reports/small65k-mechanism-readout-v1.json'),small_repair=bind(ROOT/'reports/small65k-feature-reuse-readout-v1.json'),
        neural_architecture_repairs_exhausted=True,scale_conditioning_claim_established=False,
        finer_or_adaptive_hierarchies_ruled_out=False,
        dimension_contrast=bind(ROOT/'reports/openalex-parent-dimension-contrast-v1.json'),
        fineweb=bind(ROOT/'reports/fineweb-deferral-v1.json'),numerical_audit=bind(numeric),source_change_review=bind(source),
        scientific_limits=['Exposed development queries throughout; sealed test roles remain closed.',
            '2M adaptations use one paired seed; 262K repeats vary only adapter seed.',
            'Initial grids have coarse, unequal occupancy; adaptive allocation and deeper levels were deferred.',
            'Ghost versus tile-only changes positive interaction support and the negative-sampling mixture/weights together.',
            'Coordinate teachers use source-neighbor search and optimization for insertion; their cost differs from a neural forward pass.']))
    print('Research decision complete',len(neural_advances),'large tile/voxel leads',len(teacher_leads),'small coordinate diagnostic leads')

if __name__=='__main__':run()
