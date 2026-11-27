"""Prospective, outcome-free artifact audits for two independent follow-ups."""
from .common import *
from .jobs import enqueue, spec
import numpy as np
import sys
import time

REG=ROOT/'registrations/followup-artifact-audit-v2.json'
FOLDER=ROOT/'data/followup-audit-v2'


def register():
    from experiments.benchmark_20261019 import audit_roles, density_curve_score_v4, truth
    from experiments.openalex_scale48_20261024 import public_source
    old=RANK/'specs/oa-2000000-N2-common-v3.json'; new=RANK/'specs/oa-4000000-N2-common-v3.json'
    pca=read(ROOT/'registrations/code-prefix-precision-v1.json')
    immutable(REG,dict(status='registered',experiment_id='BDS-FOLLOWUP-artifact-audit-v2',created_utc=now(),campaign=bind(ROOT/'campaign.json'),
        repair_of=bind(ROOT/'registrations/followup-artifact-audit-v1.json'),repair='Handle arbitrary manifest row order using explicit source-ID permutation; public Source role accessor returns metadata after its first two arrays. Preserve failed v1 receipts; no scientific outcomes obtained.',source=bind(__file__),identity=bind(audit_roles.__file__),truth_loader=bind(density_curve_score_v4.__file__),truth_core=bind(truth.__file__),reader=bind(public_source.__file__),
        initial_reports={n:bind(ROOT/'reports'/(n+'.json')) for n in ['growth-coordinate-screen-v1','growth-collision-diagnostic-v1','code-learning-screen-v1','code-prefix-precision-v1','trained-query-diagnostic-v1','propagation-fit-diagnostic-v1']},
        old_spec=bind(old),new_spec=bind(new),old_fit=bind(Path(read(old)['output_dir'])/'fit_receipt.json'),
        identity_registration=bind(ROOT/'registrations/data-roles-v1.json'),monet_manifest=pca['manifest'],monet_baseline_spec=pca['baseline_spec'],monet_baseline_fit=pca['baseline_fit'],
        monet_truth=bind(BENCH/'truth-rowwise-v2/dino-full-rowwise-v3-512k-dev-core/monet-dino-full/dev_queries__ref-heldout/truth.json'),
        portfolio='All seven initial rosters complete. Independently prioritize P6 support-scale movement and P5 reference-scale retrieval/precision. Frozen-code display capacity is a third bounded mechanism candidate. No unchanged teacher/context/chart sweeps; propagation calibration and FineWeb transfer remain explicit deferred candidates.',
        p6='Audit nested2M/4M source roles and complete transitive work/DOI/exact-vector families across the source universe. Retain any split-family finding rather than silently reassign support. Verify graph/native parent identities and freeze training-only old/new audit cohorts512 each before numerical outcomes. Exposed4096 development queries and1M heldout references remain separate, never training.',
        p5='Verify existing full4096 exposed-development/1M-reference MONET source truth and every transitive file hash. Do not open test/fresh/reserve arrays. Existing PCA and independent/nested96D code models remain fixed. Freeze all4096 role order; no model selection from new outcomes.',
        admission='Audits alone authorize no larger fit. Require separately frozen comparison, resource forecast, qualified execution and hypotheses before projection/scoring/training.',
        forecast=dict(growth_cpu_wall_seconds=1200,growth_threads=2,growth_memory_gib=12,precision_cpu_wall_seconds=180,precision_threads=2,precision_memory_gib=8,new_storage_gib=.25,gpu_stage_hours=0),
        protected='Development only; no confirmation admitted; inherited fresh numerical outcomes and sealed reserve unopened. Existing embeddings/source graphs only.'))
    sources=[__file__,audit_roles.__file__,density_curve_score_v4.__file__,truth.__file__,public_source.__file__,Path(__file__).with_name('common.py')]
    for mode,card,seconds,memory,disk in [('growth','P6',1200,12,.24),('precision','P5',180,8,.01)]:
        enqueue(spec('followup-audit-'+mode+'-v2',MODULE+'.followup_audit_v2',[mode],threads=2,memory=memory,seconds=seconds,disk=disk,
            outputs=[ROOT/'reports'/('followup-audit-'+mode+'-v2.json')],card=card,experiment='BDS-FOLLOWUP-artifact-audit-v2',registration=REG,sources=sources,category='followup'))


def growth():
    from experiments.benchmark_20261019 import audit_roles
    started=time.monotonic();r=read(REG);checked(r['source']);checked(r['identity']);a=read(checked(r['old_spec']));b=read(checked(r['new_spec']))
    oldfit=read(checked(r['old_fit']));ir=read(checked(r['identity_registration']))
    old=np.load(a['roles']['train']['store_rows']);new=np.load(b['roles']['train']['store_rows']);m=read(checked(ir['manifest']))
    for spec0,role in [(a,'train_2m'),(b,'train_4m')]:
        assert sha(spec0['roles']['train']['store_rows'])==m['role_array_sha256'][role]
        assert sha(spec0['roles']['train']['ids'])==m['role_id_sha256'][role]
    order=np.argsort(new,kind='stable');where=order[np.searchsorted(new[order],old)];assert np.array_equal(new[where],old)
    edges=[audit_roles.key_edges(np.load(checked(v),mmap_mode='r')) for v in ir['identity_keys']]
    components,iterations=audit_roles.component_labels(ir['source_universe_rows'],edges);del edges
    labels=components[new];oldmask=np.zeros(len(new),bool);oldmask[where]=True;arriving=np.flatnonzero(~oldmask)
    overlap=np.intersect1d(labels[oldmask],labels[~oldmask]);split_new=arriving[np.isin(labels[arriving],overlap)]
    external={}
    for role in ['dev_queries','ref_heldout']:
        rows=np.load(a['roles'][role]['store_rows']);external[role]=int(len(np.intersect1d(labels,components[rows])));assert external[role]==0
    folder=FOLDER/'growth';folder.mkdir(parents=True,exist_ok=False)
    oldeligible=np.flatnonzero(oldmask & ~np.isin(labels,overlap));neweligible=np.flatnonzero(~oldmask & ~np.isin(labels,overlap))
    arrays={}
    for name,value in dict(old_positions=where,arrival_positions=arriving,components=labels,oldmask=oldmask,split_new_positions=split_new,
            audit_old=oldeligible[np.linspace(0,len(oldeligible)-1,512,dtype=np.int64)],audit_new=neweligible[np.linspace(0,len(neweligible)-1,512,dtype=np.int64)]).items():
        p=folder/(name+'.npy');np.save(p,value);arrays[name]=bind(p)
    g=read(b['edges_receipt_path']);edge={k:g['edges'][k] for k in ['path','sha256']};checked(edge)
    parent={k:oldfit['inference_roles']['train']['coordinates'][k] for k in ['path','sha256']};checked(parent)
    model=dict(path=oldfit['model_path'],sha256=oldfit['model_sha256']);checked(model)
    immutable(ROOT/'reports/followup-audit-growth-v2.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),arrays=arrays,
        old_rows=len(old),arrival_rows=len(arriving),full_rows=len(new),nested_exact=True,transitive_closure_iterations=iterations,
        split_identity_families=len(overlap),split_new_rows=len(split_new),external_family_overlap=external,
        old_parent_fit=r['old_fit'],old_parent_coordinates=parent,old_parent_model=model,full_edges=edge,full_edge_receipt=bind(b['edges_receipt_path']),full_edge_count=g['edge_count'],
        training_vectors_retired=not Path(b['inputs']['train_vectors']).exists(),reconstruction_required=False,
        interpretation='Existing source store supports streaming; no retired gather needs reconstruction. Split-family count must be resolved explicitly before admitting a simulated-arrival comparison.',
        numerical_quality_outcomes_obtained=False,elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def precision():
    from experiments.openalex_scale48_20261024.public_source import Source
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.benchmark_20261019.truth import array_sha256
    started=time.monotonic();r=read(REG);checked(r['source']);source=Source('monet-dino-full');path=checked(r['monet_truth'])
    m,t=_load_truth_panel(path.parent);qrows,qi=source.arrays('dev_queries')[:2];rrows,ri=source.arrays('ref_heldout')[:2]
    qi=qi.astype(np.int64);ri=ri.astype(np.int64)
    assert len(qi)==4096 and len(ri)==1000000 and not np.intersect1d(qi,ri).size
    assert m['query_ids_sha256']==array_sha256(qi) and m['reference_ids_set_sha256']==array_sha256(np.sort(ri))
    assert m['manifest_file_sha256']==sha(checked(r['monet_manifest'])) and not m['test_query_vectors_opened']
    manifest=read(checked(r['monet_manifest']));cp=Path(r['monet_manifest']['path']).parent/manifest['role_identity_component_arrays']['dev_queries']
    assert sha(cp)==manifest['role_identity_component_sha256']['dev_queries']
    native=read(checked(r['monet_baseline_fit']));base=read(checked(r['monet_baseline_spec']));coords={}
    for role in ['dev_queries','ref_heldout']:
        c=native['inference_roles'][role]['coordinates'];binding={k:c[k] for k in ['path','sha256']};checked(binding);coords[role]=binding
    folder=FOLDER/'precision';folder.mkdir(parents=True,exist_ok=False);p=folder/'roles.npz'
    np.savez(p,query_ids=qi,reference_ids=ri,query_components=np.load(cp),query_positions=np.arange(len(qi)),reference_positions=np.arange(len(ri)))
    modelpaths={str(w):bind(ROOT/f'targets/code-prefix-precision-v1/model{w}.npz') for w in [16,32,96]}
    fits={arm:bind(ROOT/f'fits/code-learning-{arm}-v1/fit.json') for arm in ['independent96','nested']}
    immutable(ROOT/'reports/followup-audit-precision-v2.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),roles=bind(p),truth=r['monet_truth'],
        truth_files_verified=m['files_sha256'],inherited_truth_backend=m['backend'],inherited_scalar_witnesses=m['cuda_receipt']['global_scalar_witnesses'],
        pca_models=modelpaths,learned_fits=fits,native_coordinates=coords,queries=len(qi),references=len(ri),query_families=len(np.unique(np.load(cp))),
        source_contract=m['source_metric_declaration'],source_fingerprint=m['source_fingerprint'],numeric_quality_outcomes_obtained=False,
        elapsed_seconds=time.monotonic()-started,completed_utc=now()));source.close()


if __name__=='__main__':globals()[sys.argv[1]]()
