"""Test trained query identities against unchanged global held-out references."""
from .common import *
from .jobs import enqueue,spec
import sys
import time
import numpy as np

REG=ROOT/'registrations/trained-query-diagnostic-v1.json'
ROSTER=ROOT/'reports/trained-query-roster-v1.json'
TRUTH=ROOT/'reports/trained-query-truth-v1.json'
PROJECTION=ROOT/'reports/trained-query-projection-v1.json'
OUT=ROOT/'reports/trained-query-diagnostic-v1.json'
ARMS=['native','coordinate','huber','relative_angle']
FOLDER=ROOT/'targets/trained-query-diagnostic-v1'


def register():
    from . import scale_models,native_detail,code_learning_screen
    from experiments.benchmark_20261019 import metrics,truth,density_curve_score_v4
    from experiments.scale_explained_20261026 import map_score,rank_f64
    from experiments.openalex_scale48_20261024 import public_source
    original=ROOT/'registrations/teacher-student-screen-v1.json';r=read(original)
    immutable(REG,dict(status='registered',experiment_id='BDS-P2A-trained-query-diagnostic-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),
        source=bind(__file__),original=bind(original),result=bind(ROOT/'reports/teacher-student-screen-v1.json'),models=bind(scale_models.__file__),
        native=bind(native_detail.__file__),uncertainty_source=bind(code_learning_screen.__file__),metric=bind(metrics.__file__),truth_source=bind(truth.__file__),
        roles=bind(ROOT/'reports/data-roles-v1.json'),
        truth_loader=bind(density_curve_score_v4.__file__),map_score=bind(map_score.__file__),ranker=bind(rank_f64.__file__),source_reader=bind(public_source.__file__),
        fits={a:bind(ROOT/'fits'/f'teacher-student-{a}-v1'/'fit.json') for a in ARMS},
        hypothesis='Unseen query identities may not be the sole source of global failure. Score previously supervised query identities against the exact same1M reference population, without refitting.',
        roster='Union of fitted reference identities in original fit-view0 teacher contexts, excluding anchor-only support. Sort parent positions, select256 evenly spaced positions, independent of outcomes. Freeze IDs/components before truth/projection. This is a post-screen training diagnostic, never confirmation.',
        data='Original stored source embeddings decodedFP32 for exact cosine truth, complete cutoff ties. Model inputs use the original FP32 unit-normalization. Existing1M heldout reference IDs/coordinates unchanged. No predecessor fresh/reserve rows.',
        candidates='Frozen parent and each final P2A native/coordinate/Huber/relative-angle student, both learned levels. Use saved global reference maps, project only256 new queries through the same fixed8192 path.',
        uncertainty='Eight paired final model/level-minus-parent contrasts use99.375% identity-family intervals. All six budgets, zero/inverse tails, source excess, coverage and density are retained. One model seed, selected supervised identities and heldout references; no population transfer or promotion claim.',
        distinguishing='If trained-query global recovery is also worse, unseen query identity alone cannot explain failure. The result still mixes unseen reference placement, cross-context geometry and surrogate constraints; it does not uniquely identify the cause.',
        stopping='One bounded saved-model diagnostic. Exact truth computed in eight atomic32-query pieces; resume only verified pieces under the same roster. No fit or new target optimization.',
        forecast=dict(roster_cpu_seconds=90,truth_cpu_seconds=900,truth_threads=2,projection_gpu_seconds=120,score_cpu_seconds=600,score_threads=2,new_storage_gib=.05,host_truth_gib=24)))
    sources=[__file__,scale_models.__file__,native_detail.__file__,code_learning_screen.__file__,metrics.__file__,truth.__file__,density_curve_score_v4.__file__,map_score.__file__,rank_f64.__file__,public_source.__file__,Path(__file__).with_name('common.py')]
    common=dict(card='P2A',experiment='BDS-P2A-trained-query-diagnostic-v1',registration=REG,sources=sources,category='screen_diagnostic')
    enqueue(spec('trained-query-roster-v1',MODULE+'.trained_query_diagnostic',['roster'],threads=2,memory=6,seconds=90,disk=.01,outputs=[ROSTER],**common))
    enqueue(spec('trained-query-truth-v1',MODULE+'.trained_query_diagnostic',['truth'],threads=2,memory=24,seconds=900,disk=.02,outputs=[TRUTH],**common),dependencies=[dict(path=str(ROSTER),status='complete')])
    job=spec('trained-query-project-v1',MODULE+'.trained_query_diagnostic',['project'],threads=4,memory=10,seconds=120,gpu=True,disk=.01,outputs=[PROJECTION],**common)
    job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'};enqueue(job,dependencies=[dict(path=str(ROSTER),status='complete')])
    enqueue(spec('trained-query-score-v1',MODULE+'.trained_query_diagnostic',['score'],threads=2,memory=8,seconds=600,disk=.01,outputs=[OUT],**common),dependencies=[dict(path=str(TRUTH),status='complete'),dict(path=str(PROJECTION),status='complete')])


def roster():
    from experiments.openalex_scale48_20261024.public_source import Source
    started=time.monotonic();r=read(REG);original=read(checked(r['original']));teacher=read(checked(original['teacher']))
    rows=np.unique(np.concatenate([np.load(checked(a['arrays']))['rows'][1:] for a in teacher['records'] if a['role']=='fit' and a['view']==0]))
    selected=rows[np.linspace(0,len(rows)-1,256,dtype=np.int64)];roles=read(checked(r['roles']))
    source=Source('openalex-denseon');qi=source.arrays('train_2m')[1][selected].astype(np.int64);ri=source.arrays('ref_heldout')[1].astype(np.int64)
    raw=source.vectors('train_2m',selected);unit=source.vectors('train_2m',selected,normalize=True);source.close()
    components=np.load(checked(roles['arrays']['parent_train.components']))[selected]
    FOLDER.mkdir(exist_ok=True);path=FOLDER/'roster.npz';np.savez(path,parent_positions=selected,query_ids=qi,reference_ids=ri,query_components=components,query_raw=raw,query_unit=unit)
    immutable(ROSTER,dict(status='complete',registration=bind(REG),arrays=bind(path),supervised_reference_union=len(rows),query_rows=len(qi),reference_rows=len(ri),
        outcome_access='No new coordinate/truth outcomes before roster freeze.',elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def truth():
    from threadpoolctl import threadpool_limits
    from experiments.openalex_scale48_20261024.public_source import Source
    from experiments.benchmark_20261019 import truth as exact
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    started=time.monotonic();r=read(REG);checked(r['truth_source']);roster=read(ROSTER);a=np.load(checked(roster['arrays']));pieces=[]
    source=Source('openalex-denseon')
    with threadpool_limits(limits=2):
        refs=source.vectors('ref_heldout',np.arange(roster['reference_rows']));source.close()
        for begin in range(0,len(a['query_ids']),32):
            folder=FOLDER/f'truth-part-{begin}';metadata=folder/'truth.json'
            if metadata.exists():meta,arrays=_load_truth_panel(folder);t={**meta,**arrays}
            else:
                t=exact.build_truth(a['query_raw'][begin:begin+32],refs,a['query_ids'][begin:begin+32],a['reference_ids'],'cosine');exact.save_truth(t,folder)
            assert t['query_ids_sha256']==exact.array_sha256(a['query_ids'][begin:begin+32]);assert t['reference_ids_sha256']==exact.array_sha256(a['reference_ids'])
            pieces.append(t);print('truth queries complete',begin+32,flush=True)
        combined={k:pieces[0][k] for k in ['k','metric','backend','distance_arithmetic','tie_policy']}
        combined['query_ids_sha256']=exact.array_sha256(a['query_ids']);combined['reference_ids_sha256']=exact.array_sha256(a['reference_ids']);combined['reference_ids_set_sha256']=exact.array_sha256(np.sort(a['reference_ids']))
        for key in ['ids','weights','eligible_counts','cutoff']:combined[key]=np.concatenate([t[key] for t in pieces])
        combined['offsets']=np.r_[0,np.cumsum(np.concatenate([np.diff(t['offsets']) for t in pieces]))]
        exact.save_truth(combined,FOLDER/'truth')
    immutable(TRUTH,dict(status='complete',registration=bind(REG),roster=bind(ROSTER),truth=bind(FOLDER/'truth/truth.json'),
        atomic_parts=[bind(FOLDER/f'truth-part-{i}/truth.json') for i in range(0,len(a['query_ids']),32)],elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def project():
    import torch
    from . import scale_models as sm,native_detail as nd
    started=time.monotonic();r=read(REG);original=read(checked(r['original']));p=read(checked(original['substrate']));v=read(checked(original['parent_contract']));b=read(checked(v['base']))
    a=np.load(checked(read(ROSTER)['arrays']));x=a['query_unit'];nd.setup(b['umap_vendor_site'])
    state=torch.load(checked(v['model']),map_location='cpu',weights_only=False)['model_state_dict'];native=nd.model_factory('flat',state,p['bound'])(**v['training']);native._init_model(768)
    overview=nd.fixed_forward(native.model.eval(),x);transform=np.load(checked(p['artifacts']['feature-transform']));standard=(x-transform['mean'])/transform['std']
    control=read(checked(original['parent_projection']));path=FOLDER/'parent-query.npy';np.save(path,overview);maps={'parent':dict(query=bind(path),references=control['maps']['parent']['ref_heldout'])}
    for arm in ARMS:
        f=read(checked(r['fits'][arm]));model=sm.ResidualLevels('shared',p['bound']).cuda();model.load_state_dict(torch.load(checked(f['checkpoints']['16384']),map_location='cuda',weights_only=False)['model']);model.eval()
        for level in [1,2]:
            z=overview+sm.forward_fixed(model,standard,level);path=FOLDER/f'{arm}-level{level}-query.npy';np.save(path,z)
            maps[f'{arm}-level{level}']=dict(query=bind(path),references=f['maps']['16384'][str(level)]['ref_heldout'])
        del model
    immutable(PROJECTION,dict(status='complete',registration=bind(REG),roster=bind(ROSTER),maps=maps,elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def score():
    from scipy.stats import spearmanr
    from threadpoolctl import threadpool_limits
    from .code_learning_screen import interval
    from experiments.benchmark_20261019 import metrics
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.scale_explained_20261026 import map_score
    from experiments.openalex_scale48_20261024.public_source import Source
    started=time.monotonic();r=read(REG);a=np.load(checked(read(ROSTER)['arrays']));meta,arrays=_load_truth_panel(checked(read(TRUTH)['truth']).parent);t={**meta,**arrays}
    maps=read(PROJECTION)['maps'];source=Source('openalex-denseon');profiles={};recall={};folder=ROOT/'scores/trained-query-diagnostic-v1'
    with threadpool_limits(limits=2):
        for key,b in maps.items():
            q=np.load(checked(b['query']));ref=np.load(checked(b['references']));s,witness=map_score.global_score(q,ref,a['query_ids'],a['reference_ids'],t,dict(registration=bind(REG),endpoint=key,query_role='supervised_identity_diagnostic'))
            excess,receipt=metrics._top15_source_excess(source.store,source.arrays('ref_heldout')[0],a['query_raw'],s,t['cutoff'],'cosine');s['top15_source_distance_excess']=excess
            saved=map_score.save(folder/key,s);rho=float(spearmanr(t['cutoff'],np.sqrt(s['map_top15_distance_squared'][:,-1])).statistic)
            profiles[key]=dict(**saved,intervals=interval(s['recall'],a['query_components']),zero_intervals=interval((s['recall']==0).astype(float),a['query_components']),
                source_excess=metrics._distance_excess_summary(excess),source_receipt=receipt,witnesses=witness,source_map_radius_spearman=rho if np.isfinite(rho) else None,
                exact_reference_collisions=len(ref)-len(np.unique(ref,axis=0)))
            recall[key]=s['recall'];print(key,profiles[key]['means'],flush=True)
    source.close();contrasts={key:interval(value-recall['parent'],a['query_components'],.05/8) for key,value in recall.items() if key!='parent'}
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),roster=bind(ROSTER),truth=bind(TRUTH),projection=bind(PROJECTION),profiles=profiles,contrasts=contrasts,
        decisions=dict(validity='Pre-outcome supervised-identity roster, complete original-space truth and unchanged global references; saved final models only.',
            mechanism='Tests whether unseen query identities alone explain global failure; unseen reference placement and cross-context geometry remain possible causes.',
            utility='Training diagnostic only; original external decisions/gates unchanged.',promotion='not_assessed'),elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
