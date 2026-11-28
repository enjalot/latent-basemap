"""Fixed fitted/calibration relational readouts for every learning curve."""
from .common import *
from .jobs import spec,enqueue
from . import sources
import numpy as np
import sys,time

REG=ROOT/'registrations/U0-learning-panels-v2.json'


def register():
    from experiments.benchmark_20261019 import truth
    immutable(REG,dict(status='registered',experiment_id='UC-U0-learning-panels-v2',source=bind(__file__),reader=bind(sources.__file__),campaign=bind(ROOT/'campaign.json'),created_utc=now(),
        roles={ds:bind(ROOT/'data'/ds/'roles.json') for ds in ['openalex','monet']},
        repair='Correctsave_truthargumentorder;failedoriginalsretainedandcharged;numericaltruth/pairdefinitionunchanged.',
        question='At common work checkpoints does fixed fitted-panel and excluded-calibration relational error improve, and does panel neighbor recovery agree?',
        panels='For eachspace: first16384rows ofA1Msupport (samequery/referenceIDsatallwidths/sizes) and entire16384calibrationrole(excludedfromgradientupdates). First256rows are diagnosticqueries, exactsource top15 over16384references excludingstableIDself. These are boundedwithin-paneldiagnostics, not global1Mdevelopmentquality.',
        pairs='Allfractionalsource-top15members, plus15uniformnon-neighbor/nonselfnegativesperquery withseed271028. Diagnostic loss is equallyweightedmeanpositiveandnegative binarycrossentropy underthemodelUMAPkernel; fixedtargetlabels do not dependoncurrentmodel. Save per-querypositive/negativeloss andB15/B250/B2000/fractions/inversebudget profiles.',
        controls='Same roles/pairs/FP32inference at everycheckpoint; fittedversuscalibration populations separate; traininggraphobjectivechangeswithsupport are not concealed by this fixedproxy.',
        forecast=dict(cpu_core_hours_bound=5,ram_gib=4,disk_gib_each=.12)))
    for ds in ['openalex','monet']:
        enqueue(spec('06-learning-panels-v2-'+ds,MODULE+'.learning_panels_v2',['build',ds],threads=4,memory=4,seconds=1800,disk=.12,
            outputs=[ROOT/'data'/ds/'learning-panels-v2/complete.json'],card='U0',experiment='UC-U0-learning-panels-v2',registration=REG,sources=[__file__,sources.__file__,truth.__file__],category='preparation'),
            [dict(path=str(ROOT/'reports'/f'reader-{ds}-v1.json'),status='complete')])


def build(ds):
    from experiments.benchmark_20261019.truth import build_truth,save_truth
    t=time.monotonic();r=read(REG);checked(r['source']);s=sources.Source(ds);assert bind(s.role_path)==r['roles'][ds]
    folder=ROOT/'data'/ds/'learning-panels-v2';folder.mkdir(exist_ok=True);records={};rng=np.random.default_rng(271028)
    for name,role_name in [('fitted','train_A_1000000'),('calibration','calibration')]:
        role=s.role(role_name,16384);x=role.materialize();ids=np.asarray(role.ids,dtype=np.int64)
        truth=build_truth(x[:256],x,ids[:256],ids,'cosine',k=15,chunk_rows=4096)
        sub=folder/name;sub.mkdir(exist_ok=True);np.save(sub/'vectors.f32.npy',x);np.save(sub/'ids.npy',ids)
        save_truth(truth,sub/'truth')
        lookup={int(v):i for i,v in enumerate(ids)};pos=np.array([lookup[int(v)] for v in truth['ids']],np.int64)
        qpos=np.repeat(np.arange(256),np.diff(truth['offsets']));neg=[]
        for q in range(256):
            valid=np.ones(len(ids),bool);valid[q]=False;valid[pos[truth['offsets'][q]:truth['offsets'][q+1]]]=False
            neg.append(rng.choice(np.flatnonzero(valid),15,replace=False))
        np.savez(sub/'relations.npz',positive_queries=qpos,positive_positions=pos,positive_weights=truth['weights'],negative_positions=np.asarray(neg))
        records[name]=dict(role=role_name,rows=16384,queries=256,vectors=bind(sub/'vectors.f32.npy'),ids=bind(sub/'ids.npy'),relations=bind(sub/'relations.npz'),truth_directory=str(sub/'truth'),truth_manifest=bind(sub/'truth/truth.json'))
    immutable(folder/'complete.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),roles=bind(s.role_path),dataset=ds,panels=records,
        source_bindings=s.source_bindings,elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    s.close()

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
