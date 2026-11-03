"""Matched frozen-support insertion and occupancy screens before larger panels."""
from .common import *
from .stage_benchmarks import job
from .support_context import features
import copy


def run():
    conditions=read(ROOT/'registrations/support-atlas-scale-v1.json')['conditions']
    names=[f'support{m//1000000}m-N2-metis{k}-s42-cold1000-s42' for m,k in conditions]
    teachers=[x for name in names for x in [name,name.replace('-cold1000-s42','-cold1000-fermi-u65536-s42')]]
    rp=ROOT/'registrations/support-insertion-v1.json'
    immutable(rp,dict(status='registered',created_utc=now(),teachers=teachers,
        methods=['mean1','micro_source10','world_bce256_f32'],
        screen='All4096 dev queries versus held-out1M independent references, same identities at actual2M/4M support.',
        geometry=bind(ROOT/'registrations/support-atlas-scale-v1.json'),
        occupancy='Same qualified reference-only fixed-cardinality surrogate applied only to training support.65536updates,batch128at2M/256at4M,4.194304anchor passes,oneparticle-radius trust region.',
        insertion='Frozen training support. Exact15 source anchors choose owner by majority. Mean1, qualified10% source microchart, and canonical256-step BCE with explicitly auditedFP32 teacher export. No query/reference cooptimization.',
        source_gram='Reuse reviewed2M stencil features; recompute4M exact-anchor centered sourceGrams with qualified fixedCUDA256 shape.',
        scaleup_rule='After paired heldout1M screen, promote non-dominated methods byB15/B250/B2000 and source-distance excess to projection1M/2M/4M/8M. Retain recall failures; no single-score composite.',
        unusual_idea=read(ROOT/'registrations/support-atlas-scale-v1.json')['unusual_idea'],
        protected_roles_opened=False))
    for role,n in [('dev_queries',4096),('ref_heldout',1000000)]:
        path=features(4000000,role,0,n)
        job('support4m-source-gram-'+role,[PYTHON,'-m',MODULE+'.support_gram',role,0,n],
            gpu=True,seconds=1200,threads=4,memory=16,disk=.5,outputs=[path],
            dependencies=[ROOT/'anchors-4m/openalex-denseon'/f'{role}.json'],priority=32)
        assert features(2000000,role,0,n).exists()
    for (m,k),name in zip(conditions,names):
        fp=ROOT/'fits'/name/'fit.json';occname=name.replace('-cold1000-s42','-cold1000-fermi-u65536-s42')
        occ=copy.deepcopy(read(ROOT/'registrations/round01-reference-occupancy-1m-v1.json'))
        occ.update(name=occname,parent=str(fp),batch=128 if m==2000000 else 256,
            panel=f'training-support-{m}',decision=bind(rp),created_utc=now())
        op=ROOT/'registrations'/(occname+'.json');immutable(op,occ)
        job(occname+'-fit',[PYTHON,'-m',MODULE+'.support_occupancy',op],
            gpu=True,fit=True,seconds=1500,threads=4,memory=28 if m==2000000 else 36,disk=.2,
            outputs=[ROOT/'fits'/occname/'fit.json'],dependencies=[fp],priority=29)
        for teacher in [name,occname]:
            f=ROOT/'fits'/teacher/'fit.json';coarse=ROOT/'partitions'/f'support{m//1000000}m-N2-metis{k}-s42/coarse-parent.json'
            prep=ROOT/'data/microcharts'/teacher/'complete.json'
            job(teacher+'-micro-prepare',[PYTHON,'-m',MODULE+'.support_microchart','prepare',teacher],
                seconds=900,threads=4,memory=8,disk=.06,outputs=[prep],dependencies=[f,coarse],priority=35)
            for method in ['mean1','micro_source10','world_bce256_f32']:
                outputs=[]
                for role,n in [('dev_queries',4096),('ref_heldout',1000000)]:
                    output=ROOT/'placements'/teacher/method/f'{role}.00000000-{n}.json';outputs.append(output)
                    deps=[f,coarse]
                    if method=='micro_source10':deps += [prep,features(m,role,0,n)]
                    module='support_microchart' if method=='micro_source10' else 'support_insert'
                    job(teacher+'-'+method+'-'+role,[PYTHON,'-m',MODULE+'.'+module,teacher,method,role,0,n],
                        gpu=method.startswith('world'),seconds=1800 if n>4096 else 180,threads=4,memory=12,disk=.03,
                        outputs=[output],dependencies=deps,priority=36)
                score=ROOT/'scale-scores'/teacher/method/'heldout-1000000/summary.json'
                job(teacher+'-'+method+'-score-heldout',[PYTHON,'-m',MODULE+'.support_score',teacher,method,'heldout-1000000'],
                    gpu=True,seconds=300,threads=4,memory=12,disk=.05,outputs=[score],dependencies=outputs,priority=22)


if __name__=='__main__':run()
