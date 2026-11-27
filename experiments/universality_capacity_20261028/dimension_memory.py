"""Measured host-memory admission for the two still-unstarted 16D fits."""
from .common import *
from .jobs import enqueue
from .scheduler import admission_lock,alive
import copy

REG=ROOT/'registrations/operations-dimension-memory-v41.json'


def register():
    assert not REG.exists();evidence=[];peaks=[];mapping={};pending=[]
    for ds in ['monet','openalex']:
        p=ROOT/'jobs'/f'10-fit-{ds}-A4000000-w1024-d2-s42/receipt.json';r=read(p)
        assert r['status']=='complete' and r['returncode']==0
        peaks.append(r['peak_sampled_rss_bytes']);evidence.append(bind(p))
        old=f'11d-fit-{ds}-A4000000-w1024-d16-s42-ramgraph-v4';new=f'11e-fit-{ds}-A4000000-w1024-d16-s42-memory-v5';mapping[old]=new
        mapping[f'20h-archive-{ds}-A4000000-w1024-d16-s42-ramgraph-v4']=f'20j-archive-{ds}-A4000000-w1024-d16-s42-memory-v5'
    bound=1.5*max(peaks)+4*GIB+4*GIB
    assert bound<32*GIB
    with admission_lock(ROOT):
        for old,new in mapping.items():
            q=read(ROOT/'queue'/(old+'.json'));s=read(checked(q['spec']));folder=ROOT/'jobs'/old
            assert not (folder/'receipt.json').exists()
            state=read(folder/'state.json') if (folder/'state.json').exists() else {}
            assert state.get('status') in [None,'deferred'] and not alive(state.get('child',{})) and not alive(state.get('controller',{}))
            assert not (ROOT/'specs'/(new+'.job.json')).exists();pending.append((old,new,q,s))
        immutable(REG,dict(status='registered',experiment_id='UC-operations-dimension-memory-v41',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),
            parent=bind(ROOT/'registrations/operations-graph-ram-activation-v27.json'),basis=evidence,measured_small4M_peak_rss_bytes=peaks,
            resource_revision=dict(old_host_gib=68,new_host_gib=32,empirical_forecast_bytes=bound,formula='1.5 times the larger measured completed4M small2D peak RSS, plus the full4GiB sealed graph restoration bound, plus4GiB dimension/observation/transient allowance.'),
            scope='The4M support, small body, source reader, observer, exposure and optimizer-state paths are shared. The extra14 output coordinates require224MB for a hypothetical full4M FP32 output buffer, and the head adds14350 parameters. The extra4GiB allowance exceeds these dimension-specific additions. This empirical reservation is not a proof of maximum RSS; ordinary per-job and aggregate enforcement still stops an overrun.',
            purpose='Permit independent CPU density evaluation beside the remaining GPU fits under the unchanged96GiB aggregate limit. No job currently executing is changed.',
            unchanged='All scientific source bytes, graph hashes, roles, initialization, sample policy, work, output paths, GPU/CPU/time/disk bounds and fit/work cutoffs are unchanged. Only never-admitted fit host reservations and their execution identities change; archive dependencies follow the replacements.',
            stopping='Fail closed on stale prior state, an already started fit, changed source bytes, resource overrun or ordinary campaign limits. No automatic memory-cap escalation or retraining.',
            mapping=mapping,prior_specs=[q['spec'] for old,new,q,s in pending],new_gpu_hours=0,new_numerical_fits=0))
        for old,new,q,s in pending:
            replacement=copy.deepcopy(s);replacement.update(id=new,registration=bind(REG))
            replacement['source_bindings'].append(bind(__file__))
            if s['is_fit']:
                assert s['memory_gib']==68;replacement['memory_gib']=32
                replacement['argv']=[new if v==old else v for v in s['argv']]
                replacement['expected_outputs']=[v.replace(old,new) for v in s['expected_outputs']]
            deps=copy.deepcopy(q['dependencies'])
            for d in deps:
                for before,after in mapping.items():d['path']=d['path'].replace('/jobs/'+before+'/', '/jobs/'+after+'/')
            folder=ROOT/'jobs'/old;immutable(folder/'spec.json',s)
            state=read(folder/'state.json') if (folder/'state.json').exists() else dict(id=old,spec=s)
            write(folder/'state.json',dict(state,status='superseded',replacement=new,updated_utc=now()))
            immutable(folder/'receipt.json',dict(id=old,status='superseded',registration=bind(REG),replacement=new,cpu_seconds=0.,gpu_stage_seconds=0.,wall_seconds=0.,elapsed_seconds=0.,completed_utc=now(),reason='Never numerically admitted. Refine host-memory reservation from measured completed matching-body fits; preserve scientific execution.'))
            enqueue(replacement,deps)
    immutable(ROOT/'accounting/dimension-memory-preparation-v41.json',dict(id='dimension-memory-preparation-v41',category='preparation',card='U4',cpu_seconds=30,gpu_stage_seconds=0,created_utc=now()))


if __name__=='__main__':register()
