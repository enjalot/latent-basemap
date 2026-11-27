"""One frozen65536 paired-family bootstrap stream for all R1 maps and own-code diagnostic."""
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_r4_profiles_v1 import unbundle
from . import p1_uncertainty_v2 as uncertainty


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    begun=time.monotonic();guard=threadpool_limits(1);samples={}
    try:
        scoring=read(checked(spec['scoring']));cached=read(spec['source_cache_result'])['result']
        if len(scoring['absolute_blocks'])!=94 or len(scoring['relative_blocks'])!=18:raise ValueError('Frozen R1 multiplicity required')
        panels={}
        for panel in scoring['panels']:
            role='fitted_A' if panel['id']=='fitted' else 'dev';n=panel['queries']
            panels[panel['id']]=dict(query_ids=np.load(checked(cached['roles'][role]['ids']),allow_pickle=False)[:n],families=np.load(checked(cached['roles'][role]['families']),allow_pickle=False)[:n])
        inputs={};unresolved={};point={};values={};costs={}
        for panel,p in spec['profile_results'].items():
            result=read(p)['result'];inputs.update(result['profiles']);unresolved.update(result['unresolved'])
        for ident,record in inputs.items():
            profile=unbundle(record['profile']);values[ident]={k:profile[k] for k in ('coverage','recall','eligible_reference_count')}
            point[ident]=uncertainty.profile_statistics(values[ident])[0];costs[ident]=0.
            samples[ident]=np.lib.format.open_memmap(out/'retained'/(ident+'-statistics.npy'),mode='w+',dtype=np.float64,shape=(65536,16))
        diagnostic=read(spec['code_diagnostic_result'])['result']
        half=unbundle(diagnostic['states']['40960']['profile']);full=unbundle(diagnostic['states']['81920']['profile'])
        if not np.array_equal(half['query_ids'],panels['unseen_fitted']['query_ids']) or not np.array_equal(full['query_ids'],half['query_ids']):
            raise ValueError('Own-code shared query stratum differs')
        diagnostic_values=full['values']-half['values']
        diagnostic_point=diagnostic_values.mean(axis=0)
        diagnostic_samples=np.lib.format.open_memmap(out/'retained/own-code-statistics.npy',mode='w+',dtype=np.float64,shape=(65536,4))
        stream=uncertainty.FamilyDraws(panels,batch_rows=256)
        for start,counts in stream.batches():
            n=len(counts['clean'])
            diagnostic_samples[start:start+n]=np.asarray(counts['unseen_fitted'],np.float64)@diagnostic_values/512
            for ident,profile in values.items():
                panel=ident.rsplit('--',1)[1];t=time.monotonic();samples[ident][start:start+n]=uncertainty.profile_statistics(profile,counts[panel]);costs[ident]+=time.monotonic()-t
            if (start+n)%8192==0:write(out/'progress.json',dict(completed_resamples=start+n,required_resamples=65536,profiles=len(values),elapsed_seconds=time.monotonic()-begun))
        if stream.generated!=65536:raise ValueError('All registered attempted resamples required')
        for value in samples.values():value.flush()
        diagnostic_samples.flush()
        contrasts={v['id']:v for v in scoring['contrasts']};absolute={};relative={}
        relative_by_absolute={v['denominator_block']:v for v in scoring['relative_blocks']}
        for block in scoring['absolute_blocks']:
            if 'diagnostic' in block:
                if block['id']!='R1-own-code-unseen-full-minus-half':raise ValueError('Unknown own-code block')
                absolute[block['id']]=dict(uncertainty.simultaneous_interval(diagnostic_point,diagnostic_samples,block_count=94),
                    endpoints_named=block['endpoints'],replicates=bind(out/'retained/own-code-statistics.npy'),diagnostic=bind(spec['code_diagnostic_result']))
                continue
            contrast=contrasts[block['contrast']];panel=block['panel'];ident=block['id']
            candidate=contrast['candidate']+'--'+panel;control=contrast['control']+'--'+panel
            if candidate not in values or control not in values:
                absolute[ident]=dict(status='unresolved',reason='A fixed map state lacks complete qualification/timing.',missing=[v for v in (candidate,control) if v not in values],allocation='Fixed94absolute/18relative allocation unchanged.')
                if ident in relative_by_absolute:relative[relative_by_absolute[ident]['id']]=dict(absolute[ident])
                continue
            point_absolute=uncertainty.absolute_statistics(point[candidate][None,:],point[control][None,:])[0]
            replicates=uncertainty.absolute_statistics(samples[candidate],samples[control])
            destination=out/'retained'/(ident+'-absolute.npy');np.save(destination,replicates,allow_pickle=False)
            result=uncertainty.simultaneous_interval(point_absolute,replicates,block_count=94)
            absolute[ident]=dict(result,replicates=bind(destination),candidate=inputs[candidate],control=inputs[control])
            if ident in relative_by_absolute:
                relative[relative_by_absolute[ident]['id']]=uncertainty.relative_interval(point_absolute,replicates,result,block_count=18,absolute_block_count=94)
        statistics={ident:dict(point=point[ident].tolist(),replicates=bind(out/'retained'/(ident+'-statistics.npy')),seconds=costs[ident]) for ident in values}
        write(out/'result.json',dict(status='complete',result=dict(scoring=spec['scoring'],draws=stream.record(),absolute=absolute,relative=relative,profile_statistics=statistics,
            unresolved_profiles=unresolved,elapsed_seconds=time.monotonic()-begun,
            interpretation='Exploratory conditional uncertainty on fixed fits and exposed development families. Not independent training replication, confirmation or promotion. Claims require independent review.')))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-begun));raise
    finally:
        for value in samples.values():value.flush();value._mmap.close()
        if 'diagnostic_samples' in locals():diagnostic_samples.flush();diagnostic_samples._mmap.close()

if __name__=='__main__':main(sys.argv[1])
