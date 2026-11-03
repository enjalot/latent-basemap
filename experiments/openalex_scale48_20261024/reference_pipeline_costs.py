"""Separate measured query-stage work from shared source and fitting prerequisites."""
from .common import *
import csv


METHODS=['micro_source10','queryfermi_source10','querygeometry_source15_r1','querylines8_s2']
NAMES=[f'reference{n}m-N2-fixed512-cold1000-fermi-u65536-s42' for n in [1,4,8]]
NAMES += [f'reference{n}m-N2-fixed512-cold1000-fermi-u65536-s42-portfolio-{arm}-d2'
          for n in [1,4] for arm in ['b0005','b0010']]


def producers():
    result={}
    for path in (ROOT/'jobs').glob('*/receipt.json'):
        receipt=read(path)
        if receipt['status']!='complete':continue
        for output in receipt.get('expected_outputs',[]):
            result.setdefault(str(Path(output)),[]).append((path,receipt))
    return result


def measured(path,index):
    path=Path(path);artifact=read(path);assert artifact['status']=='complete'
    matches=index.get(str(path),[]);assert len(matches)<=1,(path,[str(m[0]) for m in matches])
    record=dict(artifact=bind(path),producer_elapsed_seconds=artifact.get('elapsed_seconds'),
        artifact_fit_seconds=artifact.get('fit_seconds'),artifact_worker_seconds=artifact.get('worker_seconds'))
    if matches:
        p,r=matches[0]
        record.update(job_id=r['id'],scheduler_receipt=bind(p),scheduler_wall_seconds=r['wall_seconds'],
            cpu_seconds=r['cpu_seconds'],gpu_stage_seconds=r['gpu_stage_seconds'],
            peak_sampled_rss_bytes=r['peak_sampled_rss_bytes'],started_utc=r['started_utc'],ended_utc=r['ended_utc'])
    else:record['scheduler_receipt']=None
    return record


def binding_receipt(binding):
    assert bind(binding['path'])==binding
    path=Path(binding['path'])
    receipt=path if path.suffix=='.json' else path.with_suffix('.json')
    if receipt.exists():
        value=read(receipt)
        if receipt!=path:
            coordinates=value.get('coordinates')
            assert isinstance(coordinates,dict) and coordinates['path']==binding['path'] and coordinates['sha256']==binding['sha256']
    else:value={}
    return dict(binding=binding,receipt=bind(receipt) if receipt.exists() else None,producer=value.get('source'),
        declared_elapsed_seconds=value.get('elapsed_seconds'),declared_fit_seconds=value.get('fit_seconds'),
        timer_semantics='Inherited producer fields only; not assumed additive with descendant timers')


def run():
    index=producers();records=[];rows=[]
    for name in NAMES:
        fp=ROOT/'fits'/name/'fit.json';fit=read(fp)
        assert fit['status']=='complete' and not fit['query_interactions']
        assert fit['query_rows_in_affinities']==fit['query_rows_in_repulsion']==0
        assert bind(fit['partition']['path'])==fit['partition']
        partition=read(fit['partition']['path'])
        teacher=partition.get('original_teacher')
        # Adaptive partitions retain their parent partition rather than copying
        # the teacher field; follow only this explicit ancestry.
        visited=set();root_partition=partition
        while teacher is None:
            binding=root_partition.get('parent_partition')
            if binding is None:break
            assert binding['path'] not in visited;visited.add(binding['path'])
            assert bind(binding['path'])==binding;root_partition=read(binding['path'])
            teacher=root_partition.get('original_teacher')
        support=read(teacher['path']).get('training_rows') if teacher else None
        if teacher:assert bind(teacher['path'])==teacher
        stages=[]
        pp=ROOT/'data/reference-only-queries'/name/'complete.json'
        stage=measured(pp,index);assert read(pp)['fit']==bind(fp);stage['stage']='query_preparation';stages.append(stage)
        for method in METHODS:
            path=ROOT/'placements'/name/method/'dev_queries.00000000-4096.json'
            d=read(path);assert d['fit']==bind(fp) and d['bitwise_independent_requests']
            stage=measured(path,index);stage['stage']=method;stages.append(stage)
        keys=[s.get('job_id',s['artifact']['path']) for s in stages];assert len(set(keys))==len(keys)
        timers=[s['producer_elapsed_seconds'] for s in stages];assert all(v is not None and v>=0 for v in timers)
        complete_jobs=all(s['scheduler_receipt'] for s in stages)
        work=sum(timers)
        scheduler_work=sum(s['scheduler_wall_seconds'] for s in stages) if complete_jobs else None
        span=(datetime.fromisoformat(max(s['ended_utc'] for s in stages))-datetime.fromisoformat(min(s['started_utc'] for s in stages))).total_seconds() if complete_jobs else None
        chains=[];current=fp;seen=set()
        while current.exists():
            assert str(current) not in seen;seen.add(str(current));value=read(current)
            if value.get('reference_count')!=fit['reference_count'] or value.get('query_interactions'):break
            chains.append(measured(current,index))
            parent=value.get('parent')
            if not isinstance(parent,dict) or 'path' not in parent:break
            assert bind(parent['path'])==parent;current=Path(parent['path'])
        shared=[]
        if teacher:shared.append(dict(kind='support_teacher',**binding_receipt(teacher)))
        for binding in root_partition.get('initial_coordinates',[]):
            if isinstance(binding,dict) and 'path' in binding:
                shared.append(dict(kind='initial_reference_or_query_placement',**binding_receipt(binding)))
        graph_bindings={}
        for chain in chains:
            value=read(chain['artifact']['path'])
            for key in ['source_graph','local_graph']:
                binding=value.get(key)
                if isinstance(binding,dict) and str(binding.get('path','')).endswith('.json'):
                    graph_bindings[binding['path']]=binding
        for binding in graph_bindings.values():shared.append(dict(kind='source_or_candidate_graph',**binding_receipt(binding)))
        record=dict(name=name,source_support_rows=support,reference_count=fit['reference_count'],
            reference_role=fit['reference_role'],query_count=4096,query_stages=stages,
            query_stage_producer_seconds_sum=work,query_stage_scheduler_seconds_sum=scheduler_work,
            query_stage_elapsed_span_seconds=span,
            query_stage_cpu_seconds_sum=sum(s['cpu_seconds'] for s in stages) if complete_jobs else None,
            query_stage_gpu_seconds_sum=sum(s['gpu_stage_seconds'] for s in stages) if complete_jobs else None,
            batch_throughput_equivalent_ms_per_query=1000*work/4096,
            reference_fit_chain=chains,shared_prerequisites=shared,
            source_anchor_lookup_is_reused=True,isolated_source_anchor_lookup_seconds=None,
            end_to_end_training_and_insertion_cost_complete=False,
            note='Query-stage sum includes validation and independent-request witnesses. Preparation rebuilds map stencils and source Gram features. Original owner routing and exact within-owner source-anchor lookup are reused from frozen artifacts, so the sum is neither end-to-end query latency nor total training cost. The two-sweep line-search producer is counted once; it also emits the one-sweep checkpoint. Span includes historical queue gaps.')
        records.append(record)
        rows.append({k:record[k] for k in ['name','source_support_rows','reference_count','reference_role','query_count',
            'query_stage_producer_seconds_sum','query_stage_scheduler_seconds_sum','query_stage_elapsed_span_seconds',
            'query_stage_cpu_seconds_sum','query_stage_gpu_seconds_sum','batch_throughput_equivalent_ms_per_query',
            'isolated_source_anchor_lookup_seconds','end_to_end_training_and_insertion_cost_complete']})
    folder=ROOT/'delivery';csvpath=folder/'reference-pipeline-costs.csv'
    with csvpath.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# Reference-map insertion costs and their scope','',
        'The measured query stages reuse source owners and source-neighbor anchors. Their time is useful for comparing placement implementations, but it does not measure end-to-end insertion latency. Source-anchor lookup, inherited support learning and initial reference placement remain explicit prerequisites.','',
        '| Map | References | Query-stage producer work | Scheduler work | Batch throughput equivalent |',
        '| --- | ---: | ---: | ---: | ---: |']
    for row in rows:
        label=row['name'].replace('-N2-fixed512-cold1000-fermi-u65536-s42','')
        seconds=row['query_stage_scheduler_seconds_sum']
        lines.append(f"| {label} | {row['reference_count']:,} | {row['query_stage_producer_seconds_sum']:.2f} s | {f'{seconds:.2f} s' if seconds is not None else 'Unavailable'} | {row['batch_throughput_equivalent_ms_per_query']:.2f} ms/query |")
    lines += ['',
        'Each row includes shared preparation, micro placement, occupancy placement, geometric placement, and the two-sweep line search needed for the final predictor. It counts each successful scheduler producer once. Producer work and scheduler work are sums; elapsed span, CPU work and GPU stage time are separate CSV fields. One-sweep and two-sweep outputs share one computation. Dividing a batch total by 4,096 is a throughput equivalent, not a measured single-query response time.','',
        'The JSON retains the reference-fit chain and verified shared-input receipts. Historical source-graph construction includes both reference and query work, so it cannot supply an isolated new-query lookup timer. No missing cost is replaced with zero, and no ancestral timers are added without proving their scopes are disjoint. Exact evaluation truth, scoring and diagnostic metrics are evaluation overhead.','',
        'Tile loading counts the reference candidates available to a view or a restricted search. It does not include source vectors, owner routing or source-neighbor lookup needed to insert a new query. The reported recall is map-space recovery after source-informed insertion; it is not evidence that the map alone replaces a source-space nearest-neighbor index.','',
        '[Stage data](reference-pipeline-costs.csv). The reference populations here use the existing 2M-support nested hierarchy; they are separate from the matched actual 2M/4M direct-512 transfer now running.','']
    doc=folder/'reference-pipeline-costs.md';doc.write_text('\n'.join(lines))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    path=ROOT/'reports/reference-pipeline-costs'/(stamp+'.json')
    immutable(path,dict(status='complete',records=records,artifacts=[bind(doc),bind(csvpath)],
        source=bind(Path(__file__)),no_new_numeric_experiments=True,observed_utc=now()))
    write(ROOT/'reports/reference-pipeline-costs-latest.json',dict(report=bind(path)))
    print(json.dumps(dict(report=str(path),maps=len(records),complete_end_to_end_costs=0,
        query_stage_work_seconds=[r['query_stage_producer_seconds_sum'] for r in records])))


if __name__=='__main__':run()
