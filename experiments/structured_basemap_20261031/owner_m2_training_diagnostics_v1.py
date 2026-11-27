"""M2 original graph cuts/exposure and saved canonical training-pair diagnostics."""
from pathlib import Path
import sys,time,traceback,math
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_m1_cohorts_v1 import array
from .owner_r4_truth_v1 import bundle
from .owner_r4_assets_v1 import save_array


def main(path):
    import torch
    from .owner_m2_events_v1 import event,tables
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);start=time.monotonic();guard=threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1)
    try:
        source=read(spec['source_result'])['result'];books=read(spec['books_result'])['result'];fit=read(spec['fit_result'])['result'];projection=read(spec['projection_result'])['result'];a=array(source['graph']['a']);b=array(source['graph']['b']);weight=array(source['graph']['weight']).astype(np.float64);n=len(array(source['roles']['train']['ids']));total=math.fsum(weight);checkpoint=torch.load(checked(fit['latest']),map_location='cpu',weights_only=False)
        if checkpoint['updates']!=65536 or checkpoint['scientific']!=spec['scientific']:raise ValueError('OriginalcompleteM2checkpointrequired')
        edge_seen=np.asarray(checkpoint['edge_seen']);vertex_counts=np.asarray(checkpoint['vertex_counts']);prefix_counts=np.asarray(checkpoint['prefix_counts']);stats=checkpoint['stats'];del checkpoint
        if sum(int(x) for x in prefix_counts)!=65536*1024 or int(vertex_counts.sum())!=2*65536*1024:raise AssertionError('Full acceptedpositivecountermismatch')
        cuts={};exposure={};rq_paths=None;eligible_sets={};event_panels={}
        for router in ('RQ','URT'):
            paths=array(books['routes'][router]['train']['paths']);active=array(books['registries'][router]['active']);cuts[router]={}
            for l in range(3):
                same=paths[a,l]==paths[b,l];eligible=same&active[paths[a,l]];endpoints=np.zeros(n,bool);endpoints[a[eligible]]=True;endpoints[b[eligible]]=True;pernode_weight=np.bincount(paths[a[eligible],l],weights=weight[eligible],minlength=len(active));pernode_edges=np.bincount(paths[a[eligible],l],minlength=len(active));f=out/'retained'/f'{router}-L{l+1}';f.mkdir();write(f/'graph.json',bundle(f/'graph.npz',dict(active=active,pernode_original_weight=pernode_weight,pernode_original_edge_count=pernode_edges,positive_eligible_endpoints=endpoints)))
                cuts[router][str(l+1)]=dict(original_undirected_edges=len(a),original_weight=total,raw_same_prefix_edges=int(same.sum()),raw_same_prefix_weight=math.fsum(weight[same]),cut_edges=int((~same).sum()),cut_weight=math.fsum(weight[~same]),active_eligible_edges=int(eligible.sum()),active_eligible_weight=math.fsum(weight[eligible]),positive_eligible_endpoints=int(endpoints.sum()),active_members=int(active[paths[:,l]].sum()),arrays=bind(f/'graph.json'),scope='Originalfixedi<jedgeweights, rawprefixcut separatefrominactivecellomission. No nearestneighbortruth proxy.')
                if router=='RQ':
                    declared=array(books['eligible'][str(l+1)]['edges']);expected=np.flatnonzero(eligible)
                    if not np.array_equal(declared,expected):raise AssertionError('Originaleligibleedgelistchanged')
                    if np.any(edge_seen[l,~eligible]):raise AssertionError('Supervisededgeoutsideactiveprefix')
                    seen=vertex_counts[l]>0;seen_arrays=save_array(f/'actually-seen-positive.npy',seen);node_members=np.bincount(paths[:,l],minlength=len(active));node_eligible=np.bincount(paths[endpoints,l],minlength=len(active));node_seen=np.bincount(paths[endpoints&seen,l],minlength=len(active));write(f/'exposure.json',bundle(f/'exposure.npz',dict(members=node_members,positive_eligible=node_eligible,seen_positive_eligible=node_seen,prefix_positive_occurrences=prefix_counts)))
                    exposure[str(l+1)]=dict(positive_endpoint_occurrences=int(vertex_counts[l].sum()),seen_positive_records=int(seen.sum()),seen_positive_eligible=int((seen&endpoints).sum()),eligible_positive_records=int(endpoints.sum()),fraction_seen_positive_eligible=float((seen&endpoints).sum()/endpoints.sum()) if endpoints.any() else None,distinct_original_edges_seen=int(edge_seen[l].sum()),original_weight_seen=math.fsum(weight[edge_seen[l]]),source_fit_summary=fit['exposures'][str(l+1)],seen=seen_arrays,pernode=bind(f/'exposure.json'))
                    eligible_sets[l]=eligible.copy();ei=array(books['eligible'][str(l+1)]['edges']);cdf=array(books['eligible'][str(l+1)]['cdf']);postings,offsets,inverse=tables(paths[:,l]);panels=[]
                    for boundary in (1,32768,65536):
                        counter=l if boundary==1 else ((boundary-1-l)//3)*3+l
                        left,right,prefix,edges,attempts=event(counter,a,b,ei,cdf,paths[:,l],postings,offsets,inverse);panels.append(dict(counter=counter,left=left,right=right,prefix=prefix,edges=edges,attempts=int(attempts)))
                    event_panels[l]=panels
            if router=='RQ':rq_paths=paths.copy()
        h=array(books['normalized']['train']['h']);root=array(books['normalized']['train']['root']);pair_records={};input_equal=np.empty(len(a),bool)
        for first in range(0,len(a),131072):
            sl=slice(first,first+131072);input_equal[sl]=np.all(h[a[sl]]==h[b[sl]],axis=1)&np.all(root[a[sl]]==root[b[sl]],axis=1)
        for name,role in projection['coordinates'].items():
            y=array(role['train']);by_level={}
            for l in range(3):
                eligible=eligible_sets[l];zero=np.zeros(len(a),bool)
                for first in range(0,len(a),131072):
                    sl=slice(first,first+131072);zero[sl]=np.all(y[a[sl],l]==y[b[sl],l],axis=1)&eligible[sl]
                samples=[]
                for panel in event_panels[l]:
                    left,right=panel['left'],panel['right'];same=np.all(y[left,l]==y[right,l],axis=1);inp=np.all(h[left]==h[right],axis=1)&np.all(root[left]==root[right],axis=1);distance=np.sqrt(np.sum((y[left,l].astype(np.float64)-y[right,l].astype(np.float64))**2,axis=1));f=out/'retained'/name/f'L{l+1}-event{panel["counter"]}';f.mkdir(parents=True);write(f/'pairs.json',bundle(f/'pairs.npz',dict(left=left,right=right,prefix=panel['prefix'],original_positive_edges=panel['edges'],coordinate_equal=same,composite_input_equal=inp,canonical_distance=distance)));samples.append(dict(counter=panel['counter'],positive_pairs=1024,negative_pairs=9216,zero_positive_pairs=int(same[:1024].sum()),zero_negative_pairs=int(same[1024:].sum()),input_equal_positive=int(inp[:1024].sum()),input_equal_negative=int(inp[1024:].sum()),arrays=bind(f/'pairs.json')))
                by_level[str(l+1)]=dict(all_original_active_positive_edges=int(eligible.sum()),exact_zero_positive_edges=int(zero.sum()),exact_zero_positive_weight=math.fsum(weight[zero]),composite_input_equal_positive_edges=int((input_equal&eligible).sum()),zero_output_despite_distinct_composite_input=int((zero&~input_equal).sum()),event_panels=samples,scope='CanonicalsavedFP32selectedcheckpointoutputs; positivegraphcomplete, negativefirst/half/finaloriginalcounterpanels only. This is not actual intermediate training-forwardzero frequency. No inactive-rootplaceholder counted as head output.')
            pair_records[name]=by_level;write(out/'progress.json',dict(completed=list(pair_records),elapsed_seconds=time.monotonic()-start))
        write(out/'result.json',dict(status='complete',result=dict(routing_graph_cuts=cuts,training_exposure=exposure,accepted_training_statistics=stats,zero_pair_diagnostics=pair_records,scientific=spec['scientific'],source=bind(spec['source_result']),fit=bind(spec['fit_result']),projection=bind(spec['projection_result']),scope='MandatoryoriginalM2 cuts/exposure andzero-pairdiagnostics fromcomplete65536fit/savedquarter-finalcoordinates. Sourcegraphweightsunaltered. Allcleanquery/referencefamiliesareunseenbydeclaredtraining; no invented seen-devsubgroup, no primarygatechange orfamilyrejection.'),elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise
if __name__=='__main__':main(sys.argv[1])
