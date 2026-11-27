"""Measured cold-process and warm local embedding-to-response costs."""
from .common import *
from .jobs import enqueue,spec
from . import request_cost_core as core,composition_routing,fresh_routing
from . import replication_queries,fresh_source_batches
import gc
import http.server
import numpy as np
import sys
import threading
import time
import urllib.request

REG=ROOT/'registrations/local-request-costs-v1.json'
BASE=ROOT/'costs/local-request-v1'
QUAL=ROOT/'reports/local-request-qualification-v1.json'
REPORT=ROOT/'reports/local-request-costs-v1.json'
CASES=['native','density']


def load(b):return np.load(checked(b),mmap_mode='r')


def sources():
    return [bind(__file__),bind(core.__file__),bind(fresh_source_batches.__file__),
        *replication_queries.sources(),*composition_routing.sources(),
        bind(core.anchors4m.__file__),bind(core.reconstruction_weights.__file__)]


def register():
    reg=read(composition_routing.REG)
    c=next(v for v in reg['cases'] if v['key']=='support4m-ref4m')
    rng=np.random.default_rng(20261026)
    # Latency identities are sampled without quality or routing outcomes.
    warm=rng.choice(4096,64,replace=False).tolist()
    cases={}
    for name in CASES:
        fit=c['native_fit'] if name=='native' else c['fit'];f=read(checked(fit));model=f['name'] if 'name' in f else Path(fit['path']).parent.name
        def placement(method):return bind(PRIOR/'placements'/model/method/'dev_queries.00000000-4096.json')
        controls={k:placement(v) for k,v in dict(micro='micro_source10',fermi='queryfermi_source10',
            geometry='querygeometry_source15_r1',lines2='querylines8_s2').items()}
        controls['halving']=c['controls']['native_halving'] if name=='native' else bind(ROOT/'placements/density-halving/support4m-ref4m/receipt.json')
        cases[name]=dict(fit=fit,preparation=bind(PRIOR/'data/reference-only-queries'/model/'complete.json'),
            controls=controls,route_controls=c['source_routes'] if name=='native' else bind(ROOT/'routing/composition/support4m-ref4m/routes.json'))
    immutable(REG,dict(status='registered',sources=sources(),source=bind(__file__),cases=cases,context=c,
        development_prices=bind(fresh_routing.PRICES),source_batch_recovery=bind(fresh_source_batches.REG),
        query_rows=warm,qualification_rows=[0,819,2048,3153,4095],repetitions=3,
        treatment='Same halving and frozen all-development crossfit195 price on native and density maps. No learned router promotion after its failed quality gate.',
        protocol='Three new worker processes per map. Record module initialization, source/index startup and the first complete request. Then64 fixed queries twice in opposite order; rotate the first order by repetition. Send raw768D FP32 embeddings and a stable ID through an actual localhost HTTP POST; time until response bytes are received and parsed. The service performs all source lookup, placement, routing, pread tile ranges, complete-union ranking and JSON serialization.',
        caching='Training4M index resident on GPU. Source-owner vectors and placement trees each use a16-owner LRU. No application cache exists at process start; OS page cache is not flushed. Cold means process-cold, not storage-cold. Warm means initialized service under this declared finite-cache workload, not every owner in cache.',
        tile_format='Lossless28-byte records: signed64-bit stable ID, two FP64 coordinates, signed32-bit reference position. One actual file pread per exact-cover node. Tile-budget request counts are logical tile requests and are distinct from the single embedding-to-answer HTTP POST.',
        qualification='Each map replays saved development anchors, source weights, preparation arrays, every placement stage and optional95/98 route unions on5 fixed rows. Full-union ranking is checked against the canonical FP64 map-distance function, including ties. All4M tile records replay original IDs and coordinates. Both repeated warm responses and all repetitions must be identical.',
        scope='Local single-machine embedding-to-JSON latency. Excludes text embedding generation, wide-area transport and browser rendering; no wall-clock or network claim is made for those stages. Startup includes source integrity checks. Offline fit/graph construction is separately inventoried, never silently treated as zero.',
        reporting='Keep all requests, failures, stage times, payloads, cache hits/misses, active jobs and resource receipts. Median/p95/p99 are descriptive for64 identities and3 repeated processes; p99 is not a service SLA. Report paired identity timing differences without a universal complexity claim.',registered_utc=now()))
    for name in CASES:
        enqueue(spec('local-request-tiles-'+name+'-v1',MODULE+'.request_costs',['build',name],
            threads=2,memory=8,seconds=600,disk=.2,outputs=[BASE/name/'tiles.json']),
            dependencies=[{**bind(REG),'status':'registered'}])
    enqueue(spec('local-request-qualification-v1',MODULE+'.request_costs',['qualify'],threads=4,memory=24,
        seconds=1800,gpu=True,disk=.05,outputs=[QUAL]),dependencies=[
            *[dict(path=str(BASE/n/'tiles.json'),status='complete') for n in CASES],
            dict(path=str(fresh_source_batches.parent.BASE/'development-replay.json'),status='passed')])
    for repeat in range(3):
        for name in (CASES if repeat%2==0 else CASES[::-1]):
            enqueue(spec(f'local-request-r{repeat}-{name}-v1',MODULE+'.request_costs',['run',name,repeat],
                threads=4,memory=24,seconds=1800,gpu=True,disk=.03,outputs=[BASE/name/f'repeat{repeat}.json']),
                dependencies=[dict(path=str(QUAL),status='passed')])
    enqueue(spec('local-request-cost-report-v1',MODULE+'.request_costs',['report'],threads=1,memory=2,
        seconds=300,disk=.02,outputs=[REPORT]),dependencies=[dict(path=str(BASE/name/f'repeat{r}.json'),status='complete')
            for name in CASES for r in range(3)])


def validate():
    reg=read(REG);assert reg['sources']==sources() and reg['source']==bind(__file__)
    checked(reg['source_batch_recovery']);return reg


def context(name,with_tiles=True):
    reg=validate();c=reg['context'];case=reg['cases'][name]
    fit=read(checked(case['fit']));p=read(checked(fit['partition']));n=fit['reference_count']
    assert n==4000000 and fit['partition']==c['inputs']['reference_partition']
    if name=='native':
        _,fine=composition_routing.old_index(c['native_index'])
        _,coarse=composition_routing.old_index(c['native_coarse_index'])
    else:
        idx=read(checked(read(checked(case['route_controls']))['index']))
        def restore(label):
            d=idx['records'][label];a={k:load(v) for k,v in d['arrays'].items()}
            return dict(a,nodes=d['nodes'],tree=core.routing.bulk.tree_state(d['nodes'],a['populations']))
        fine,coarse=restore('fine'),restore('coarse')
    owner=load(p['owner']);ids=load(p['ids'])
    np.testing.assert_array_equal(ids[n:],load(c['inputs']['anchor_query_ids']))
    price=read(checked(reg['development_prices']))['prices'][name]['crossfit195']['price']
    result=dict(name=name,reg=reg,case=case,n=n,world=load(fit['coordinates']),partition=p,
        owner=owner,ids=ids,training_owner=load(c['inputs']['training_owner']),fine=fine,coarse=coarse,price=price)
    if with_tiles:
        tile=read(BASE/name/'tiles.json');assert tile['status']=='complete' and tile['registration']==bind(REG)
        assert tile['fit']==case['fit']
        result.update(tile_path=checked(tile['records']),ranges=load(tile['ranges']))
    return result


def build(name):
    start=time.perf_counter();cpu=time.process_time();c=context(name,False)
    n=c['n'];fine=c['fine'];tree=fine['tree'];cell=fine['reference_cell']
    leaf_order=np.argsort(tree['tin'][tree['leaf_nodes']],kind='stable')
    leaf_rank=np.empty(len(leaf_order),np.int32);leaf_rank[leaf_order]=np.arange(len(leaf_order))
    order=np.argsort(leaf_rank[cell],kind='stable')
    sizes=fine['populations'][leaf_order];starts=np.r_[0,np.cumsum(sizes)]
    tin=tree['tin'][tree['leaf_nodes'][leaf_order]]
    lo=np.searchsorted(tin,tree['tin']);hi=np.searchsorted(tin,tree['tout'])
    ranges=np.c_[starts[lo],starts[hi]-starts[lo]].astype(np.int64)
    np.testing.assert_array_equal(ranges[:,1],tree['counts'])
    folder=BASE/name;folder.mkdir(parents=True,exist_ok=True)
    path=folder/'tiles.lossless28.bin';assert not path.exists()
    with path.open('wb') as f:
        for first in range(0,n,65536):
            rows=order[first:first+65536];v=np.empty(len(rows),dtype=core.RECORD)
            v['id']=c['ids'][rows];v['x']=c['world'][rows,0];v['y']=c['world'][rows,1];v['position']=rows
            f.write(v.tobytes())
        f.flush();os.fsync(f.fileno())
    stored=np.memmap(path,mode='r',dtype=core.RECORD)
    for first in range(0,n,65536):
        a=stored[first:first+65536];rows=order[first:first+65536]
        np.testing.assert_array_equal(a['position'],rows)
        np.testing.assert_array_equal(a['id'],c['ids'][rows])
        np.testing.assert_array_equal(np.c_[a['x'],a['y']],c['world'][rows])
    rp=folder/'ranges.npy';assert not rp.exists();np.save(rp,ranges)
    immutable(folder/'tiles.json',dict(status='complete',registration=bind(REG),fit=c['case']['fit'],
        records=bind(path),ranges=bind(rp),references=n,record_bytes=core.RECORD.itemsize,
        all_reference_records_bitwise_replayed=True,all_node_counts_replayed=True,
        bytes=path.stat().st_size,CPU_seconds=time.process_time()-cpu,
        elapsed_seconds=time.perf_counter()-start,completed_utc=now()))


def expected(c):
    reg=c['reg'];case=c['case']
    source=reg['context'];weights=read(checked(source['source_weights']))
    prep=read(checked(case['preparation']));fit=read(checked(case['fit']))
    routes=read(checked(case['route_controls']))
    return dict(training_anchors=load(source['inputs']['anchors']),reference_anchors=load(fit['query_source15']),
        training_gram=load(weights['arrays']['gram']),weights=load(weights['arrays']['weights']),
        diagnostics=load(weights['arrays']['diagnostics']),arrays={k:load(b) for k,b in prep['arrays'].items()},
        placements={k:load(read(checked(b))['coordinates']) for k,b in case['controls'].items()},
        routes={a:{k:load(routes['arms'][a][k]) for k in ['loaded_leaves','request_count','loaded_references','selected_score_mass']}
            for a in ['bulk12_replay','optional_mass095','optional_mass098']})


def check_witness(c,row,w,e):
    from experiments.benchmark_20261019 import metrics
    for field in ['training_anchors','reference_anchors','training_gram','weights','diagnostics']:
        np.testing.assert_array_equal(w[field],e[field][row])
    assert w['owner']==c['owner'][c['n']+row]
    for k,v in w['arrays'].items():np.testing.assert_array_equal(v[0],e['arrays'][k][row])
    for k,v in e['placements'].items():np.testing.assert_array_equal(w[k],v[row])
    for arm,old in e['routes'].items():
        value=w['route_values'][arm]
        np.testing.assert_array_equal(value['loaded_leaves'],np.flatnonzero(old['loaded_leaves'][row]))
        for k in ['request_count','loaded_references']:assert value[k]==old[k][row]
        if arm!='bulk12_replay':assert value['selected_score_mass']==old['selected_score_mass'][row]
    selected=w['route']['loaded_leaves'];pos=np.flatnonzero(np.isin(c['fine']['reference_cell'],selected))
    d=metrics._map_distance(w['halving'],c['world'][pos])
    ix=np.lexsort((c['ids'][pos],d))[:15]
    np.testing.assert_array_equal(w['top_ids'],c['ids'][pos[ix]])
    np.testing.assert_array_equal(w['top_positions'],pos[ix])
    np.testing.assert_array_equal(core.routing.bulk.covered_leaves(c['fine']['tree'],
        core.routing.bulk.exact_cover(c['fine']['tree'],selected)),selected)


def qualify():
    from basemap.run_controller import require_active_lease
    from threadpoolctl import threadpool_limits
    require_active_lease();threadpool_limits(1);reg=validate();records=[];start=time.perf_counter()
    from experiments.benchmark_20261019 import metrics
    rng=np.random.default_rng(20261026);synthetic=0
    for kind in ['random','ties','collapsed','ulp']:
        points=rng.normal(size=(257,2))
        if kind=='ties':points[::3]=points[0]
        if kind=='collapsed':points[:]=points[0]
        if kind=='ulp':points[:]=1.;points[::2]=np.nextafter(1.,0.)
        ids=rng.permutation(np.arange(257,dtype=np.int64)*7-1000)
        records=np.empty(257,dtype=core.RECORD)
        records['x']=points[:,0];records['y']=points[:,1];records['id']=ids;records['position']=np.arange(257)
        for query in [points[0],np.zeros(2)]:
            actual,distances,positions=core.rank(records,query)
            d=metrics._map_distance(query,points);order=np.lexsort((ids,d))[:15]
            np.testing.assert_array_equal(actual,ids[order]);np.testing.assert_array_equal(positions,order)
            np.testing.assert_array_equal(distances,d[order]);synthetic+=1
    replay=read(fresh_source_batches.parent.BASE/'development-replay.json')
    assert replay['status']=='passed' and replay['numerical_recovery']==reg['source_batch_recovery']
    for name in CASES:
        c=context(name);e=expected(c);pipeline=core.Pipeline(c);rows=reg['qualification_rows'];outputs={}
        for row in rows:
            raw=pipeline.source.vectors('dev_queries',[row])[0]
            body,_,w=pipeline.one(raw,int(c['ids'][c['n']+row]))
            check_witness(c,row,w,e);outputs[row]=hashlib.sha256(body).hexdigest()
        for row in rows[::-1]:
            body,_,w=pipeline.one(pipeline.source.vectors('dev_queries',[row])[0],int(c['ids'][c['n']+row]))
            assert hashlib.sha256(body).hexdigest()==outputs[row]
            check_witness(c,row,w,e)
        records.append(dict(name=name,rows=rows,all_source_preparation_placement_and_route_arrays_replayed=True,
            complete_loaded_union_rank_replayed=True,reversed_requests_identical=True,
            reference_adaptation=pipeline.reference.adaptation,placement_adaptation=pipeline.placement.adaptation))
        torch=pipeline.torch;pipeline.close();del pipeline,c,e,w;gc.collect();torch.cuda.empty_cache()
    immutable(QUAL,dict(status='passed',registration=bind(REG),records=records,
        source_replay=bind(fresh_source_batches.parent.BASE/'development-replay.json'),synthetic_full_sort_fixtures=synthetic,
        evaluation_truth_opened=False,elapsed_seconds=time.perf_counter()-start,completed_utc=now()))


def run(name,repeat):
    from basemap.run_controller import require_active_lease
    from threadpoolctl import threadpool_limits,threadpool_info
    require_active_lease();threadpool_limits(1);repeat=int(repeat);assert repeat in range(3)
    entered=time.monotonic();ticks=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19])
    process_started=ticks/os.sysconf('SC_CLK_TCK')
    reg=validate();q=read(QUAL);assert q['status']=='passed' and q['registration']==bind(REG)
    queue_before=read(ROOT/'queue-status.json') if (ROOT/'queue-status.json').exists() else None
    t=time.perf_counter();c=context(name);context_seconds=time.perf_counter()-t
    t=time.perf_counter();pipeline=core.Pipeline(c);resident_seconds=time.perf_counter()-t
    order=np.roll(np.asarray(reg['query_rows']),repeat*21).tolist()
    records=[];responses={};errors=[];latest=[]
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            try:
                assert self.path=='/query'
                identifier=int(self.headers['X-Stable-ID'])
                raw=self.rfile.read(int(self.headers['Content-Length']))
                assert len(raw)==768*4
                body,record,w=pipeline.one(np.frombuffer(raw,dtype='<f4'),identifier)
                latest[:]=[record,w]
                self.send_response(200);self.send_header('Content-Type','application/json')
                self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
            except BaseException as exc:
                errors.append(repr(exc));self.send_error(500,repr(exc))
    server=http.server.HTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    startup_seconds=time.monotonic()-process_started
    def request(row,phase,ordinal):
        # Read the input embedding outside the accepted-embedding latency.
        raw=pipeline.source.vectors('dev_queries',[row])[0]
        identifier=int(c['ids'][c['n']+row])
        request=urllib.request.Request(f'http://127.0.0.1:{server.server_port}/query',data=raw.astype('<f4',copy=False).tobytes(),
            headers={'X-Stable-ID':str(identifier),'Content-Type':'application/octet-stream'},method='POST')
        started=time.perf_counter()
        with urllib.request.urlopen(request,timeout=120) as response:body=response.read()
        result=json.loads(body);latency=time.perf_counter()-started
        assert result['query_id']==identifier and len(result['ids'])==15 and not errors
        record,w=latest;h=hashlib.sha256(body).hexdigest()
        if row in responses:assert responses[row]==h
        else:responses[row]=h
        records.append(dict(record,row=row,query_id=identifier,phase=phase,ordinal=ordinal,
            loopback_client_seconds=latency,response_sha256=h))
        return w
    try:
        cold=request(order[0],'first_request',0)
        cold_ready_to_response=time.monotonic()-process_started
        for pass_number,values in enumerate([order,order[::-1]]):
            for i,row in enumerate(values):request(row,'warm_forward' if pass_number==0 else 'warm_reverse',i)
        # Outside timed intervals, the first request replays the source/map controls.
        check_witness(c,order[0],cold,expected(c))
        assert len(responses)==64 and len(records)==129 and not errors
    finally:
        server.shutdown();server.server_close();thread.join(timeout=5);pipeline.close()
    immutable(BASE/name/f'repeat{repeat}.json',dict(status='complete',registration=bind(REG),qualification=bind(QUAL),
        name=name,repeat=repeat,records=records,module_initialization_seconds=entered-process_started,
        context_and_integrity_seconds=context_seconds,resident_index_preparation_seconds=resident_seconds,
        process_start_to_service_ready_seconds=startup_seconds,process_start_to_first_response_seconds=cold_ready_to_response,
        cache_policy='16-owner LRUs; OS page cache uncontrolled; actual pread per exact-cover node',
        all_repeated_responses_identical=True,first_request_canonical_replay=True,
        threadpools=threadpool_info(),cpu_affinity=sorted(os.sched_getaffinity(0)),
        queue_before=queue_before,queue_after=read(ROOT/'queue-status.json') if (ROOT/'queue-status.json').exists() else None,
        loopback_transport=True,wide_area_transport=False,browser_rendering=False,text_embedding=False,
        elapsed_seconds=time.monotonic()-entered,completed_utc=now()))


def distribution(values):
    v=np.asarray(values,np.float64)
    return dict(count=len(v),mean=float(v.mean()),median=float(np.median(v)),
        p95=float(np.quantile(v,.95)),p99=float(np.quantile(v,.99)),maximum=float(v.max()))


def report():
    reg=validate();records={};summary={};bindings=[]
    for name in CASES:
        runs=[]
        for repeat in range(3):
            p=BASE/name/f'repeat{repeat}.json';r=read(p);assert r['status']=='complete' and r['registration']==bind(REG)
            runs.append(r);bindings.append(bind(p))
        rows=[v for r in runs for v in r['records'] if v['phase']!='first_request'];records[name]=rows
        for row in reg['query_rows']:
            rr=[v for v in rows if v['row']==row]
            assert len(rr)==6 and len({v['response_sha256'] for v in rr})==1
        summary[name]=dict(warm_loopback=distribution([v['loopback_client_seconds'] for v in rows]),
            warm_server=distribution([v['server_seconds'] for v in rows]),
            stages={k:distribution([v['wall_seconds'][k] for v in rows]) for k in rows[0]['wall_seconds']},
            process_start_to_service_ready_seconds=[r['process_start_to_service_ready_seconds'] for r in runs],
            process_start_to_first_response_seconds=[r['process_start_to_first_response_seconds'] for r in runs],
            first_request_seconds=[r['records'][0]['loopback_client_seconds'] for r in runs],
            tile_bytes=distribution([v['tile_bytes'] for v in rows]),response_bytes=distribution([v['response_bytes'] for v in rows]),
            tile_requests=distribution([v['tile_requests'] for v in rows]),
            loaded_references=distribution([v['loaded_references'] for v in rows]),
            tile_construction=bind(BASE/name/'tiles.json'))
    paired=[]
    for row in reg['query_rows']:
        values={n:float(np.median([v['loopback_client_seconds'] for v in rr if v['row']==row])) for n,rr in records.items()}
        paired.append(dict(row=row,**values,density_minus_native=values['density']-values['native']))
    immutable(REPORT,dict(status='complete',registration=bind(REG),qualification=bind(QUAL),runs=bindings,
        summary=summary,paired_identity_medians=paired,
        paired_density_minus_native_seconds=distribution([v['density_minus_native'] for v in paired]),
        complete_local_embedding_to_response=True,production_network_measured=False,browser_rendering_measured=False,
        scope=reg['scope'],limitations='Three sequential process restarts on one GPU/host under recorded campaign contention. Repeated64 development identities do not estimate a population SLA. HTTP uses localhost; tile requests are actual local file reads inside the service. These lossless records are not the production viewer8-byte format. Text embedding and browser rendering remain separate unmeasured stages.',
        completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
