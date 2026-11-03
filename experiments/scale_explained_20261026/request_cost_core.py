"""Local embedding-to-response service using qualified research numerics.

Resident indexes and bounded owner caches are explicit. Timed requests read
their actual tile ranges, rank their complete loaded union and serialize JSON.
"""
from .common import *
from . import insertion_pipeline as insertion, routing_pipeline as routing
from . import fresh_source_batches as lookup_core
from experiments.openalex_scale48_20261024 import anchors4m, reconstruction_weights
from experiments.openalex_windows_20261024.scale_atlas import vote_owner
from experiments.openalex_windows_20261024.source_micro_core import TRI
from collections import OrderedDict
from scipy.spatial import cKDTree
import ast
import inspect
import numpy as np
import time

RECORD = np.dtype([('id','<i8'),('x','<f8'),('y','<f8'),('position','<i4')])


class LRU:
    def __init__(self, limit=16):
        self.limit=limit; self.values=OrderedDict(); self.hits=0; self.misses=0

    def get(self, key, factory):
        if key in self.values:
            self.hits += 1
            self.values.move_to_end(key)
            return self.values[key]
        self.misses += 1
        value=factory()
        self.values[key]=value
        if len(self.values)>self.limit:
            self.values.popitem(last=False)
        return value


def adapt_reference(state):
    original=inspect.getsource(lookup_core.reference_lookup)
    before="order = np.lexsort((ref_ids, ref_owner))\n    starts = np.r_[0, np.cumsum(np.bincount(ref_owner, minlength=len(batches)))]"
    assert original.count(before)==1
    value=original.replace(before,"order = _state.order\n    starts = _state.starts")
    before="rv = source.vectors('proj_8m', rows, normalize=True)\n        tx = torch.from_numpy(rv).cuda()"
    assert value.count(before)==1
    value=value.replace(before,"tx = _state.cache.get(int(cell), lambda: torch.from_numpy(source.vectors('proj_8m', rows, normalize=True)).cuda())")
    env=dict(lookup_core.__dict__,_state=state)
    exec(compile(ast.parse(value),__file__,'exec'),env)
    return env['reference_lookup'],dict(original_sha256=hashlib.sha256(original.encode()).hexdigest(),
        adapted_sha256=hashlib.sha256(value.encode()).hexdigest(),
        changes='Reuse identical stable owner/ID order and fixed batch shapes; cache unchanged normalized owner vectors in a bounded16-owner GPU LRU.')


class ReferenceIndex:
    def __init__(self, owner, ids):
        self.owner=owner; self.ids=ids
        self.order=np.lexsort((ids,owner))
        self.starts=np.r_[0,np.cumsum(np.bincount(owner))]
        self.cache=LRU(16)
        self.lookup,self.adaptation=adapt_reference(self)


def adapt_preparation(state):
    original=inspect.getsource(insertion.prepare_arrays)
    before="counts=np.bincount(owner);order=np.argsort(owner,kind='stable');begin=np.r_[0,np.cumsum(counts)[:-1]]"
    assert original.count(before)==1
    value=original.replace(before,"counts=_state.counts;order=_state.order;begin=_state.begin")
    before="points=np.asarray(world[rows]);tree=cKDTree(points)"
    assert value.count(before)==1
    value=value.replace(before,"points,tree,cell_scale,distinct,distinct_tree=_state.owner(int(cell))")
    before="d15=tree.query(points,k=16,workers=4)[0][:,15]\n        scale[select]=max(float(np.median(d15)),1e-6)\n        distinct=np.unique(points,axis=0)"
    assert value.count(before)==1
    value=value.replace(before,"scale[select]=cell_scale")
    before="cKDTree(distinct).query(center[select],k=2,workers=4)"
    assert value.count(before)==1
    value=value.replace(before,"distinct_tree.query(center[select],k=2,workers=4)")
    env=dict(insertion.__dict__,_state=state)
    exec(compile(ast.parse(value),__file__,'exec'),env)
    return env['prepare_arrays'],dict(original_sha256=hashlib.sha256(original.encode()).hexdigest(),
        adapted_sha256=hashlib.sha256(value.encode()).hexdigest(),
        changes='Reuse stable owner row order; memoize identical owner point trees, unique-point trees and median15-neighbor scales in a bounded16-owner CPU LRU. All request-dependent arithmetic is unchanged.')


class PlacementIndex:
    def __init__(self, world, owner):
        self.world=world; self.counts=np.bincount(owner)
        self.order=np.argsort(owner,kind='stable'); self.begin=np.r_[0,np.cumsum(self.counts)[:-1]]
        self.cache=LRU(16)
        self.prepare,self.adaptation=adapt_preparation(self)

    def rows(self, cell):
        return self.order[self.begin[cell]:self.begin[cell]+self.counts[cell]]

    def owner(self, cell):
        def build():
            points=np.asarray(self.world[self.rows(cell)]);tree=cKDTree(points)
            d15=tree.query(points,k=16,workers=4)[0][:,15]
            scale=max(float(np.median(d15)),1e-6)
            distinct=np.unique(points,axis=0)
            return points,tree,scale,distinct,cKDTree(distinct)
        return self.cache.get(cell,build)


class Timer:
    def __init__(self, torch):
        self.torch=torch; self.wall={}; self.cpu={}

    def run(self, name, callback):
        # Explicit GPU completion at each stage, including CPU stages, avoids
        # moving asynchronous cost into a later timer.
        self.torch.cuda.synchronize();wall=time.perf_counter();cpu=time.process_time()
        value=callback();self.torch.cuda.synchronize()
        self.wall[name]=time.perf_counter()-wall;self.cpu[name]=time.process_time()-cpu
        return value


def source_features(source, query, training_anchors, reference_anchors):
    tv=source.vectors('train_4m',training_anchors,normalize=True)
    gram=reconstruction_weights.gram(query,tv)
    weights,diagnostics=reconstruction_weights.core.source_weights(gram)
    rv=source.vectors('proj_8m',reference_anchors,normalize=True).astype(np.float64)
    delta=rv[None]-query.astype(np.float64)[None,None,:]
    values=np.einsum('bid,bjd->bij',delta,delta,optimize=False)
    packed=values[:,TRI[0],TRI[1]].astype(np.float32)
    return gram,weights,diagnostics,packed


def select_route(fine,coarse,prepared,anchors,training_owner,owner,weights,diagnostics,price):
    values,work=routing.one(fine,coarse,prepared,anchors,training_owner,owner,weights,diagnostics)
    a,b=(values[k] for k in ['optional_mass095','optional_mass098'])
    choose=bool(routing.calibration.at_price(
        np.array([b['selected_score_mass']-a['selected_score_mass']]),
        np.array([b['request_count']-a['request_count']]),price)[0])
    selected=b if choose else a
    assert selected['loaded_references']<=values['bulk12_replay']['loaded_references']
    assert selected['request_count']<=8
    return selected,values,work


def tiles(fd,ranges,cover):
    parts=[];byte_count=0
    for node in cover:
        start,count=map(int,ranges[int(node)])
        length=count*RECORD.itemsize
        data=os.pread(fd,length,start*RECORD.itemsize)
        assert len(data)==length
        parts.append(np.frombuffer(data,dtype=RECORD));byte_count+=len(data)
    result=np.concatenate(parts)
    assert len(np.unique(result['id']))==len(result)
    return result,byte_count


def rank(records, query, k=15):
    # Explicit FP64 coordinate-order accumulation matches the qualified
    # map ranker; stable signed IDs break exact returned-ID ties.
    dx=records['x']-query[0];d=dx*dx
    dy=records['y']-query[1];d+=dy*dy
    ix=np.lexsort((records['id'],d))[:min(k,len(records))]
    return records['id'][ix],d[ix],records['position'][ix]


class Pipeline:
    def __init__(self, context):
        self.c=context
        self.anchor=anchors4m.ExactAnchors('openalex-denseon')
        self.torch=self.anchor.torch;self.source=self.anchor.source
        self.reference=ReferenceIndex(context['owner'][:context['n']],context['ids'][:context['n']])
        self.placement=PlacementIndex(context['world'],context['owner'][:context['n']])
        self.prepared=routing.prepare(context['fine'],context['coarse'])
        self.fd=os.open(context['tile_path'],os.O_RDONLY)

    def close(self):
        os.close(self.fd);self.source.close()

    def one(self, raw, identifier):
        c=self.c;torch=self.torch;timing=Timer(torch);start=time.perf_counter()
        def normalize():
            q=np.asarray(raw,np.float32).reshape(1,768).copy()
            norm=np.linalg.norm(q,axis=1,keepdims=True)
            assert (norm>0).all() and np.isfinite(norm).all()
            return q/norm
        query=timing.run('normalize_embedding',normalize)
        ta,ts=timing.run('training_source_lookup',lambda:self.anchor.search(query))
        owner=timing.run('owner_vote',lambda:vote_owner(c['training_owner'][ta]))
        ra,rs,_=timing.run('reference_source_lookup',lambda:self.reference.lookup(torch,self.source,
            query,owner,c['owner'][:c['n']],c['ids'][:c['n']]))
        gram,weights,diagnostics,packed=timing.run('source_features',lambda:source_features(
            self.source,query[0],ta[0],ra[0]))
        arrays=timing.run('placement_preparation',lambda:self.placement.prepare(c['world'],c['owner'][:c['n']],
            owner,np.array([identifier],np.int64),ra,c['partition'],packed))
        micro=timing.run('micro_placement',lambda:insertion.micro(arrays,c['world'],ra,np.array([0])))
        fermi=timing.run('fermi64_placement',lambda:insertion.fermi(torch,arrays,c['world'],micro,np.array([0])))
        points=self.placement.owner(int(owner[0]))[0];positive=np.asarray(c['world'][ra[0]])
        def geometry():
            tree=cKDTree(points)
            proposed=insertion.geometry.proposals(positive,micro[0],fermi[0],arrays['lower'][0],arrays['upper'][0],arrays['scale'][0])
            values=insertion.geometry.scores(tree,points,proposed,positive)
            return proposed[int(np.argmax(values))]
        geometric=timing.run('geometry_search',geometry)
        line=timing.run('two_line_sweeps',lambda:insertion.lines.improve(points,positive,geometric,micro[0],
            arrays['scale'][0],arrays['lower'][0],arrays['upper'][0])[0][1])
        final=timing.run('halving_search',lambda:insertion.racing.optimize(points,positive,line,
            arrays['scale'][0],arrays['lower'][0],arrays['upper'][0],'halving8to4')['coordinates'])
        selected,route_values,_=timing.run('routing',lambda:select_route(c['fine'],c['coarse'],self.prepared,
            ta[0],c['training_owner'],int(owner[0]),weights,diagnostics,c['price']))
        cover=routing.bulk.exact_cover(c['fine']['tree'],selected['loaded_leaves'])
        records,byte_count=timing.run('tile_file_reads',lambda:tiles(self.fd,c['ranges'],cover))
        assert len(records)==selected['loaded_references'] and len(cover)==selected['request_count']
        top_ids,distance,positions=timing.run('loaded_union_ranking',lambda:rank(records,final))
        def serialize():
            return json.dumps(dict(query_id=int(identifier),coordinates=final.tolist(),ids=top_ids.tolist(),
                squared_distances=distance.tolist(),tiles=list(map(int,cover)),loaded_references=len(records)),
                allow_nan=False,separators=(',',':')).encode()
        body=timing.run('response_serialization',serialize)
        record=dict(server_seconds=time.perf_counter()-start,wall_seconds=timing.wall,cpu_seconds=timing.cpu,
            tile_requests=len(cover),loaded_references=len(records),tile_bytes=byte_count,response_bytes=len(body),
            reference_cache_hits=self.reference.cache.hits,reference_cache_misses=self.reference.cache.misses,
            placement_cache_hits=self.placement.cache.hits,placement_cache_misses=self.placement.cache.misses)
        witnesses=dict(training_anchors=ta[0],training_similarity=ts[0],owner=owner[0],reference_anchors=ra[0],
            reference_similarity=rs[0],training_gram=gram,weights=weights,diagnostics=diagnostics,arrays=arrays,
            micro=micro[0],fermi=fermi[0],geometry=geometric,lines2=line,halving=final,
            route_values=route_values,route=selected,top_ids=top_ids,top_positions=positions)
        return body,record,witnesses
