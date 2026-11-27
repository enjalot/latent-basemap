"""Release the registered training-edge diagnosis independently of GPU insertion."""
from .common import *
from .jobs import spec, enqueue
from . import hierarchy_atlas as atlas, hierarchy_levels as levels
import numpy as np
import sys
import time

REG = ROOT/'registrations/hierarchy-training-levels-execution-v1.json'


def register():
    parent = read(levels.REG)
    for b in parent['sources']:
        checked(b)
    inputs = [__file__, *[b['path'] for b in parent['sources']]]
    immutable(REG, dict(status='registered', experiment_id='UC-B2-H2-training-levels-execution-v1',
        created_utc=now(), scientific_registration=bind(levels.REG), sources=[bind(p) for p in inputs],
        change='Split the already registered all-training-edge diagnostic from its GPU-dependent unseen projection stage. Same frozen tree, graph and depth0–4 formula; no hypothesis, input, gate or geometry changes.',
        population='All65,536 training support rows and their exact stable-ID source15 graph edges in each space. Descriptive fixed-support results; no unseen-query or independent-edge uncertainty claim. Complete fractional-tie unseen truth remains a separate registered stage.',
        forecast=dict(gpu_stage_hours=0, cpu_core_hours_including_controller_bound=2*50*2/3600,
                      each_seconds=30, each_memory_gib=1, summed_stage_disk_gib=.002),
        stopping='One bounded CPU stage per dataset. Check root coverage, depth monotonicity, edge-mass telescoping and agreement with the completed graph receipt. Internal charts are not fitted.'))
    for ds in ('openalex', 'monet'):
        folder = atlas.directory(ds)
        job = spec('18-training-tree-levels-'+ds, MODULE+'.hierarchy_training_levels', ['run', ds],
                   threads=1, memory=1, seconds=30, disk=.001,
                   outputs=[folder/'training-level-ceilings-v1.json'], card='U7',
                   experiment='UC-B2-H2-training-levels-execution-v1', registration=REG, sources=inputs)
        enqueue(job, [dict(path=str(folder/'graphs.json'), status='complete')])


def run(ds):
    started = time.monotonic(); registration = read(REG)
    for binding in registration['sources']:
        checked(binding)
    checked(registration['scientific_registration'])
    folder = atlas.directory(ds)
    preparation = read(folder/'prepare.json'); graph_record = read(folder/'graphs.json')
    owner = np.load(checked(preparation['router']))['training_owner']
    graph = np.load(checked(graph_record['graphs']))['global_indices']
    assert graph.shape == (65536, 15)
    assert np.all(graph != np.arange(len(owner))[:, None])
    neighbors = owner[graph]
    coverage = np.stack([((owner[:, None] >> (4-d)) == (neighbors >> (4-d))).mean(1)
                         for d in range(5)], axis=1)
    payload = np.stack([np.bincount(owner >> (4-d))[owner >> (4-d)] for d in range(5)], axis=1)
    means = coverage.mean(0)
    lost = (-np.diff(coverage, axis=1)).mean(0)
    assert np.all(coverage[:, 0] == 1)
    assert np.all(np.diff(coverage, axis=1) <= 0) and np.all(np.diff(payload, axis=1) <= 0)
    assert abs(lost.sum()-(1-means[-1])) < 1e-12
    assert abs(1-means[-1]-graph_record['global_graph_cross_leaf_fraction']) < 1e-12
    immutable(folder/'training-level-ceilings-v1.json', dict(status='complete', dataset=ds,
        registration=bind(REG), scientific_registration=bind(levels.REG),
        preparation=bind(folder/'prepare.json'), training_graph=bind(folder/'graphs.json'),
        rows=len(owner), directed_edges=int(graph.size), depths=list(range(5)), window_counts=[1,2,4,8,16],
        mean_edge_coverage=means.tolist(), source_mass_lost_at_each_split_mean=lost.tolist(),
        mean_support_payload=payload.mean(0).tolist(),
        coverage_quantiles=np.quantile(coverage,[0,.1,.5,.9,.95,.99,1],axis=0).T.tolist(),
        quantiles=[0,.1,.5,.9,.95,.99,1],
        scope=registration['population'],
        interpretation='The last split bounds the source-edge mass recoverable by a sibling-window union. Earlier losses require broader overlap or different routing. Neither union nor a new dimension by itself demonstrates better chart geometry.',
        validity='Exact frozen-graph ownership and root, monotonicity, telescoping and graph-receipt agreement checks passed.',
        mechanism='Exclusion at existing tree levels; geometry and reference fitting unchanged.',
        utility='Prioritize overlap versus geometry investigations; coverage is a ceiling, not ranking or latency.',
        promotion='Not assessed', elapsed_seconds=time.monotonic()-started, completed_utc=now()))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
