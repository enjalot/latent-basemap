"""Matched-window coverage: learned-overview routing versus the source tree."""
from .common import *
from .jobs import spec, enqueue
from . import hierarchy_atlas as atlas, hierarchy_levels as levels
from . import hierarchy_windows_v2 as spatial
from experiments.universality_capacity_20261028 import observed_training, profiles
import numpy as np
import sys
import time

REG = ROOT/'registrations/hierarchy-overview-routing-v1.json'


def register():
    inputs = [__file__, atlas.__file__, levels.__file__, spatial.__file__,
              observed_training.__file__, profiles.__file__]
    evidence = {ds: bind(atlas.directory(ds)/'training-level-ceilings-v1.json')
                for ds in ('openalex', 'monet')}
    for p in evidence.values():
        assert read(checked(p))['status'] == 'complete'
    immutable(REG, dict(status='registered', experiment_id='UC-B2-H2-overview-routing-v1',
        created_utc=now(), campaign=bind(ROOT/'operational-contract-v2.json'),
        parent=bind(atlas.REG), level_diagnostic=bind(levels.REG), motivating_evidence=evidence,
        sources=[bind(p) for p in inputs],
        question='Does partitioning the frozen learned overview retain more full-source neighbors than the source-space principal-direction hierarchy at the same window counts and support?',
        hypothesis='The original tree loses37–41 percentage points of training-edge coverage before the last split. A spatial hierarchy on the frozen global native2D overview may follow learned neighborhoods more closely, but its unseen routing depends on the existing root insertion rule and may generalize differently.',
        intervention='Fit one depth4 longest-span-axis median-of-unique-coordinate tree on the existing65536 training overview coordinates. Reuse the qualified H0 spatial tree implementation. Evaluate all existing depths0–4; no depth selection, coordinate fit, graph change, overlap or alternate seed.',
        controls='Original source-PCA tree versus overview tree: identical support IDs, global chart, full-source targets, reference prefixes, queries and family weights. Heldout coordinates come only from frozen H1 root insertion. Compare paired coverage and payload, not quality of newly fitted local charts.',
        populations='All support graph edges descriptively;4096dev query families at65536and262144clean references with complete fractional source-cutoff ties. Original source-boundary/interior cohorts retained for paired comparisons. No confirmation or new data.',
        profiles='Coverage means and paired2000-family-bootstrap intervals at every level, full coverage quantiles, zero coverage, at-least-half/90percent coverage, payload mean/quantiles and exact ownership persistence. Routing cost alone excludes required root insertion; H3 complete cost remains the serving evidence.',
        gates='Root mass1, monotone coverage/payload, frozen coordinate identity, reverse/singleton/reload ownership. No new useful-effect threshold, promotion test or family-rejection rule.',
        forecast=dict(gpu_stage_hours=0, cpu_core_hours_including_controller_bound=(2*50*2+2*200*3)/3600,
                      prepare_seconds=30, evaluate_seconds=180, memory_gib=2, summed_stage_disk_gib=.012),
        stopping='One fixed alternate partition in both spaces; no routing sweep. Training and unseen reports are separate. A coverage gain only motivates a separately registered chart/ranking comparison; it does not establish better local geometry or smooth seams.'))
    for ds in evidence:
        folder = atlas.directory(ds)
        prepare_job = spec('18-overview-route-prepare-'+ds, MODULE+'.hierarchy_overview_routing', ['prepare', ds],
            threads=1, memory=2, seconds=30, disk=.001, outputs=[folder/'overview-routing-prepare-v1.json'],
            card='U7', experiment='UC-B2-H2-overview-routing-v1', registration=REG, sources=inputs)
        enqueue(prepare_job, [dict(path=str(folder/'global-fit.json'), status='complete')])
        evaluate_job = spec('19-overview-route-evaluate-'+ds, MODULE+'.hierarchy_overview_routing', ['evaluate', ds],
            threads=2, memory=2, seconds=180, disk=.005, outputs=[folder/'overview-routing-evaluation-v1.json'],
            card='U7', experiment='UC-B2-H2-overview-routing-v1', registration=REG, sources=inputs)
        enqueue(evaluate_job, [dict(path=str(folder/'overview-routing-prepare-v1.json'), status='complete'),
                              dict(path=str(folder/'projection.json'), status='complete')])


def registry():
    r = read(REG)
    for b in r['sources']:
        checked(b)
    checked(r['parent']); checked(r['level_diagnostic'])
    return r


def training_profile(owner, neighbors):
    values = np.stack([((owner[:, None] >> (4-d)) == (owner[neighbors] >> (4-d))).mean(1)
                       for d in range(5)], axis=1)
    return dict(mean_edge_coverage=values.mean(0).tolist(),
                source_mass_lost_at_each_split_mean=(-np.diff(values,axis=1)).mean(0).tolist())


def prepare(ds):
    start = time.monotonic(); registry(); folder = atlas.directory(ds)
    fit = read(folder/'global-fit.json'); coordinates = np.load(checked(fit['coordinates']))
    original_hash = atlas.sha_bytes(coordinates)
    tick = time.monotonic(); tree = spatial.make_tree(coordinates,4)
    owner = spatial.route(coordinates,tree,4)-16
    construction_seconds = time.monotonic()-tick
    assert np.array_equal(owner,spatial.route(coordinates[::-1],tree,4)[::-1]-16)
    assert np.array_equal(owner[:32],np.concatenate([spatial.route(a[None],tree,4)-16 for a in coordinates[:32]]))
    original = read(folder/'prepare.json'); old_owner = np.load(checked(original['router']))['training_owner']
    graph = read(folder/'graphs.json'); neighbors = np.load(checked(graph['graphs']))['global_indices']
    native, source = training_profile(owner,neighbors), training_profile(old_owner,neighbors)
    assert all(abs(a-b)<1e-12 for a,b in zip(source['mean_edge_coverage'],
                                          read(folder/'training-level-ceilings-v1.json')['mean_edge_coverage']))
    np.savez_compressed(folder/'overview-routing-tree-v1.npz',**tree,training_owner=owner)
    assert atlas.sha_bytes(coordinates) == original_hash
    immutable(folder/'overview-routing-prepare-v1.json',dict(status='complete',registration=bind(REG),dataset=ds,
        global_fit=bind(folder/'global-fit.json'),training_graph=bind(folder/'graphs.json'),
        tree=bind(folder/'overview-routing-tree-v1.npz'),source_tree=bind(folder/'prepare.json'),
        training=dict(overview=native,source=source,rows=len(owner),
                      leaf_counts=np.bincount(owner,minlength=16).tolist(),
                      scope='All fixed training support graph rows; not an unseen-query result.'),
        construction_seconds=construction_seconds,coordinates_unchanged=True,
        completed_utc=now(),elapsed_seconds=time.monotonic()-start))


def evaluate(ds):
    start = time.monotonic(); registry(); folder = atlas.directory(ds)
    preparation = read(folder/'overview-routing-prepare-v1.json')
    tree = dict(np.load(checked(preparation['tree'])))
    projection = read(folder/'projection.json'); a = np.load(checked(projection['arrays']))
    qx, rx = a['queries_global'][:4096], a['reference_global']
    tick = time.monotonic(); qo = spatial.route(qx,tree,4)-16; ro = spatial.route(rx,tree,4)-16
    route_seconds = time.monotonic()-tick
    assert np.array_equal(qo,spatial.route(qx[::-1],tree,4)[::-1]-16)
    assert np.array_equal(qo[:32],np.concatenate([spatial.route(v[None],tree,4)-16 for v in qx[:32]]))
    reloaded = dict(np.load(checked(preparation['tree'])))
    assert np.array_equal(qo,spatial.route(qx,reloaded,4)-16)
    families = a['query_families'][:4096]; boundary = a['query_boundary_margin'][:4096] < .1
    arrays = dict(query_ids=a['query_ids'][:4096],families=families,original_source_boundary=boundary,
                  overview_query_owner=qo,overview_reference_owner=ro)
    tiers = {}
    for tier in atlas.TIERS:
        truth = observed_training.load_truth(folder/f'truth-clean-{tier}')
        last = int(truth['offsets'][4096])
        truth = dict(truth,offsets=truth['offsets'][:4097],ids=truth['ids'][:last],weights=truth['weights'][:last])
        candidate,load = levels.coverage_by_level(qo,ro[:tier],a['reference_ids'][:tier],truth)
        baseline,old_load = levels.coverage_by_level(a['query_owner'][:4096],a['reference_owner'][:tier],a['reference_ids'][:tier],truth)
        arrays.update({f'overview_coverage_{tier}':candidate,f'source_coverage_{tier}':baseline,
                       f'overview_payload_{tier}':load,f'source_payload_{tier}':old_load})
        groups = {}
        for name,ix in [('all',np.arange(4096)),('source_boundary',np.flatnonzero(boundary)),('source_interior',np.flatnonzero(~boundary))]:
            if len(ix)<30:continue
            groups[name] = dict(queries=len(ix),
                paired_coverage_payload=profiles.mean_intervals(np.c_[candidate[ix]-baseline[ix],load[ix]-old_load[ix]],families[ix]),
                overview=[spatial.summary(candidate[ix,d],load[ix,d],families[ix]) for d in range(5)],
                source=[spatial.summary(baseline[ix,d],old_load[ix,d],families[ix]) for d in range(5)])
        tiers[str(tier)] = dict(references=tier,groups=groups,truth=projection['truths'][str(tier)]['manifest'])
    np.savez_compressed(folder/'overview-routing-evaluation-v1.npz',**arrays)
    immutable(folder/'overview-routing-evaluation-v1.json',dict(status='complete',registration=bind(REG),dataset=ds,
        preparation=bind(folder/'overview-routing-prepare-v1.json'),projection=bind(folder/'projection.json'),
        per_query=bind(folder/'overview-routing-evaluation-v1.npz'),window_counts=[1,2,4,8,16],tiers=tiers,
        query_and_reference_route_seconds=route_seconds,
        cost_scope='Tree routing only, after existing root insertion. Full frozen support loading, source preparation and anchor lookup are inherited H1 costs and measured separately by H3.',
        persistence=dict(reverse_exact=True,singleton_exact=True,reload_exact=True,original_coordinates_unchanged=True),
        validity='Identical full-source cutoff weights and reference/query roles; root mass and nested-window monotonicity verified.',
        mechanism='Compare two fixed partition recipes on the same data and global chart; does not isolate an individual component of their training algorithms.',
        utility='Full-source coverage/payload ceilings. No new local chart, ranking, latency or seam-smoothness claim.',
        promotion='Not assessed',completed_utc=now(),elapsed_seconds=time.monotonic()-start))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
