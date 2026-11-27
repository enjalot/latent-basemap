"""Reconcile inherited prose and distinguish absent data from unavailable panels."""
from .common import *
import pyarrow.parquet as pq


OUT = ROOT/'reports/inherited-evidence-and-data-gaps-v1.json'


def main():
    wiki_path = PRIOR/'registrations/wikipedia4m-partial-v1.json'
    wiki = read(wiki_path)
    manifest_path = checked(wiki['role_manifest'])
    manifest = read(manifest_path)
    audit_path = checked(wiki['role_audit'])
    audit = read(audit_path)
    failure_path = checked(manifest['selection_receipt']['failure_receipt'])
    failure = read(failure_path)
    assert audit['status'] == 'passed' and not audit['failures']
    assert audit['source_rows_with_cross_role_closure'] == audit['source_rows_with_protected_role_closure'] == 0
    assert manifest['missing_roles'] == ['proj_8m']
    assert manifest['role_sizes']['train_4m'] == manifest['role_sizes']['proj_4m'] == 4000000
    assert failure['attempted_role'] == 'proj_8m' and failure['attempted_exact_count'] == 4000000
    shortfall = failure['attempted_exact_count']-failure['accepted_uncommitted_rows_omitted']
    assert shortfall == 364962
    embedding_path = Path('/data/embeddings/wikipedia-en-chunked-120-all-MiniLM-L6-v2/train/manifest.json')
    embedding = read(embedding_path)
    assert embedding['rows'] == manifest['source']['shape'][0] == 41969857
    text_directory = Path(embedding['row_parallel_with'])
    text_shards = []
    for path in sorted(text_directory.glob('*.parquet')):
        schema = pq.read_schema(path)
        assert {'id', 'url', 'title', 'chunk_text', 'chunk_index', 'chunk_token_count'} <= set(schema.names)
        text_shards.append(dict(path=str(path), bytes=path.stat().st_size,
            metadata_rows=pq.read_metadata(path).num_rows,
            schema=[dict(name=f.name, type=str(f.type)) for f in schema]))
    assert len(text_shards) == embedding['shards'] == 41
    assert sum(v['metadata_rows'] for v in text_shards) == embedding['rows']
    cache_path = PRIOR/'reports/wikipedia-cache-retirement-v1.json'
    cache = read(cache_path)
    assert cache['status'] == 'complete' and not cache['numerical_results_changed']
    checked(cache['proof'])
    comparisons = []
    for key in ['support2m-ref1m', 'support2m-ref4m', 'support4m-ref1m', 'support4m-ref4m']:
        prefix = 'density-owner-bootstrap' if key == 'support2m-ref1m' else 'linear-flow-density-owner-bootstrap'
        path = PRIOR/'reports'/prefix/key/'summary.json'
        value = read(path)
        assert value['status'] == 'complete' and value['original_point_estimates_replayed']
        rows = [v for v in value['comparisons'] if v['candidate'].startswith('linear_')]
        assert len(rows) == 4
        comparisons.extend(dict(case=key, evidence=bind(path), **v) for v in rows)
    positive = [v for v in comparisons if v['interval95'][0] > 0]
    contains_zero = [v for v in comparisons if v['interval95'][0] <= 0 <= v['interval95'][1]]
    radius_native = [v for v in comparisons if v['candidate'] == 'linear_radius' and v['control'] == 'native']
    assert len(comparisons) == 16 and len(positive) == 5 and len(contains_zero) == 11
    assert len(radius_native) == 4 and all(v['interval95'][0] > 0 for v in radius_native)
    handoff_path = PRIOR/'delivery/campaign-handoff.md'
    inaccurate_sentence = 'all 16 whole-owner sensitivity contrasts include zero'
    assert inaccurate_sentence in handoff_path.read_text()
    original_roles = BENCH/'datasets/minilm-wikipedia-en/roles/manifest.json'
    original = read(original_roles)
    assert original['role_sizes']['proj_8m'] == 8000000
    assert original['role_policy']['ordering'] != manifest['role_policy']['ordering']
    immutable(OUT, dict(status='complete', source=bind(__file__),
        purpose='Retrospective provenance review. No new numerical experiments, fresh-query access, data acquisition or original-artifact changes.',
        wikipedia=dict(registration=bind(wiki_path), role_manifest=bind(manifest_path),
            independent_role_audit=bind(audit_path), allocation_failure=bind(failure_path),
            total_embedded_chunks=embedding['rows'], eligible_rows=failure['eligible_candidate_row_count'],
            protected_closure_rows=audit['protected_eligible_rows'], completed_roles=manifest['role_sizes'],
            missing_role='proj_8m', accepted_uncommitted_extension_rows=failure['accepted_uncommitted_rows_omitted'],
            missing_extension_rows=shortfall,
            cause='Under the frozen row-priority allocation, an article/exact-vector identity component is owned by the first role that accepts one of its rows. All eligible rows were scanned; later roles cannot borrow chunks from components owned by training, queries or heldout references. The requested additional4M projection rows ran short. This is capacity under this allocation, not evidence that the raw Wikipedia corpus is absent or fundamentally too small.',
            missing_panel='The original train4M plus projection8M twelve-million-row union; never replaced by an eight-million-row union under the same name.',
            completed_scope=wiki['valid_panels'],
            other_manifest=dict(evidence=bind(original_roles),
                interpretation='The earlier whole-component allocation contains an8M projection selector, but has a different sampling policy and different cohorts. It cannot be mixed into the fixed row-priority benchmark.'),
            options=[
                'Use the already complete fixed1M heldout and4M projection panels for comparable2M/4M questions.',
                'If the12M population is essential, register a new split and rerun all affected controls, or add audited new families under a new corpus version. Either changes the experiment.',
                'A smaller projection extension would also need an explicit new role and comparison contract; uncommitted rows are not an accepted8M role.'],
            available_local_text=dict(embedding_manifest=bind(embedding_path), shards=text_shards,
                read_scope='Parquet schemas and row counts only; no article text or protected query values opened.',
                use='Titles, URLs, article IDs and chunk text are already local. Build a checked source-ID join for interpretable failure examples and annotations instead of downloading the same corpus again.',
                limitation='Current headers and row counts establish availability, not a completed value-level annotation join.'),
            cache=dict(retirement=bind(cache_path), proof=cache['proof'],
                retired_derived_bytes=cache['retired_derived_cache']['bytes'],
                interpretation='A reproducible gathered4M training cache was retired to reclaim storage. Source shards, models, coordinates, graphs and scores were retained. Cache absence is not missing research data.')),
        inherited_density_prose_correction=dict(handoff=bind(handoff_path), inaccurate_phrase=inaccurate_sentence,
            authoritative_table=bind(PRIOR/'delivery/linear-flow-owner-bootstrap.md'),
            comparisons=comparisons, count=16, intervals_including_zero=11, positive_lower_bounds=5,
            radius_over_native_positive_cells=4,
            correction='All four linear-radius versus native owner intervals have positive lower bounds; all eight linear-versus-matched-heat intervals include zero. The prior handoff sentence is inaccurate. Original gates remain unchanged, including the older2M/4M cell failing its0.01 minimum mean-gain threshold.',
            interpretation='These are conditional cluster-resampling sensitivities. They do not include upstream training seeds or establish generalization.'),
        useful_evidence_not_yet_established_by_this_campaign=[
            dict(priority=1, data='Matched-work neural and UMAP outcomes',
                question='Does more support improve quality after holding successful updates, schedule, negative window and refresh policy fixed?',
                state='Registered local experiments in progress; no external dataset required.'),
            dict(priority=2, data='Utility-focused routing labels on an independent development cohort',
                question='Which optional tiles recover useful neighbors under the actual request and payload caps?',
                state='The current oracle provides cost-matched labels, but the registered learned policy failed. New objectives or features need a new development/confirmation contract; do not tune on the fresh confirmation reserve.'),
            dict(priority=3, data='Human relevance judgments and checked text/metadata joins',
                question='Do embedding-neighbor gains improve meaningful retrieval, and what kinds of queries still fail?',
                state='Wikipedia text/title/URL data already exist locally; independent relevance judgments are not part of this campaign evidence. Embedding-neighbor truth alone cannot validate semantic relevance.'),
            dict(priority=4, data='Independent upstream training and partition replicates',
                question='Are the benefits stable when the teacher and ownership boundaries change?',
                state='Current map perturbations condition on one teacher and hierarchy; fresh families do not supply training-seed replication.'),
            dict(priority=5, data='Actual viewer, network and realistic query-workload measurements',
                question='Which quality and latency tradeoffs remain useful in an interactive product?',
                state='Local embedding-to-JSON timing is measured separately. Text embedding, wide-area transport, browser rendering and production workload latency are unmeasured.'),
            dict(priority=6, data='A complete original12M Wikipedia panel',
                question='Does Wikipedia behave differently when the reference universe grows to the original12M target?',
                state='Blocked by the fixed role allocation. This gap does not prevent fixed-reference support/update research, so it need not delay the current controls.')],
        completed_utc=now()))
    print(json.dumps(dict(report=str(OUT), wikipedia_shortfall=shortfall, local_text_shards=len(text_shards),
                          corrected_density_intervals_including_zero=len(contains_zero))))


if __name__ == '__main__':
    main()
