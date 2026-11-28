from experiments.benchmark_20261019.verify_r0171_pile_documents import (
    claim_output_directory,
    compact_query_run,
    document_runs,
    final_summary,
    select_target_runs,
    token_digest,
)
import pytest


def test_full_size_terminal_chunk_at_eof_is_not_assumed_complete():
    rows = [(0, 0, list(range(8)), 8, b'A' * 16)]
    runs = list(document_runs(rows, overlap=2, chunk_size=8))
    assert len(runs) == 1
    assert runs[0]['valid'] is True
    assert runs[0]['boundary_complete'] is False


def test_incremental_hash_matches_flat_reconstructed_token_stream():
    rows = [
        (0, 0, [1, 2, 3, 4], 4, b'A' * 16),
        (1, 1, [3, 4, 5], 3, b'A' * 16),
    ]
    runs = list(document_runs(rows, overlap=2, chunk_size=4))
    assert runs[0]['valid'] is True
    assert runs[0]['boundary_complete'] is True
    assert runs[0]['token_count'] == 5
    assert runs[0]['token_stream_sha256'] == token_digest([1, 2, 3, 4, 5])
    compact = compact_query_run(runs[0], run_id='q0', shard='00000')
    assert 'tokens' not in compact
    assert compact['token_count'] == 5
    assert compact['token_stream_sha256'] == token_digest([1, 2, 3, 4, 5])


def test_missing_target_family_and_row_are_reported():
    runs = list(document_runs(
        [(0, 0, [1, 2, 3], 3, b'A' * 16)], overlap=1, chunk_size=4))
    selected, coverage = select_target_runs(runs, [0, 7], {b'A' * 16, b'B' * 16})
    assert len(selected) == 1
    assert coverage['covered_row_count'] == 1
    assert coverage['missing_rows'] == [7]
    assert coverage['missing_family_keys'] == [(b'B' * 16).hex()]


def test_repeated_family_key_keeps_runs_beyond_the_selected_row():
    rows = [
        (0, 0, [1, 2, 3], 3, b'A' * 16),
        (1, 0, [9, 8, 7], 3, b'A' * 16),
    ]
    runs = list(document_runs(rows, overlap=1, chunk_size=4))
    selected, coverage = select_target_runs(runs, [0], {b'A' * 16})
    assert len(selected) == 2
    assert [r['selected_rows'] for r in selected] == [[0], []]
    assert coverage['covered_row_count'] == 1
    assert coverage['covered_family_key_count'] == 1


def test_final_receipt_summary_counts_runs_separately_from_families():
    query_runs = [
        {'family_key': b'A' * 16},
        {'family_key': b'A' * 16},
    ]
    outputs = [
        {'run_id': 'run-1', 'jina_reconstruction_valid': True,
         'complete_document_boundary': True, 'minilm_exact_document_matches': [{'shard': 'x'}]},
        {'run_id': 'run-2', 'jina_reconstruction_valid': True,
         'complete_document_boundary': True, 'minilm_exact_document_matches': []},
    ]
    coverage = {'missing_rows': [], 'missing_family_keys': [],
                'covered_row_count': 2, 'target_row_count': 2,
                'covered_family_key_count': 1, 'target_family_key_count': 1}
    summary = final_summary(outputs, query_runs, coverage, [{'path': 'x'}], 1)
    assert summary['scan_complete'] is True
    assert summary['status'] == 'complete_with_matches_and_unmatched'
    assert summary['query_run_count'] == 2
    assert summary['query_family_count'] == 1
    assert summary['unmatched_or_unverified_run_ids'] == ['run-2']


def test_output_directory_must_be_new(tmp_path):
    out = tmp_path / 'fresh'
    claim_output_directory(out)
    with pytest.raises(FileExistsError):
        claim_output_directory(out)

