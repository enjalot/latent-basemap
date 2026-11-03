import pytest

from experiments.benchmark_20261019.publish_source_search_gate_v3 import (
    validate_cached_public_roles,
)


def _base():
    return {
        "query_roles": ["dev_queries", "ref_heldout", "projection"],
        "roles": {
            "dev_queries": {"manifest_role": "dev_queries"},
            "ref_heldout": {"manifest_role": "ref_heldout"},
            "projection": {"manifest_role": "proj_1m"},
        },
    }


def _receipt():
    return {"cache_role_bindings": {
        "dev_queries": {}, "ref_heldout": {}, "proj_1m": {},
    }}


def test_verified_cache_execution_covers_exact_public_roles():
    validate_cached_public_roles(_base(), _receipt())


def test_verified_cache_v2_execution_covers_exact_manifest_roles():
    validate_cached_public_roles(_base(), {"role_bindings": {
        "dev_queries": {}, "ref_heldout": {}, "proj_1m": {},
    }})


def test_verified_cache_execution_rejects_missing_role():
    receipt = _receipt()
    del receipt["cache_role_bindings"]["proj_1m"]
    with pytest.raises(ValueError, match="exact public role set"):
        validate_cached_public_roles(_base(), receipt)


def test_verified_cache_execution_rejects_test_role_binding():
    receipt = _receipt()
    receipt["cache_role_bindings"]["test_queries"] = {}
    with pytest.raises(ValueError, match="exact public role set"):
        validate_cached_public_roles(_base(), receipt)


def test_verified_cache_execution_rejects_test_role_in_producer_spec():
    base = _base()
    base["roles"]["test_queries"] = {"manifest_role": "test_queries"}
    with pytest.raises(ValueError, match="sealed test queries"):
        validate_cached_public_roles(base, _receipt())
