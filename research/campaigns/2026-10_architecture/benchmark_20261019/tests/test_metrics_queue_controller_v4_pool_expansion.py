import json

import pytest

from experiments.benchmark_20261019.metrics_queue_controller_v4 import (
    HARD_GLOBAL_CAPS,
    HARD_METRICS_CAPS,
    SCHEMA,
    check_candidate,
    execute,
)


def make_case(tmp_path, *, candidate_threads=2, candidate_mem=4, active=(),
              owned_ids=None, output_exists=False, guard_status="passed",
              metrics_caps=None, global_caps=None, live_ids=None):
    candidate_id = "full-n2-score-v1"
    output = tmp_path / "new-score-summary.json"
    spec = {
        "id": candidate_id,
        "threads": candidate_threads,
        "memory_gib": candidate_mem,
        "gpu": False,
        "expected_outputs": [str(output)],
    }
    spec_path = tmp_path / "candidate.job.json"
    spec_path.write_text(json.dumps(spec))
    active = list(active)
    owned_ids = owned_ids if owned_ids is not None else [candidate_id] + [x["id"] for x in active]
    guard_paths = []
    if guard_status is not None:
        guard = tmp_path / "dependency-guard.json"
        guard.write_text(json.dumps({"status": guard_status, "failures": [] if guard_status == "passed" else ["bad"]}))
        guard_paths.append(str(guard))
    registry = {
        "schema": SCHEMA,
        "candidate_id": candidate_id,
        "campaign_root": str(tmp_path),
        "metrics_owned_job_ids": owned_ids,
        "metrics_active_job_ids": [x["id"] for x in active if x["id"] in set(owned_ids)],
        "expected_live_scheduler_ids": live_ids if live_ids is not None else [x["id"] for x in active],
        "metrics_caps": metrics_caps or dict(HARD_METRICS_CAPS),
        "global_caps": global_caps or dict(HARD_GLOBAL_CAPS),
        "required_guard_reports": guard_paths,
    }
    if output_exists:
        output.write_text("occupied")
    live = [dict(job, pid=i + 100) for i, job in enumerate(active)]
    return spec_path, registry, live


def test_global_overrun_includes_other_live_jobs_within_metrics_boundary(tmp_path):
    # Eight existing public jobs already reserve 16/40 in the owned pool.
    public_jobs = [
        {"id": f"public-score-{i}", "threads": 2, "memory_gib": 5, "spec_path": f"score-{i}.json"}
        for i in range(8)
    ]
    # Other live jobs reserve the remaining 6/40 globally. The candidate
    # brings metrics to 18/48 and the global reservation to exactly 24/88.
    others = [
        {"id": "report-a", "threads": 2, "memory_gib": 20, "spec_path": "report-a.json"},
        {"id": "report-b", "threads": 2, "memory_gib": 20, "spec_path": "report-b.json"},
        {"id": "baseline-a", "threads": 2, "memory_gib": 0.1, "spec_path": "baseline-a.json"},
    ]
    active = public_jobs + others
    owned = ["full-n2-score-v1"] + [x["id"] for x in public_jobs]
    spec_path, registry, live = make_case(
        tmp_path, candidate_threads=2, candidate_mem=8, active=active, owned_ids=owned
    )
    with pytest.raises(ValueError, match="global reservation exceeded"):
        check_candidate(spec_path, registry, live)


def test_admits_exact_global_caps_with_live_public_jobs_and_baseline(tmp_path):
    public_jobs = [
        {"id": f"public-score-{i}", "threads": 2, "memory_gib": 5, "spec_path": f"score-{i}.json"}
        for i in range(8)
    ]
    others = [
        {"id": "report-a", "threads": 2, "memory_gib": 20, "spec_path": "report-a.json"},
        {"id": "report-b", "threads": 2, "memory_gib": 12, "spec_path": "report-b.json"},
        {"id": "baseline-a", "threads": 2, "memory_gib": 0, "spec_path": "baseline-a.json"},
    ]
    # Use positive reservations, then set the final baseline job to 8 GiB.
    others[-1]["memory_gib"] = 8
    active = public_jobs + others
    owned = ["full-n2-score-v1"] + [x["id"] for x in public_jobs]
    spec_path, registry, live = make_case(
        tmp_path, candidate_threads=2, candidate_mem=8, active=active, owned_ids=owned
    )
    decision = check_candidate(spec_path, registry, live)
    assert decision["metrics_after_launch_reserved"] == {"threads": 18, "memory_gib": 48.0}
    assert decision["global_after_launch_reserved"] == {"threads": 24, "memory_gib": 88.0}
    assert set(decision["registry"]["expected_live_scheduler_ids"]) == {x["id"] for x in active}


@pytest.mark.parametrize(
    "active,candidate_threads,candidate_mem,match",
    [
        ([{"id": f"m{i}", "threads": 2, "memory_gib": 4, "spec_path": str(i)} for i in range(9)], 1, 2, "metrics pool reservation"),
        ([{"id": f"m{i}", "threads": 1, "memory_gib": 5, "spec_path": str(i)} for i in range(9)], 1, 4, "metrics pool reservation"),
    ],
)
def test_rejects_reservation_above_expanded_metrics_caps(tmp_path, active, candidate_threads, candidate_mem, match):
    spec_path, registry, live = make_case(
        tmp_path, candidate_threads=candidate_threads, candidate_mem=candidate_mem, active=active
    )
    with pytest.raises(ValueError, match=match):
        check_candidate(spec_path, registry, live)


@pytest.mark.parametrize(
    "caps",
    [
        {"threads": 25, "memory_gib": 88},
        {"threads": 24, "memory_gib": 88.1},
    ],
)
def test_global_cap_cannot_be_raised(tmp_path, caps):
    spec_path, registry, live = make_case(tmp_path, global_caps=caps)
    with pytest.raises(ValueError, match="global_caps may not exceed hard cap"):
        check_candidate(spec_path, registry, live)


@pytest.mark.parametrize(
    "caps",
    [
        {"threads": 19, "memory_gib": 48},
        {"threads": 18, "memory_gib": 49},
    ],
)
def test_registry_cannot_raise_expanded_metrics_hard_cap(tmp_path, caps):
    spec_path, registry, live = make_case(tmp_path, metrics_caps=caps)
    with pytest.raises(ValueError, match="metrics_caps may not exceed hard cap"):
        check_candidate(spec_path, registry, live)


def test_rejects_changed_live_scheduler_snapshot(tmp_path):
    spec_path, registry, live = make_case(tmp_path)
    with pytest.raises(ValueError, match="live scheduler IDs changed"):
        check_candidate(spec_path, registry, live + [{"id": "new-job", "threads": 1, "memory_gib": 1, "pid": 999}])


def test_requires_complete_owned_registry_for_simultaneous_public_jobs(tmp_path):
    active = [
        {"id": f"public-score-{i}", "threads": 2, "memory_gib": 4, "spec_path": f"score-{i}.json"}
        for i in range(2)
    ]
    spec_path, registry, live = make_case(tmp_path, active=active)
    registry["metrics_owned_job_ids"] = ["full-n2-score-v1", active[0]["id"]]
    with pytest.raises(ValueError, match="active metrics-owned IDs"):
        check_candidate(spec_path, registry, live)


def test_rejects_existing_expected_output(tmp_path):
    spec_path, registry, live = make_case(tmp_path, output_exists=True)
    with pytest.raises(ValueError, match="outputs already exist"):
        check_candidate(spec_path, registry, live)


def test_rejects_failed_dependency_guard(tmp_path):
    spec_path, registry, live = make_case(tmp_path, guard_status="failed")
    with pytest.raises(ValueError, match="dependency guard did not pass"):
        check_candidate(spec_path, registry, live)


def test_rejects_gpu_candidate(tmp_path):
    spec_path, registry, live = make_case(tmp_path)
    spec = json.loads(spec_path.read_text())
    spec["gpu"] = True
    spec_path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="gpu=false"):
        check_candidate(spec_path, registry, live)


def test_rejected_candidate_never_launches(tmp_path):
    spec_path, registry, live = make_case(tmp_path, output_exists=True)
    registry_path = tmp_path / "registry.json"
    registry_path.write_text(json.dumps(registry))
    launches = []
    with pytest.raises(ValueError, match="outputs already exist"):
        execute(spec_path, registry_path, tmp_path / "decision.json", discover=lambda: live,
                launch=lambda argv: launches.append(argv) or 0)
    assert launches == []
    assert not (tmp_path / "decision.json").exists()


def test_decision_keeps_global_caps_at_24_cpu_88_gib(tmp_path):
    spec_path, registry, live = make_case(tmp_path)
    decision = check_candidate(spec_path, registry, live)
    assert decision["metrics_caps"] == {"threads": 18, "memory_gib": 48.0}
    assert decision["global_caps"] == {"threads": 24, "memory_gib": 88.0}
