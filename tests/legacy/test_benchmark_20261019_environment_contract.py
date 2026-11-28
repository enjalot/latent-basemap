from experiments.benchmark_20261019.environment_contract import (
    benchmark_argv, prepare_scheduler_spec, python_for,
)


def test_baseline_job_roles_use_the_frozen_interpreter_map():
    assert python_for("graph") == "/data/latent-basemap/cuml-env/bin/python"
    assert python_for("projection_search") == "/data/latent-basemap/cuml-env/bin/python"
    assert python_for("umap_cpu") == "/data/latent-basemap/umap06dev-env/bin/python"
    assert python_for("native_torch").endswith("/latent-basemap/.venv/bin/python")
    assert benchmark_argv("graph", "/tmp/graph.py", "spec.json")[0] == python_for("graph")


def test_scheduler_specs_select_python_by_workload_role():
    graph = prepare_scheduler_spec(
        "graph", job_id="g", script="graph.py", run_spec="g.json",
        expected_outputs=["out.json"], seconds=30, threads=4,
        memory_gib=8, disk_gib=1, gpu=True,
    )
    search = prepare_scheduler_spec(
        "projection_search", job_id="s", script="search.py", run_spec="s.json",
        expected_outputs=["out.json"], seconds=30, threads=4,
        memory_gib=8, disk_gib=1, gpu=True,
    )
    native = prepare_scheduler_spec(
        "native_torch", job_id="n", script="native.py", run_spec="n.json",
        expected_outputs=["out.json"], seconds=30, threads=4,
        memory_gib=8, disk_gib=1, gpu=True,
    )
    parametric = prepare_scheduler_spec(
        "parametric_torch", job_id="p", script="parametric.py", run_spec="p.json",
        expected_outputs=["out.json"], seconds=30, threads=4,
        memory_gib=8, disk_gib=1, gpu=True,
    )
    umap = prepare_scheduler_spec(
        "umap_cpu", job_id="u", script="umap.py", run_spec="u.json",
        expected_outputs=["out.json"], seconds=30, threads=4,
        memory_gib=8, disk_gib=1, gpu=False,
    )
    assert graph["argv"][0] == search["argv"][0] == python_for("graph")
    assert native["argv"][0] == parametric["argv"][0] == python_for("native_torch")
    assert umap["argv"][0] == python_for("umap_cpu")
