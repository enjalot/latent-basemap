"""Frozen Python interpreter map for benchmark job-spec preparation."""
from __future__ import annotations

import os
import json
from pathlib import Path
import subprocess


REPO = Path(__file__).resolve().parents[2]
PYTHON_BY_ROLE = {
    "graph": Path("/data/latent-basemap/cuml-env/bin/python"),
    "projection_search": Path("/data/latent-basemap/cuml-env/bin/python"),
    "native_torch": REPO / ".venv/bin/python",
    "parametric_torch": REPO / ".venv/bin/python",
    "umap_cpu": Path("/data/latent-basemap/umap06dev-env/bin/python"),
}


def python_for(role: str) -> str:
    try:
        python = PYTHON_BY_ROLE[role]
    except KeyError as exc:
        raise ValueError(f"unknown benchmark environment role: {role}") from exc
    if not python.is_file():
        raise FileNotFoundError(f"benchmark Python interpreter is unavailable: {python}")
    return str(python)


def benchmark_argv(role: str, script: str | Path, *args: str | Path) -> list[str]:
    return [python_for(role), str(Path(script).resolve()), *(str(arg) for arg in args)]


def prepare_scheduler_spec(role: str, *, job_id: str, script: str | Path,
                           run_spec: str | Path, expected_outputs: list[str | Path],
                           seconds: int, threads: int, memory_gib: int,
                           disk_gib: int, gpu: bool, is_fit: bool = False,
                           env: dict[str, str] | None = None) -> dict:
    """Build a scheduler job spec with its interpreter selected centrally.

    Callers choose a workload role (graph, projection_search, native_torch,
    parametric_torch, or umap_cpu), never an executable path. This prevents
    graph/search retries from silently landing in a CPU-only interpreter.
    """
    if seconds <= 0 or threads <= 0 or memory_gib <= 0 or disk_gib < 0:
        raise ValueError("invalid scheduler resource bounds")
    if not expected_outputs:
        raise ValueError("at least one expected output is required")
    return {
        "id": job_id,
        "argv": benchmark_argv(role, script, run_spec),
        "threads": threads,
        "memory_gib": memory_gib,
        "disk_gib": disk_gib,
        "seconds": seconds,
        "gpu": bool(gpu),
        "is_fit": bool(is_fit),
        "expected_outputs": [str(Path(path).resolve()) for path in expected_outputs],
        "env": dict(env or {}),
        "environment_role": role,
    }


def write_scheduler_spec(path: str | Path, role: str, **kwargs) -> dict:
    """Write a prepared scheduler spec atomically and return the exact object."""
    destination = Path(path).resolve()
    spec = prepare_scheduler_spec(role, **kwargs)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(destination.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, destination)
    return spec


def preflight(role: str) -> dict:
    """Check import/version requirements with CUDA hidden before admission."""
    python = python_for(role)
    checks = {
        "graph": ("cupy", "cuvs"),
        "projection_search": ("cupy", "cuvs"),
        "native_torch": ("torch", "numpy"),
        "parametric_torch": ("torch", "numpy"),
        "umap_cpu": ("umap", "numpy"),
    }[role]
    code = (
        "import importlib.util, importlib.metadata, json; "
        f"mods={checks!r}; "
        "missing=[m for m in mods if importlib.util.find_spec(m) is None]; "
        "print(json.dumps({'python':__import__('sys').executable,'modules':mods,'missing':missing})) ; "
        "raise SystemExit(bool(missing))"
    )
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    result = subprocess.run([python, "-c", code], env=env, text=True,
                            capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(f"{role} environment preflight failed: {result.stderr or result.stdout}")
    import json
    report = json.loads(result.stdout)
    report["role"] = role
    return report
