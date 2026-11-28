"""Round 7 resources: GPU stage-hours and lease waits from the ledger, CPU core-hours from the user
journal ('Consumed ... CPU time' of every r7-* systemd unit), disk, wall clock, kernel alerts."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r7_common as R  # noqa: E402
from experiments.plato_20261126 import plato_settings as ps  # noqa: E402


def main() -> int:
    led = [json.loads(l) for l in R.R7_LEDGER.read_text().splitlines() if l.strip()] if R.R7_LEDGER.exists() else []
    leases = [r for r in led if r.get("accounting") == "lease"]
    since = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(R.start_utc()))
    j = subprocess.run(["journalctl", "--user", "--utc", "--since", since, "--no-pager", "-q", "-o", "cat"], capture_output=True, text=True).stdout
    by = {}
    for line in j.splitlines():
        m = re.match(r"(r7-[\w-]+)\.service: Consumed (.*?) CPU time", line)
        if m:
            by[m.group(1)] = by.get(m.group(1), 0.0) + R.parse_systemd_duration(m.group(2)) / 3600.0
    k = subprocess.run(["journalctl", "-k", "--utc", "--since", since, "--no-pager", "-q"], capture_output=True, text=True).stdout
    alerts = [l for l in k.splitlines() if any(x in l.lower() for x in ("nvidia_uvm", "soft lockup", "general protection"))]
    disk = ps.check_disk_headroom(min_data2_gib=150.0, min_data_gib=100.0)
    out = {"measured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "gpu_stage_h": sum(r["gpu_h"] for r in leases), "lease_wait_h": sum(r.get("lease_wait_s", 0.0) for r in leases) / 3600.0,
           "peak_vram_gib": max([r.get("peak_vram_gb", 0.0) for r in leases] or [0.0]),
           "cpu_core_h": sum(by.values()), "cpu_core_h_by_unit": by, "r7_dir_gib": R.dir_size_gib(R.R7_ROOT),
           "data2_free_gib": disk["data2_free_gib"], "data_free_gib": disk["data_free_gib"],
           "wall_h": (time.time() - R.start_utc()) / 3600.0, "kernel_alert_lines": alerts,
           "limits": {"gpu_h": R.GPU_BUDGET_H, "cpu_core_h": R.CPU_BUDGET_H, "vram_gib": R.GPU_CAP_GIB, "disk_gib": R.DISK_CAP_GIB,
                      "data2_min_free_gib": 150.0, "data_min_free_gib": 100.0, "wall_h": R.WALL_LIMIT_H}}
    p = R.R7_ROOT / "resources.json"
    R.assert_writable(p)
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "kernel_alert_lines"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
