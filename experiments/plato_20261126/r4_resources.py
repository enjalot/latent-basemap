"""Round 4 resource accounting -> plato-20261126-r4/resources.json (read by r4_tables.py).

GPU = wall time of round-4 lease rows in the ledger (occupancy, not utilisation). CPU = systemd's
"Consumed ... CPU time" journal line for every r4-* user unit since the round-4 start (interactive
helper commands not counted). Peak VRAM = in-process torch peak per lease (subprocess VRAM, e.g.
the e-means worker, not counted). Disk = live du of the round-4 folder; free space by df.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r4_common as R  # noqa: E402


def parse_cpu(s: str) -> float:
    tot = 0.0
    for v, u in re.findall(r"([\d.]+)(min|ms|us|h|s)", s):
        tot += float(v) * {"h": 3600, "min": 60, "s": 1, "ms": 1e-3, "us": 1e-6}[u]
    return tot


def main() -> int:
    since = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(R.start_utc()))
    out = subprocess.run(["journalctl", "--user", "--utc", "--since", since, "--no-pager", "-q"], capture_output=True, text=True).stdout
    units = {}
    for line in out.splitlines():
        m = re.search(r"(r4-[\w-]+)\.service: Consumed (.+?) CPU time", line)
        if m:
            units[m.group(1)] = units.get(m.group(1), 0.0) + parse_cpu(m.group(2))
    gpu_h, peak = 0.0, 0.0
    for line in R.R4_LEDGER.read_text().splitlines():
        r = json.loads(line)
        if r.get("accounting") == "lease":
            gpu_h += float(r["gpu_h"]); peak = max(peak, float(r.get("peak_vram_gb", 0)))
    res = {"gpu_stage_h": round(gpu_h, 4), "peak_vram_gib": peak, "cpu_core_h_by_unit": {k: round(v / 3600, 4) for k, v in units.items()},
           "cpu_core_h": round(sum(units.values()) / 3600, 4), "r4_dir_gib": round(R.dir_size_gib(R.R4_ROOT), 3),
           "data2_free_gib": round(shutil.disk_usage("/data2").free / 1024 ** 3, 1), "data_free_gib": round(shutil.disk_usage("/data").free / 1024 ** 3, 1),
           "wall_h": round((time.time() - R.start_utc()) / 3600, 3), "limits": {"gpu_h": 5.0, "cpu_core_h": 40.0, "vram_gib": 26.0, "disk_gib": 25.0,
                                                                                 "data2_min_free_gib": 150.0, "data_min_free_gib": 100.0, "wall_h": 6.0},
           "measured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    kern = subprocess.run(["journalctl", "-k", "--utc", "--since", since, "--no-pager", "-q"], capture_output=True, text=True).stdout
    res["kernel_alert_lines"] = [l for l in kern.splitlines() if re.search(r"nvidia_uvm|soft lockup|general protection", l, re.I)]
    R.assert_writable(R.R4_ROOT / "resources.json")
    (R.R4_ROOT / "resources.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
