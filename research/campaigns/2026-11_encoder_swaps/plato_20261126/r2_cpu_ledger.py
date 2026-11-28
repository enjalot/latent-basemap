"""Book CPU core-hours of round 2's systemd units into the round-2 ledger (once per unit), from the
`Consumed ... CPU time` line systemd writes when a unit stops; also record the wall clock so far."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r2_common as C  # noqa: E402

UNITS = ["plato-r2-t1", "plato-r2-rooms", "plato-r2-t2t5", "plato-r2-seedext", "plato-r2-t5maps"]


def parse_cpu(text: str) -> float | None:
    m = re.findall(r"Consumed (.*?) CPU time", text)
    if not m:
        return None
    s = m[-1]
    tot = 0.0
    for val, unit in re.findall(r"([\d.]+)(h|min|ms|s)", s):
        v = float(val)
        tot += {"h": 3600, "min": 60, "s": 1, "ms": 0.001}[unit] * v
    return tot / 3600.0


def main() -> int:
    done = set()
    if C.R2_LEDGER.exists():
        for line in C.R2_LEDGER.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("accounting") == "cpu_unit":
                    done.add(r["step"])
    since = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(C.start_utc()))
    for u in UNITS:
        step = f"cpu:{u}"
        if step in done:
            continue
        out = subprocess.run(["journalctl", "--user", "-u", f"{u}.service", "--since", since, "--no-pager", "-q"],
                             capture_output=True, text=True).stdout
        h = parse_cpu(out)
        active = subprocess.run(["systemctl", "--user", "is-active", "-q", u]).returncode == 0
        if h is None or active:
            print(f"{u}: not finished or no CPU line (active={active})")
            continue
        C.ledger({"step": step, "accounting": "cpu_unit", "cpu_core_h": round(h, 5), "notes": "systemd 'Consumed ... CPU time'"})
        print(f"{u}: {h:.3f} core-h")
    wall = (time.time() - C.start_utc()) / 3600.0
    (C.R2_ROOT / "resources_wall.json").write_text(json.dumps({"wall_h": round(wall, 3), "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
    print(f"wall {wall:.2f} h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
