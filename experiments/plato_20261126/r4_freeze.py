"""Build round 4's frozen settings by code from round 3's final freeze and print the diff.

  python r4_freeze.py initial
  python r4_freeze.py amend --set KEY=JSON ... --reason TEXT
"""
from __future__ import annotations

import argparse
import json
import sys

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126.r4_common import (  # noqa: E402
    R4_SETTINGS,
    build_r4_settings_from_round3,
    load_r4_settings,
    write_r4_settings,
)


def _set(doc: dict, dotted: str, value) -> None:
    cur = doc
    parts = dotted.split(".")
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["initial", "amend"])
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--reason", default="")
    a = ap.parse_args()
    if a.mode == "initial":
        if R4_SETTINGS.exists():
            raise SystemExit("round-4 freeze exists; use amend")
        doc, _, r3_sha = build_r4_settings_from_round3()
        write_r4_settings(doc, reason=f"initial round-4 freeze built from round 3 final {r3_sha}")
        return 0
    if not a.reason:
        raise SystemExit("--reason required")
    doc, _ = load_r4_settings()
    for kv in a.set:
        k, v = kv.split("=", 1)
        _set(doc, k, json.loads(v))
    write_r4_settings(doc, reason=a.reason)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
