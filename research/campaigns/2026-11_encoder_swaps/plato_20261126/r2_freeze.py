"""Build round 2's frozen settings by code from round 1's final freeze and print the diff.

  python r2_freeze.py initial                      # first freeze (from round 1's e72d529c...)
  python r2_freeze.py amend --set KEY=JSON ... --reason TEXT   # later amendments, diff printed
"""
from __future__ import annotations

import argparse
import json
import sys

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126.r2_common import (  # noqa: E402
    R2_SETTINGS,
    build_r2_settings_from_round1,
    load_r2_settings,
    write_r2_settings,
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
        if R2_SETTINGS.exists():
            raise SystemExit("round-2 freeze exists; use amend")
        doc, _, r1_sha = build_r2_settings_from_round1()
        write_r2_settings(doc, reason=f"initial round-2 freeze built from round 1 final {r1_sha}")
        return 0
    if not a.reason:
        raise SystemExit("--reason required")
    doc, _ = load_r2_settings()
    for kv in a.set:
        k, v = kv.split("=", 1)
        _set(doc, k, json.loads(v))
    write_r2_settings(doc, reason=a.reason)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
