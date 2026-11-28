"""Run several step scripts in order inside ONE outer GPU lease (each step's own lease is re-entrant
and becomes a no-op), so another agent cannot take the card between them. Order is preserved
(B3b only after B3a has written its results). Usage: br_chain.py <forecast_h> module [module ...]
"""
from __future__ import annotations

import importlib
import sys

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.midlayer_bridge_20261126 import br_common as C  # noqa: E402


def main() -> int:
    C.setup_env()
    C.load_settings("chain")
    forecast = float(sys.argv[1])
    mods = sys.argv[2:]
    with C.gpu_lease("br-chain:" + "+".join(mods), "midlayer bridge chained steps: " + ", ".join(mods), forecast_h=forecast, vram_gb=20):
        for m in mods:
            C.log("chain", f"start {m}")
            rc = importlib.import_module(f"experiments.midlayer_bridge_20261126.{m}").main()
            if rc:
                raise RuntimeError(f"{m} returned {rc}")
            C.log("chain", f"done {m}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
