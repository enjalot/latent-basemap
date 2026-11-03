"""Card-004 fail-closed DONE validator (single source of truth for the orchestrator + its mock test). Exits 0 ONLY
if: every --present file exists & nonempty; every --fresh file exists, nonempty AND has mtime >= --run-start (produced
by THIS invocation, not a stale preexisting artifact); and the --compare JSON has the complete required metrics, all
numeric values FINITE, and a BOOLEAN OVERALL_PREREG_GATE_PASS. A valid gate=false is an honest completed experiment
(exit 0, prints the gate). Any failure -> nonzero exit + a concrete reason on stderr. No GPU.
Usage: validate_card004_done.py --compare <json> --run-start <epoch> --present a,b --fresh c,d
"""
import argparse, json, math, os, sys


def finite_all(o):
    if isinstance(o, bool):
        return True
    if isinstance(o, (int, float)):
        return math.isfinite(o)
    if isinstance(o, dict):
        return all(finite_all(v) for v in o.values())
    if isinstance(o, list):
        return all(finite_all(v) for v in o)
    return True  # strings/None ok


def fail(msg):
    print(f"FAIL-CLOSED: {msg}", file=sys.stderr); sys.exit(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", required=True); ap.add_argument("--run-start", type=int, required=True)
    ap.add_argument("--present", default=""); ap.add_argument("--fresh", default="")
    ap.add_argument("--require-keys", default="reception_per_cohort,reception_gates,movement_fixed_radius,chinese_gains,paired_cis")
    a = ap.parse_args()
    for f in [x for x in a.present.split(",") if x]:
        if not (os.path.isfile(f) and os.path.getsize(f) > 0):
            fail(f"required file missing/empty: {f}")
    for f in [x for x in a.fresh.split(",") if x]:
        if not (os.path.isfile(f) and os.path.getsize(f) > 0):
            fail(f"required fresh file missing/empty: {f}")
        if int(os.path.getmtime(f)) < a.run_start:
            fail(f"STALE {f}: mtime {int(os.path.getmtime(f))} < run_start {a.run_start} (prior run's output, not this invocation)")
    try:
        d = json.load(open(a.compare))
    except Exception as e:
        fail(f"compare JSON unreadable: {e}")
    for k in [x for x in a.require_keys.split(",") if x]:
        if not d.get(k):
            fail(f"compare JSON missing/empty metric block: {k}")
    if not isinstance(d.get("OVERALL_PREREG_GATE_PASS"), bool):
        fail("OVERALL_PREREG_GATE_PASS is not a boolean")
    if not finite_all(d):
        fail("compare JSON contains non-finite (NaN/Inf) values")
    print(f"VALID: OVERALL_PREREG_GATE_PASS={d['OVERALL_PREREG_GATE_PASS']} (a valid false is an honest completed experiment)")
    sys.exit(0)


if __name__ == "__main__":
    main()
