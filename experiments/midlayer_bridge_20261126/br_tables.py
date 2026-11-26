"""Generates every number on the Mid-Layer Bridge pages from result JSON files.

Pages carry markers  <!-- BEGIN BR_TABLES NAME -->  ...  <!-- END BR_TABLES NAME -->; this script
replaces the text between them. Every result file is checked against the current freeze hash
before use. Usage: python br_tables.py [page ...]   (default: every page that exists)
"""
from __future__ import annotations

import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.midlayer_bridge_20261126 import br_common as C  # noqa: E402

RES = C.OUT_ROOT / "results"
PAGES = C.PAGES_ROOT


def pts(x, nd=2):
    return "n/a" if x is None else f"{100.0 * float(x):.{nd}f}"


def f3(x, nd=3):
    return "n/a" if x is None else f"{float(x):.{nd}f}"


def ci(d, nd=2):
    return f"{pts(d['mean'], nd)} [{pts(d['lo'], nd)}, {pts(d['hi'], nd)}]"


def yes(b):
    return "yes" if b else "no"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def load(name, sha):
    p = RES / name
    return C.read_result(p, sha) if p.exists() else None


# ================================================================== B0
def b0_sections(sha, settings):
    S = {}
    d = load("b0_models.json", sha)
    dd = C.read_result(C.OUT_ROOT / "data" / "b0_data.json", sha)
    changes = [json.loads(x) for x in (C.OUT_ROOT / "settings-changes.jsonl").read_text().splitlines() if x.strip()]
    S["B0_FREEZE"] = "\n".join([
        f"- Freeze `frozen-settings.json` sha256 `{sha}`; versions recorded: {len(changes)} (each with its printed diff in `settings-changes.jsonl`).",
        *[f"  - {c['timestamp_utc']}: `{c['sha256'][:12]}…` — {c['reason']} ({len(c['diff'])} diff lines)" for c in changes],
    ])
    w, fw, mo = dd["wiki"], dd["fw120"], dd["monet"]
    rows = [["wiki_entities_10k", f"{w['selected']:,} titles", f"{w['rows_scanned']:,} chunk rows scanned, {w['unique_titles']:,} unique titles, {w['eligible']:,} eligible", f"`{w['sha256'][:12]}…`"],
            ["fw120_50k", f"{fw['rows']:,} chunks, {fw['documents']:,} documents", f"global rows {fw['global_row_range'][0]}–{fw['global_row_range'][1]} of round 5's reference role; {fw['adjacent_pairs']:,} adjacent same-document pairs; {fw['rows_with_sibling']:,} rows with a sibling", f"`{fw['sha256'][:12]}…`"],
            ["monet_pairs_50k", f"{mo['rows']:,} pairs ({mo['decoded']:,} images decoded)", f"median words: original {mo['median_words_original']:g}, Florence (stripped) {mo['median_words_florence']:g}; sources: " + ", ".join(f"{k} {v:,}" for k, v in mo["sources"].items()), f"`{mo['sha256'][:12]}…`"]]
    S["B0_DATA"] = table(["Manifest", "Rows", "Provenance", "sha256"], rows)
    srows = [[s, v["fw_docs_straddling_boundaries"], f"{v['fw_guard_candidates_before_cap']:,}", f"{v['fw_guard_rows']:,}"] for s, v in dd["splits"].items()]
    S["B0_SPLITS"] = table(["Split seed", "documents cut at a split boundary", "test chunks with a same-document sibling in the test pool", "guard rows used (cap)"], srows)
    if d:
        mrows = []
        for k, m in d["models"].items():
            spec = settings["models"][k]
            extra = ""
            if "chunk_run" in m:
                extra = f"BOS added: {yes(m['chunk_run']['bos_added'])}; special tokens per chunk (median): {m['chunk_run']['special_per_text_median']:g}; peak VRAM {m['peak_vram_gib_at_batch_tokens']} GiB at {m['batch_tokens']:,} tokens/batch"
            elif "final_equals_get_image_features_cos_min" in m:
                extra = f"final hook vs get_image_features cos min {m['final_equals_get_image_features_cos_min']:.7f}; input {m.get('pixel_values_shape')}"
            elif k == "dinov2":
                extra = f"input {m.get('pixel_values_shape')}"
            if k == "qwen25vl":
                extra = f"layers used {m['layers']}; visual tokens per image seen {m['visual_tokens_seen']}; {m['processor']}"
            mrows.append([f"`{spec['repo']}`", f"`{spec['revision'][:12]}…`", m.get("n_layers"), m.get("hidden"), yes(m.get("finite")), extra])
        S["B0_MODELS"] = table(["Model", "Revision", "Layers", "Hidden", "Finite", "Notes"], mrows)
        rrows = []
        names = {"qwen3emb_fw500": "Qwen3-Embedding, FineWeb-500 (round 1 check rows) vs saved", "qwen3emb_caption_original": "Qwen3-Embedding, MONET original captions vs round 6",
                 "qwen3emb_caption_florence": "Qwen3-Embedding, MONET Florence captions vs round 1", "jina_fw120": "Jina v5 nano, fp32, rope_theta 250,000 vs round 5 fw120",
                 "jina_fw120_default_dtype": "Jina v5 nano, environment default dtype, rope_theta 250,000 vs round 5 fw120", "nomic_fw120": "Nomic, bf16, 'search_document: ' vs round 5 fw120",
                 "siglip2_final_image": "SigLIP 2 final-projected image vs round 1 cache (measurement)"}
        for k, v in d["repro"].items():
            note = v.get("dtype", "")
            if "below_line" in v:
                b = v["below_line"]
                note += f"; rows below the line: {b['rows']} (cos batched {[round(x, 4) for x in b['cos_batched']]}, one at a time {[round(x, 4) for x in b['cos_single']]}, tokens {b['n_tokens']})"
            rrows.append([names.get(k, k), v["rows"], f"{v['cos_min']:.6f}", f"{v['cos_median']:.6f}", v["line"], "PASS" if v["passed"] else "FAIL", note])
        S["B0_REPRO"] = table(["Check", "Rows", "cos min", "cos median", "Line", "Result", "Notes"], rrows)
        S["B0_PASSED"] = "\n".join(f"- `{k}`: {yes(v)}" for k, v in d["passed"].items())
    tx = RES / "b0_tests.xml"
    if tx.exists():
        root = ET.parse(tx).getroot()
        ts = root.find("testsuite")
        cases = [(c.get("name"), "FAIL" if (c.find("failure") is not None or c.find("error") is not None) else "pass") for c in ts.findall("testcase")]
        S["B0_TESTS"] = f"`tests/test_br_core.py`: {ts.get('tests')} tests, {ts.get('failures')} failures, {ts.get('errors')} errors ({ts.get('timestamp')}).\n\n" + \
            table(["Test", "Result"], [[f"`{n}`", r] for n, r in cases])
    return S


# ================================================================== fill
def fill(page: Path, sections: dict[str, str]) -> list[str]:
    txt = page.read_text()
    missing = []
    for name in re.findall(r"<!-- BEGIN BR_TABLES (\w+) -->", txt):
        if name not in sections:
            missing.append(name)
            continue
        pat = re.compile(rf"(<!-- BEGIN BR_TABLES {name} -->)(.*?)(<!-- END BR_TABLES {name} -->)", re.S)
        txt = pat.sub(lambda m: m.group(1) + "\n" + sections[name] + "\n" + m.group(3), txt)
    C._atomic_write_bytes(page, txt.encode())
    return missing


def all_sections(sha, settings):
    S = {}
    S.update(b0_sections(sha, settings))
    for mod in ("b1", "b2", "b3", "report"):
        fn = globals().get(f"{mod}_sections")
        if fn is not None:
            try:
                S.update(fn(sha, settings))
            except FileNotFoundError:
                pass
    return S


def main() -> int:
    settings, sha = C.load_settings("tables")
    S = all_sections(sha, settings)
    pages = [Path(p) for p in sys.argv[1:]] or sorted(PAGES.glob("*.md"))
    for p in pages:
        miss = fill(p, S)
        print(f"{p.name}: filled; missing sections: {miss}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
