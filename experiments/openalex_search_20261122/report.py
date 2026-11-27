"""Markdown tables from the S3 / S4 results (any env with numpy): python report.py equal [dev|typed]"""
import json, sys
from pathlib import Path

OUT = Path('/data2/latent-basemap-research/openalex-search-20261122'); S4 = OUT / 's4'


def equal(which='dev'):
    rows = []
    for idx in ('ivfpq_default', 'ivfpq_e15'):
        p = S4 / f'lance-points-{idx}-{which}.json'
        if not p.exists():
            continue
        for x in json.loads(p.read_text()):
            if x['refine_factor'] == 20 and x['k'] == 10:
                rows.append((f'Lance {idx.replace("ivfpq_", "")}, nprobes {x["nprobes"]}, refine 20', x['works_scanned'], x['partition_recall10'], x['recall'],
                             None, (x['code_kib'] + x['refine_kib']) / 1024, f"{x['nprobes']} + {x['nprobes'] and 200}"))
    for L in (15, 18, 20):
        p = S4 / f'tree-sim-{L}-{which}.json'
        if not p.exists():
            continue
        for d in json.loads(p.read_text()):
            if d['R'] != 1600:
                continue
            rows.append((f'own 2^{L}, N {d["N"]}', d['works_scanned'], d['partition_recall10'], d['recall10_exact_rerank'], d['recall10_int4_rerank'],
                         (d['code_kib'] + d['rerank_kib_int4']) / 1024, f"{d['requests_one_per_node']:.0f} ({d['requests_contiguous']:.0f}) + {d['rerank_requests']:.0f}"))
    rows.sort(key=lambda r: r[1])
    print('| setting | works scanned | partition recall@10 | recall@10 (Lance; own: PQ32 + exact rerank of 1,600) | own: int4 rerank | MB fetched (codes + rerank) | range requests (codes, contiguous in tree order) + rerank |')
    print('| --- | ---: | ---: | ---: | ---: | ---: | --- |')
    for r in rows:
        f = lambda v, n=3: '' if v is None else (f'{v:.{n}f}' if isinstance(v, float) else str(v))
        print(f'| {r[0]} | {r[1]:,.0f} | {f(r[2])} | {f(r[3])} | {f(r[4])} | {r[5]:.2f} | {r[6]} |')


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
