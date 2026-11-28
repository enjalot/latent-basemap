"""Markdown tables for the T6 learning page from OUT/report.json (run after lp.py report)."""
import json
from pathlib import Path

R = json.loads(Path('/data2/latent-basemap-research/local-placement-20261121/report.json').read_text())
KS = (15, 100, 400, 2000, 10000)


def ci(v, d=2):
    return f"{v[0]:+.{d}f} ({v[1]:+.{d}f}, {v[2]:+.{d}f})"


for ds in ('openalex', 'monet', 'minilm'):
    rows = R[ds]['rows']; m = rows['ms10']
    print(f"\n### {ds}\n")
    hdr = "| Arm | B15 | Δ B15 (95% CI) | Top 0.1% | Δ Top 0.1% | Wider 15 / 100 / 400 / 2k / 10k | R1% | Δ R1% |" + (" Topic ret. | Δ topic |" if ds == 'openalex' else "") + " Leaves > 300 | Offline CPU-s (4M) | p50 / p95 ms |"
    print(hdr); print("|" + " --- |" * (hdr.count('|') - 1))
    for arm, r in rows.items():
        t = r['timing']; cpu = t.get('offline_total_cpu_s_4m'); lat = f"{t['p50_ms']:.3f} / {t['p95_ms']:.3f}" if 'p95_ms' in t else '–'
        wide = ' / '.join(f"{r[f'wide{k}']:.1f}" for k in KS)
        name = f"**{arm}**" if arm == 'ms10' else arm
        line = f"| {name} | {r['B15']:.2f} | {ci(r['d_B15']) if arm != 'ms10' else '–'} | {r['in_top_0.1%']:.2f} | {ci(r['d_in_top_0.1%']) if arm != 'ms10' else '–'} | {wide} | {r['R1%']:.2f} | {ci(r['d_R1%']) if arm != 'ms10' else '–'} |"
        if ds == 'openalex':
            line += f" {r['topic_retention']:.1f} | {ci(r['d_topic_retention'], 1) if arm != 'ms10' else '–'} |"
        line += f" {100 * r['occupancy']['share_in_leaves_over_300']:.1f}% | {cpu:,.0f} |" if cpu else f" {100 * r['occupancy']['share_in_leaves_over_300']:.1f}% | – |"
        print(line + f" {lat} |")
print("\nadvancing:", R['advancing'])
