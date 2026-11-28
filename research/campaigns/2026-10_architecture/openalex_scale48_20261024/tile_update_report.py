"""Readable interpretation of the completed bounded tile-update experiment."""
from .common import *


def run():
    rp=ROOT/'reports/round05-tile-update-readout-v2.json';r=read(rp)
    assert r['status']=='complete' and len(r['records'])==24
    lines=['# Updating points inside a fixed tile','',
        'Warm refreshes improve independent-query local B15 in all six selected tiles, while changing every old point. '
        'Restricted refreshes move about one in eleven old points and have smaller, mixed recall gains.', '',
        'This experiment adds 10% arrivals to six purposively selected owners with 1,468–2,692 existing points each. '
        'Each has 128 independent public queries. Every point remains inside its original owner. '
        'The comparisons use local source-neighbor truth and local fractional budgets; they are separate from global-map benchmark scores.', '',
        '| Refresh | Hardware | B15 change across selected owners | Old points changed | Changed-point payload / full tile | Load and fitting time per owner |',
        '|---|---|---:|---:|---:|---:|']
    for arm,label in [('warm250','Warm 250'),('cold1000','Cold 1,000'),('restricted512','Restricted 512')]:
        a=[v for v in r['records'] if v['arm']==arm];assert len(a)==6
        delta=[100*v['query_delta_from_frozen_insertion'][0] for v in a]
        changed=[100*v['changed_old_fraction'] for v in a]
        patch=[100*v['patch_point_bytes']/v['whole_tile_point_bytes'] for v in a]
        seconds=[v['timing']['load_and_compute_seconds'] for v in a]
        lines.append(f'| {label} | {a[0]["hardware"]} | {min(delta):+.3f} to {max(delta):+.3f} pp | '
            f'{min(changed):.2f}–{max(changed):.2f}% | {min(patch):.2f}–{max(patch):.2f}% | '
            f'{min(seconds):.2f}–{max(seconds):.2f} s |')
    lines+=['', 'These are observed ranges, not confidence intervals or a representative population average. '
        'The figure shows the individual paired identity-family intervals. CPU and GPU timings are separate hardware measurements. '
        'Times exclude shared episode preparation and query placement; the tiny frozen-insertion timer is not end-to-end insertion latency. '
        'Payload counts include point records only, not network headers, compression or renderer overhead.', '',
        '![Tile quality, density, timing and payload](tile-update-tradeoffs.png)', '',
        '[Figure as SVG](tile-update-tradeoffs.svg) · [All local budgets, old/new fitted-point measures, density and displacement](tile-update-tradeoffs.csv)', '',
        'The corrected readout reconstructs identity-family groups from the bound metadata. It retains the original failed readout and '
        'changes no fit, query selection, insertion, truth or score. Reference populations and selected owner sizes are fixed; '
        'this experiment alone does not establish an update-cost scaling law for 4M-reference tiles.', '']
    doc=ROOT/'delivery/tile-update-tradeoffs.md';doc.write_text('\n'.join(lines))
    write(ROOT/'reports/tile-update-delivery-latest.json',dict(status='complete',input=bind(rp),
        figure=bind(ROOT/'reports/tile-update-figure-v1.json'),document=bind(doc),
        source=bind(Path(__file__)),observed_utc=now()))
    print('Tile-update interpretation exported for all 24 owner/arm conditions.',flush=True)


if __name__=='__main__':run()
