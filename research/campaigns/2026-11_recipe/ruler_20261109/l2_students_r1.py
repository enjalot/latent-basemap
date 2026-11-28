import numpy as np
from experiments.ruler_20261109 import r1, r1_report
from basemap.ruler import score as S
for arm in ('P64_U8_L16', 'P1_U1_L16'):
    r1.score('openalex', arm, 4000000)
    z = np.load(r1.OUT / 'per-query/openalex' / arm / '4000000.npz'); e = r1_report.embedding('openalex', 4000000)
    out = {m: round(float(np.nanmean(z[m])) * 100, 2) for m in ('B15', 'B2000', 'R1%', 'in_top_0.1%', 'in_top_1%', 'sim_retention')}
    for lv in ('field', 'subfield', 'topic'):
        a, b, ret, lo, hi, n = S.bootstrap_ratio(z[f'vote_{lv}'].astype(float), e[f'vote_{lv}'].astype(float))
        out[f'{lv}_kept'] = (round(ret * 100, 1), round(lo * 100, 1), round(hi * 100, 1))
    print(arm, out, flush=True)
