"""Render bounded native recipe and index-reload observations."""
from .common import *


def append(lines):
    lines+=['','## Paired recipe utility','',
        'These exploratory intervals compare each complete native recipe with the corresponding A1M neural map at its full650874-update horizon. The same clean1M reference truth and4096 development queries are paired. Conditional family intervals do not estimate fit/draw variability; work and sampler differences prevent a pure architecture interpretation. All other roles, six budgets, zero rates, inverse requirements, severity and map-neighbor agreement remain in the source.',
        '', '| Space / neural width | Native minus neural B15 (pp) [95% CI] | B250 (pp) [95% CI] | B2000 (pp) [95% CI] |', '|---|---|---|---|']
    count=0
    for p in sorted((ROOT/'contrasts').glob('native-minus-neural-*-v1.json')):
        r=read(p)
        if r.get('status')!='complete':continue
        count+=1;f=r['groups']['dev']['contrasts']['native_recipe_minus_neural']['features'];values=[]
        for key in ['recall:B15','recall:B250','recall:B2000']:
            a=f[key];lo,hi=a['ci95_percentile'];values.append(f"{100*a['mean_change']:+.3f} [{100*lo:+.3f}, {100*hi:+.3f}]")
        lines.append(f"| [{r['dataset']} / {r['width']}]({p}) | "+' | '.join(values)+' |')
    if not count:lines.append('| Pending qualified paired profiles | — | — | — |')
    failure=ROOT/'jobs/15d-native-search-openalex-ram-v2/receipt.json'
    if failure.exists() and read(failure).get('status')=='failed':
        lines+=['','## OpenAlex search reload failure','',
            'The first OpenAlex RAM-index search execution failed exact calibration neighbor/similarity parity after reload, before a usable search result or insertion. Its accuracy gate had passed; the failed attempt remains charged. The original bit-exact gate is unchanged. [Failed execution]('+str(failure)+') (gsv).',
            '', 'A separately registered bounded diagnostic rebuilds one index, records repeated calls on original and restored state, compares full serialized bytes and recomputes changed-query candidate unions in FP64. It uses only the original256 calibration queries. It cannot recover the retired failed-index bytes or certify future determinism. It does not itself authorize insertion. [Diagnostic registration]('+str(ROOT/'registrations/U1-native-reload-diagnostic-v1.json')+') (gsv).']
    p=ROOT/'reports/native-reload-diagnostic-openalex-v1.json'
    if p.exists() and read(p).get('status')=='complete':
        r=read(p);s=r['serialization'];lines+=['',
            f"Full serialization after reload is byte-identical: **{s['bit_exact_bytes']}**. Original/restored bytes: {s['original_bytes']:,}/{s['restored_bytes']:,}. Across recorded searches, **{r['changed_output_queries']}/256 queries** change a selected neighbor or reported similarity relative to the first original call. Candidate variation that leaves selected outputs unchanged is reported separately.",'',
            '| Search versus first original | Changed selected-neighbor rows | Changed similarity rows | Changed sorted-candidate rows | Maximum ordered similarity difference |', '|---|---:|---:|---:|---:|']
        for name,c in r['comparisons_to_first_original'].items():lines.append(f"| {name} | {c['changed_neighbor_rows']} | {c['changed_similarity_rows']} | {c['changed_candidate_rows']} | {c['maximum_ordered_similarity_difference']:.7g} |")
        lines+=['','Identical serialized bytes would support intact index state even if search outputs vary; unstable calls on the same index would locate the issue before serialization. Neither observation silently relaxes the failed parity gate. The retained FP64 candidate witnesses distinguish candidate misses from near-tied or arithmetic-sensitive ordering. [Complete diagnostic and arrays]('+str(p)+') (gsv).']
    return lines
