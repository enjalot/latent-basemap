"""Index every registered round, literature adaptation and completed readout."""
from .common import *
import re
import csv
import sys


def run(tag):
    rounds = []
    for path in sorted((ROOT/'registrations').glob('round*-v1.json')):
        match = re.fullmatch(r'round(\d+)-v1.json', path.name)
        if not match: continue
        number = int(match[1]);reg = read(path)
        assert isinstance(reg.get('unusual_idea'), dict) and reg['unusual_idea'].get('name')
        reports = []
        for report_path in sorted((ROOT/'reports').glob(f'round{number}-*.json')):
            value = read(report_path)
            records = value.get('records', [])
            summaries = []
            if isinstance(records, list):
                for row in records:
                    if 'global_recall' not in row: continue
                    comparisons = {label:{key:v[key] for key in ['difference','ci95','guards'] if key in v}
                        for label,v in row.get('comparisons',{}).items()}
                    summaries.append(dict(name=row.get('name'), identity=row.get('identity'),
                        recall=row['global_recall'][:3], score=row.get('score'), comparisons=comparisons))
            reports.append(dict(binding=bind(report_path), status=value.get('status'),
                mode=value.get('mode'), completed_utc=value.get('completed_utc'), results=summaries))
        decisions = []
        for decision_path in sorted((ROOT/'registrations').glob(f'round{number}-*.json')):
            if not any(word in decision_path.name for word in ['selection','stop','recovery','correction','admission','decision']): continue
            value = read(decision_path)
            decisions.append(dict(binding=bind(decision_path), details=value))
        rounds.append(dict(round=number, registration=bind(path), created_utc=reg.get('created_utc'),
            question=reg.get('question'), unusual_idea=reg['unusual_idea'], reports=reports, decisions=decisions))
    rounds.sort(key=lambda value:value['round'])
    assert [r['round'] for r in rounds] == list(range(1, len(rounds)+1))
    out = ROOT/'delivery'/f'{tag}-rounds.json'
    assert not out.exists()
    write(out, dict(status='complete', snapshot_utc=now(), rounds=rounds,
        every_registered_round_has_related_literature_adaptation=True,
        interpretation='Results are exploratory development comparisons. Repeated readouts may index the same coordinates; report count is not an independent-experiment count.',
        source=bind(Path(__file__))))
    with (ROOT/'delivery'/f'{tag}-rounds.csv').open('w', newline='') as handle:
        writer=csv.writer(handle)
        writer.writerow(['round','question','unusual_idea','literature','registration','completed_report_count','decision_count'])
        for row in rounds:
            idea=row['unusual_idea'];sources=idea.get('sources',[idea.get('source','')])
            writer.writerow([row['round'],row['question'],idea['name'],' | '.join(sources),row['registration']['path'],len(row['reports']),len(row['decisions'])])
    print('ROUND CATALOG COMPLETE', len(rounds), str(out), flush=True)


if __name__ == '__main__':
    run(sys.argv[1])
