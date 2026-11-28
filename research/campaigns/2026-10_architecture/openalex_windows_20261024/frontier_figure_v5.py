"""Final exportable panels keep joint fitting and independent insertion separate."""
from .common import *
import numpy as np
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run():
    rp = ROOT/'registrations/frontier-figure-v5.json'
    reg = read(rp)
    records = []
    fig, axes = plt.subplots(3, 2, figsize=(18, 17), layout='constrained')
    fig.suptitle('OpenAlex: local layout quality depends on what is fitted', fontsize=20, fontweight='bold')
    for ax,group in zip(axes.ravel(),reg['groups']):
        items = []
        for item in group['items']:
            assert bind(item['score']['path']) == item['score']
            summary = read(item['score']['path'])
            recall = summary['global_recall'][:3]
            row = dict(group=group['key'],label=item['label'],recall=recall,score=item['score'],
                identity=summary.get('identity'),mode=summary.get('mode'),color=item['color'])
            items.append(row);records.append(row)
        values = 100*np.array([r['recall'][0] for r in items])
        ax.barh(np.arange(len(items)),values,color=[r['color'] for r in items],height=.62)
        ax.set_yticks(np.arange(len(items)),[r['label'] for r in items],fontsize=10)
        ax.invert_yaxis();ax.set_xlim(0,group['limit'])
        ax.set_xticks(group['ticks']);ax.set_xlabel('Recall of source top 15 within map top 15 (%)',fontsize=10)
        ax.set_title(group['title'],fontsize=13,fontweight='bold',pad=25)
        ax.spines[['top','right']].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='x',alpha=.13)
        for i,(value,row) in enumerate(zip(values,items)):
            ax.text(value+.3,i,f'{value:.2f}',va='center',fontsize=10)
            ax.text(group['broad_column'],i,f"{100*row['recall'][2]:.2f}",ha='center',va='center',fontsize=10,color='#555555')
        ax.text(group['broad_column'],-.7,'Top 2000',ha='center',fontsize=9,color='#555555')
    for ax in axes.ravel()[len(reg['groups']):]:
        ax.axis('off')
    axes.ravel()[-1].text(.02,.82, 'Invariants within each map', fontsize=16, fontweight='bold', transform=axes.ravel()[-1].transAxes)
    axes.ravel()[-1].text(.02,.68, '• Ownership freezes before each local fit\n• Global source top-15 recall denominator\n• Stable identities and fractional cutoff ties\n• Bound data, code and scoring receipts\n\nThe report separates fitted points, fitted references\nand independent queries. No protected test data\nwas opened during these adaptive experiments.', fontsize=12, va='top', linespacing=1.6, transform=axes.ravel()[-1].transAxes)
    fig.supxlabel('Exposed development results · '+reg['snapshot_utc'][:16].replace('T',' ')+' UTC. '
        'Compare methods within each panel.\nJoint panels fit queries and references. Panel C uses frozen 2M support; panel E fits references and inserts queries independently. '
        'Point estimates are exploratory; paired intervals and seed checks are in the report.',fontsize=10)
    for ext in ('png','svg','pdf'): fig.savefig(ROOT/'delivery'/f'frontier-v5.{ext}',dpi=180)
    plt.close(fig)
    with (ROOT/'delivery/frontier-v5.csv').open('w',newline='') as handle:
        writer=csv.writer(handle);writer.writerow(['condition','label','B15_percent','B250_percent','B2000_percent','source_path','sha256'])
        for row in records: writer.writerow([row['group'],row['label'],*[100*v for v in row['recall']],row['score']['path'],row['score']['sha256']])
    write(ROOT/'reports/frontier-figure-v5.json',dict(status='complete',records=records,
        registration=bind(rp),source=bind(Path(__file__)),completed_utc=now()))
    print('FRONTIER V5 COMPLETE',flush=True)


if __name__ == '__main__':
    run()
