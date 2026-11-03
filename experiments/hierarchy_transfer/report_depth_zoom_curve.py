"""Complete descriptive response curves; no chosen threshold or new interval."""
import os
from pathlib import Path
import time
from common import H, guard, write, sha, now
from audit_final_fresh_campaign import Audit
from depth_zoom_curve_math import PREFIX, BUDGETS, MAPS, PAIRS, PANELS, bytes_guard
from report_depth_resolution import rows, NAMES

LABELS = {'fine16':'Local16', 'fine64_route_only':'16 coordinates / 64 routing', 'fine64_refit':'Local64',
          'parent263':'Parent263', 'flat413':'Flat413', 'flat563':'Flat563'}


def run():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit()
    root, summary, _ = a.stage(PREFIX+'audit-v1')
    means = rows(root/'all-map-means.csv'); contrasts = rows(root/'all-descriptive-contrasts.csv')
    matched = rows(root/'population-fraction-comparisons.csv')
    figures = {}; shown_means = []; shown_contrasts = []; shown_matched = []; shown_losses = []
    styles = [('main',2,'#176b61','-'),('main',3,'#176b61','--'),('wide',2,'#c46e29','-'),('wide',3,'#c46e29','--')]

    def save(fig,stem):
        for extension in ['png','svg']:
            path=out/(stem+'.'+extension);fig.savefig(path,dpi=125);figures[path.name]=sha(path)
        plt.close(fig)

    def decorate(fig,axes,title,footer):
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper center',ncol=4,bbox_to_anchor=(.55,.966),fontsize=8)
        fig.suptitle(title+'\n'+footer,fontsize=12,y=.995)
        fig.tight_layout(rect=[0,0,1,.945])

    def panel(pairs,field,stem,ledger):
        fig,axes=plt.subplots(len(pairs),4,figsize=(18,2.55*len(pairs)+1.1),squeeze=False)
        for i,(candidate,control) in enumerate(pairs):
            for j,name in enumerate(PANELS):
                guard();ax=axes[i,j]
                for population,dimension,colour,line in styles:
                    chosen=sorted([r for r in contrasts if r['candidate']==candidate and r['control']==control and r['representation']==name and r['population']==population and int(r['dimension'])==dimension],key=lambda r:int(r['budget']))
                    assert [int(r['budget']) for r in chosen]==BUDGETS;ledger.extend(chosen)
                    scale=100 if field=='query_loss_fraction' else 1
                    ax.plot(BUDGETS,[scale*float(r[field]) for r in chosen],color=colour,ls=line,marker='.',ms=3,lw=1.1,label=f'{population} {dimension}D')
                ax.set_xscale('log');ax.axhline(0,color='#444',lw=.5)
                ax.set_title(NAMES[name]+f' | {LABELS[candidate]} − {LABELS[control]}',fontsize=7)
                ax.set_xlabel('Map-neighbor budget B',fontsize=8);ax.set_ylabel('Queries losing recall, %' if scale==100 else 'Recall difference, pp',fontsize=8)
                ax.tick_params(labelsize=7);ax.grid(alpha=.15)
                if scale==100:ax.set_ylim(0,100)
        decorate(fig,axes,'Fixed-map zoom curves | 262K and 1M references | exposed development queries',
                 'Descriptive means/fractions only. No new intervals, chosen crossover, interpolated threshold or continuous-zoom claim.')
        save(fig,stem)

    panel(PAIRS[:4],'delta_pp','depth-zoom-resolution',shown_contrasts)
    panel(PAIRS[4:],'delta_pp','depth-zoom-flat-controls',shown_contrasts)
    panel(PAIRS,'query_loss_fraction','depth-zoom-individual-losses',shown_losses)
    fig,axes=plt.subplots(len(MAPS),4,figsize=(18,2.45*len(MAPS)+1.1),squeeze=False)
    for i,label in enumerate(MAPS):
        for j,name in enumerate(PANELS):
            ax=axes[i,j]
            for population,dimension,colour,line in styles:
                chosen=sorted([r for r in means if r['map']==label and r['representation']==name and r['population']==population and int(r['dimension'])==dimension],key=lambda r:int(r['budget']))
                assert [int(r['budget']) for r in chosen]==BUDGETS;shown_means.extend(chosen)
                ax.plot(BUDGETS,[float(r['recall_percent']) for r in chosen],color=colour,ls=line,marker='.',ms=3,lw=1.1,label=f'{population} {dimension}D')
                ax.axhline(float(chosen[0]['source_coverage_percent']),color=colour,ls=line,lw=.6,alpha=.3)
            ax.set_xscale('log');ax.set_ylim(0,100);ax.set_title(NAMES[name]+' | '+LABELS[label],fontsize=9)
            ax.set_xlabel('Map-neighbor budget B',fontsize=8);ax.set_ylabel('Source15 recall, %',fontsize=8);ax.tick_params(labelsize=7);ax.grid(alpha=.15)
    decorate(fig,axes,'All six fixed maps | all 1,152 descriptive map/budget/case means',
             'Faint horizontal lines are source-view coverage ceilings. Reference population changes candidates and source truth together.')
    save(fig,'depth-zoom-all-recall')
    fig,axes=plt.subplots(len(PAIRS),4,figsize=(18,2.45*len(PAIRS)+1.1),squeeze=False)
    for i,(candidate,control) in enumerate(PAIRS):
        for j,name in enumerate(PANELS):
            ax=axes[i,j]
            for dimension,colour,line in [(2,'#176b61','-'),(3,'#c46e29','--')]:
                chosen=sorted([r for r in matched if r['candidate']==candidate and r['control']==control and r['representation']==name and int(r['dimension'])==dimension],key=lambda r:int(r['main_budget']))
                assert len(chosen)==9;shown_matched.extend(chosen)
                ax.plot([int(r['main_budget']) for r in chosen],[float(r['response_difference_pp']) for r in chosen],color=colour,ls=line,marker='.',ms=3,lw=1.1,label=f'{dimension}D')
            ax.set_xscale('log');ax.axhline(0,color='#444',lw=.5)
            ax.set_title(NAMES[name]+f' | {LABELS[candidate]} − {LABELS[control]}',fontsize=7)
            ax.set_xlabel('Main budget B; wide budget = 4B',fontsize=8);ax.set_ylabel('Wide effect − main effect, pp',fontsize=8);ax.tick_params(labelsize=7);ax.grid(alpha=.15)
    decorate(fig,axes,'Equal fractions of the reference population | all576 paired response cells',
             'Positive means a larger gain or smaller loss. Original effects accompany every CSV row. This does not isolate density alone.')
    save(fig,'depth-zoom-population-fractions')
    identity=lambda r:tuple((k,str(v)) for k,v in sorted(r.items()))
    for displayed,original in [(shown_means,means),(shown_contrasts,contrasts),(shown_losses,contrasts),(shown_matched,matched)]:
        assert len(displayed)==len(original) and sorted(map(identity,displayed))==sorted(map(identity,original))
    write(out/'figure-source-rows.json',dict(means=shown_means,contrasts=shown_contrasts,population_fraction_responses=shown_matched))
    write(out/'bindings.json',a.bindings)
    write(out/'summary.json',dict(status='complete',utc=now(),seconds=time.monotonic()-tick,
                                  descriptive_mean_rows=len(means),descriptive_contrast_rows=len(contrasts),population_fraction_comparisons=len(matched),
                                  all_individual_loss_rows_displayed=len(shown_losses),figures=figures,
                                  files={'figure-source-rows.json':sha(out/'figure-source-rows.json')},bindings_sha256=sha(out/'bindings.json'),
                                  verified_bindings=len(a.bindings),artifact_bytes=bytes_guard(),no_new_inference_or_selection=True,
                                  scope='All descriptive curves and original rows displayed. No acceptance decision; visual review still required.'))


if __name__=='__main__':run()
