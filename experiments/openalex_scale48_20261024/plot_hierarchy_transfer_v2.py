"""Show the hierarchy quality/loading tradeoff in both evaluated populations."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from experiments.benchmark_20261019.review_development_reports import bootstrap
import numpy as np
import csv
import sys

REG=ROOT/'registrations/hierarchy-transfer-figure-v2.json'
OUT=ROOT/'reports/hierarchy-transfer-figure-v2.json'
METHOD='querygeometry_source15_r1'
PANELS=[(1000000,'heldout-1000000','1M heldout references',{
    'METIS':'round03-reference-best-basis-gate-v1.json',
    'PageRank':'round06-pagerank-gate-v1.json',
    'Portfolio':'round07-portfolio-gate-v1.json'}),
    (4000000,'projection-4000000','4M projection references',{
    'METIS':'round03-reference-best-basis-4m-gate-v1.json',
    'PageRank':'round06-pagerank-4m-gate-v1.json',
    'Portfolio':'round07-portfolio-4m-gate-v1.json'})]


def stage():
    deps=[ROOT/'reports'/name for _,_,_,families in PANELS for name in families.values()]
    immutable(REG,dict(status='registered',gate_reports=list(map(str,deps)),
        predecessor=bind(ROOT/'registrations/hierarchy-transfer-figure-v1.json'),
        metadata_correction='Reference count comes from the bound global score;tile summaries bind that score butdo not duplicate the count field. No plotted numerical metric changes.',
        population_note='The1M heldout and4M projection populations are different roles,not a nested-reference pair. Show each parent-relative tradeoff separately;do not fit a scaling exponent through these two populations.',
        uncertainty='Use the existing paired public identity-family recall intervals. Recompute paired coverage intervals on the same4096queries. No selection correction orfit-seed uncertainty.',
        metric_note='Figure shows B15,B2000,FFR0.1% andtile source-neighbor coverage;CSV retains allsix retrieval/FFR outcomes. Loading is a mean point estimate,not a confidence band.',
        source=bind(Path(__file__)),registered_utc=now()))
    job('hierarchy-transfer-figure-v2',[PYTHON,'-m',MODULE+'.plot_hierarchy_transfer_v2','run'],
        seconds=300,threads=2,memory=3,disk=.03,outputs=[OUT],dependencies=[REG,*deps],priority=95)
    validate(read(ROOT/'specs/hierarchy-transfer-figure-v2.job.json'),read(ROOT/'campaign.json'))


def run():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    reg=read(REG);assert reg['source']==bind(Path(__file__))
    md=read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']
    assert bind(md['groups']['path'])==md['groups'];groups=np.load(md['groups']['path'])
    def array(binding):
        assert bind(binding['path'])==binding
        return np.load(binding['path'])
    colors={'METIS':'#35699a','PageRank':'#bd7138','Portfolio':'#368565'}
    labels=['B15','B250','B2000','FFR0.01pct','FFR0.1pct','FFR1pct']
    fig,axes=plt.subplots(2,4,figsize=(15.5,8.5))
    plt.rcParams.update({'svg.fonttype':'none','font.family':'DejaVu Sans'})
    rows=[];inputs=[]
    for row_index,(count,panel,panel_label,families) in enumerate(PANELS):
        shared_parent=None
        for family,filename in families.items():
            gp=ROOT/'reports'/filename;gate=read(gp);assert gate['status']=='complete';inputs.append(bind(gp))
            if 'parent_comparison' in gate:cb=gate['parent_comparison']
            else:cb=gate.get('paired_comparison',gate.get('paired_parent_comparison'))
            assert cb is not None and bind(cb['path'])==cb;comparison=read(cb['path'])
            control=read(comparison['control']['path']);assert bind(comparison['control']['path'])==comparison['control']
            if shared_parent is None:shared_parent=comparison['control']
            assert shared_parent==comparison['control']
            parent_name=control['identity']['model']
            parent_tile_path=ROOT/'tile-scores'/parent_name/METHOD/panel/'summary.json';parent=read(parent_tile_path)
            assert parent['global_score']==comparison['control'];parent_coverage=array(parent['arrays']['coverage'])
            points=[]
            for arm in ['b0005','b0010']:
                g=next(v for v in gate['records'] if v['arm']==arm)
                c=next(v for v in comparison['records'] if v['name']==arm)
                score=read(c['score']['path']);assert bind(c['score']['path'])==c['score']
                name=score['identity']['model'];tp=ROOT/'tile-scores'/name/METHOD/panel/'summary.json';tile=read(tp)
                assert score['reference_count']==count and tile['global_score']==c['score']
                for key in ['truth','query_ids_sha256','reference_ids_set_sha256']:
                    assert tile['identity'][key]==parent['identity'][key]
                values=array(score['arrays']['recall']);base=array(control['arrays']['recall'])
                np.testing.assert_allclose((values-base).mean(0),c['differences'],atol=2e-15,rtol=0)
                coverage=array(tile['arrays']['coverage'])-parent_coverage
                ci=bootstrap(coverage,groups).tolist()
                saving=1-tile['loaded_references']['mean']/parent['loaded_references']['mean']
                delta=np.r_[np.asarray(c['differences'])[[0,2,4]],coverage.mean()]
                intervals=np.asarray([c['ci95'][j] for j in [0,2,4]]+[ci])
                points.append((arm,saving,delta,intervals))
                record=dict(reference_count=count,reference_panel=panel,family=family,budget=arm,
                    leaves=g['leaves'],mean_loaded=tile['loaded_references']['mean'],
                    parent_mean_loaded=parent['loaded_references']['mean'],relative_loading_reduction=saving,
                    source_coverage=tile['source_neighbor_coverage']['mean'],coverage_difference=float(coverage.mean()),
                    coverage_difference_ci_low=ci[0],coverage_difference_ci_high=ci[1],
                    score_path=c['score']['path'],tile_path=str(tp),parent_score_path=comparison['control']['path'])
                for j,label in enumerate(labels):
                    record[label]=c['means'][j];record[label+'_difference']=c['differences'][j]
                    record[label+'_difference_ci_low']=c['ci95'][j][0];record[label+'_difference_ci_high']=c['ci95'][j][1]
                rows.append(record)
            for j,ax in enumerate(axes[row_index]):
                xs=[100*v[1] for v in points];ys=[100*v[2][j] for v in points]
                ax.plot(xs,ys,color=colors[family],alpha=.7,linewidth=.9)
                for arm,saving,delta,interval in points:
                    low,high=100*interval[j];mean=100*delta[j]
                    assert low<=mean+1e-10 and mean<=high+1e-10
                    ax.errorbar(100*saving,mean,yerr=[[max(0,mean-low)],[max(0,high-mean)]],
                        marker='o' if arm=='b0005' else 's',markersize=5,
                        markerfacecolor='white' if arm=='b0005' else colors[family],
                        color=colors[family],capsize=2,elinewidth=.9)
        for j,ax in enumerate(axes[row_index]):
            ax.scatter([0],[0],marker='*',color='.3',s=55,zorder=4)
            ax.axhline(0,color='.6',linewidth=.7,linestyle=':');ax.grid(alpha=.12)
            ax.set_xlabel('Mean loading reduction (%)')
            ax.spines[['top','right']].set_visible(False)
            if row_index==0:ax.set_title(['B15','B2000','FFR at 0.1%','Tile source-neighbor coverage'][j])
        axes[row_index,0].set_ylabel(panel_label+'\nChange from parent (percentage points)')
    handles=[Line2D([0],[0],color=color,label=family) for family,color in colors.items()]
    handles += [Line2D([0],[0],color='.3',marker='o',markerfacecolor='white',linestyle='none',label='Loss budget 0.0005'),
                Line2D([0],[0],color='.3',marker='s',linestyle='none',label='Loss budget 0.001'),
                Line2D([0],[0],color='.3',marker='*',linestyle='none',label='Unsplit parent')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.94),ncol=6,frameon=False,fontsize=9)
    fig.suptitle('Adaptive windows: loading savings and quality changes at 1M and 4M',fontsize=15,y=.99)
    fig.text(.075,.035,'Fixed 2M coarse support and 512 original owners. References are fitted; all 4,096 queries are inserted independently.\n'
        'Rows use different reference roles and are separate transfer checks, not a nested scaling-law pair. Error bars are paired, pointwise query-family intervals.\n'
        'Both source-loss budgets are retained for each family. The CSV includes all six retrieval budgets; density, source excess and other geometry remain separate diagnostics.',
        fontsize=9,color='.3')
    fig.subplots_adjust(left=.075,right=.99,top=.85,bottom=.20,hspace=.43,wspace=.33)
    artifacts=[]
    for ext in ['png','svg']:
        path=ROOT/'delivery'/('hierarchy-transfer-v2.'+ext);fig.savefig(path,dpi=170,bbox_inches='tight',pad_inches=.15);artifacts.append(bind(path))
    plt.close(fig)
    path=ROOT/'delivery/hierarchy-transfer-v2.csv'
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    artifacts.append(bind(path))
    immutable(OUT,dict(status='complete',registration=bind(REG),inputs=inputs,conditions=len(rows),
        artifacts=artifacts,population_note=reg['population_note'],source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':
    {'stage':stage,'run':run}[sys.argv[1]]()
