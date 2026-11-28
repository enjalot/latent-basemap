"""Self-contained selected-query casebook from H50's frozen selection rules."""
from .common import *
import base64
import io
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


LABELS={'largest_B15_gain':'Largest tight-budget gain','largest_B15_loss':'Largest tight-budget loss','largest_B2000_gain':'Largest broad-budget gain','largest_B2000_loss':'Largest broad-budget loss','largest_excluded_source_mass':'Most source-neighbor mass outside the window'}


def run():
    payload=[];sources=[];previews=[]
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        p=ROOT/'hierarchy'/ds/'global-window-full-v1/cases.json';r=read(p);sources.append(bind(p));n=r['references']
        for c in r['cases']:
            model=c['model'];count=len(c['source_target_ids']);fig,ax=plt.subplots(figsize=(11.5,max(5.8,count*.24+2.1)))
            excluded=n*10
            for offset,name,color,label in [(-.13,'global','#343434','Global3D'),(.13,model,'#167d9a',model.replace('native','Native '))]:
                a=c['maps'][name];lo=np.asarray(a['target_rank_min_one_based']);hi=np.asarray(a['target_rank_max_one_based']);y=np.arange(count)+offset
                good=lo>0
                ax.hlines(y[good],lo[good],hi[good],color=color,lw=3)
                ax.scatter(lo[good],y[good],color=color,s=25,label=label,zorder=3)
                if (~good).any():ax.scatter(np.full((~good).sum(),excluded),y[~good],color=color,marker='x',s=35,zorder=3)
            ax.set_xscale('log');ax.set_xlim(.7,n*25);ax.set_ylim(count-.4,-1);ax.axvspan(n*1.1,n*25,color='#f2f4f6',zorder=-1)
            ticks=[1,15,250,2000,n,excluded];ax.set_xticks(ticks,['1','15','250','2,000',f'{n/1e6:.2f}M','Excluded']);ax.minorticks_off()
            for budget in (15,250,2000):ax.axvline(budget,color='#aaa',lw=.8,ls='--',zorder=0)
            ax.set_yticks(range(count),[str(i+1) for i in range(count)]);ax.set_ylabel('Source target (IDs and weights in the table)');ax.set_xlabel('Rank among map neighbors, logarithmic scale')
            ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.12);ax.legend(loc='upper center',bbox_to_anchor=(.5,1.12),ncol=2,frameon=False)
            fig.suptitle(f'{title} · {model.replace("native","Native ")} · query {c["query_id"]}',fontsize=13,y=.99)
            fig.subplots_adjust(left=.08,right=.97,bottom=.19,top=.85)
            fig.text(.08,.085,LABELS[c['selection']]+f' · {n:,} clean references · selected illustration, not a frequency estimate',fontsize=9)
            fig.text(.08,.045,'Segments show exact rank intervals for distance ties. An excluded target cannot be returned from that window at any budget.',fontsize=9)
            stream=io.BytesIO();fig.savefig(stream,format='svg');encoded=base64.b64encode(stream.getvalue()).decode()
            if model=='native16' and c['selection']=='largest_B2000_loss':
                png=DOCS/'figures'/f'global-window-full-case-{ds}-v1.png';assert not png.exists();fig.savefig(png,dpi=130);previews.append(bind(png))
            plt.close(fig)
            v=dict(c,dataset=ds,dataset_label=title,references=n,selection_label=LABELS[c['selection']],svg_base64=encoded)
            for key in ('query_id','query_family'):v[key]=str(v[key])
            v['source_target_ids']=list(map(str,v['source_target_ids']))
            v['maps']={key:dict(m,map_top15_ids=list(map(str,m['map_top15_ids']))) for key,m in v['maps'].items()}
            payload.append(v)
    assert len(payload)==20 and len({(x['dataset'],x['model'],x['selection']) for x in payload})==20
    html=r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Global and window maps — selected queries</title><style>
body{font:16px/1.5 system-ui,sans-serif;margin:0;color:#242830;background:#f4f5f7}main{max-width:1180px;margin:auto;padding:28px}h1{font-size:30px;line-height:1.2;margin:0 0 12px}p{max-width:1000px}.muted{color:#555d6c;font-size:14px}.controls{display:flex;gap:16px;flex-wrap:wrap;padding:16px;background:white;border:1px solid #d8dce3;border-radius:8px}label{display:flex;flex-direction:column;gap:5px;font-weight:600;font-size:14px}select,button{font:inherit;padding:8px;border:1px solid #b8c0cd;border-radius:5px;background:white;max-width:100%}.cards{display:flex;gap:16px;flex-wrap:wrap;margin:18px 0}.card{background:white;padding:14px 18px;border-radius:6px;border-left:4px solid #343434;flex:1;min-width:260px}.card.local{border-color:#167d9a}.card h2{font-size:17px;margin:0 0 6px}.card p{margin:2px 0;font-size:15px}figure{margin:0;background:white;border-radius:8px;overflow:auto}img{width:100%;min-width:800px;display:block}details{background:white;padding:14px 18px;margin:18px 0;border-radius:6px}summary{cursor:pointer;font-weight:600}table{border-collapse:collapse;width:100%;font-size:14px;margin-top:14px}th,td{text-align:left;border-bottom:1px solid #ddd;padding:7px 9px}td{font-variant-numeric:tabular-nums}a{color:#166982}.bar{display:flex;justify-content:space-between;align-items:center;gap:16px}code{font-size:13px;overflow-wrap:anywhere}
</style><main><h1>Where a fixed map keeps or loses a query's neighbors</h1>
<p>Compare the same source-neighbor targets in a global3D map and a reusable native window. These20 examples follow fixed largest-gain, largest-loss and coverage selection rules on the full unseen populations. They illustrate mechanisms; they do not estimate how often a failure occurs.</p>
<p class="muted">The maps, queries, target IDs and target weights are fixed. Every plotted rank comes from retained exact evaluation. Source-record meanings are not inferred from embedding IDs. <a href="global-window-full.md">Read the paired population report</a>.</p>
<div class="controls"><label>Dataset<select id="dataset"><option value="openalex">OpenAlex</option><option value="monet">MONET</option></select></label><label>Window map<select id="model"><option value="native16">16 windows</option><option value="native64">64 windows</option></select></label><label>Selection rule<select id="selection"></select></label></div>
<div class="bar"><p id="identity"></p><button id="export">Download this SVG</button></div><div class="cards"><div class="card"><h2>Global3D</h2><p id="global-quality"></p><p id="global-coverage"></p></div><div class="card local"><h2 id="local-name"></h2><p id="local-quality"></p><p id="local-coverage"></p></div></div>
<figure><img id="plot" alt="Exact map-rank comparison for one selected query"></figure>
<details><summary>Exact source target identities, weights and rank intervals</summary><p class="muted">Target weights sum to15. Recovery is the weighted fraction returned within a map-neighbor budget, including fractional credit for a boundary tie. “Excluded” means outside the query's serving window.</p><div style="overflow:auto"><table><thead><tr><th>Target</th><th>Stable ID</th><th>Weight</th><th>Global rank interval</th><th>Window rank interval</th></tr></thead><tbody id="targets"></tbody></table></div></details>
<details><summary>Returned map-neighbor IDs and query provenance</summary><p id="provenance"></p><p><strong>Global top15:</strong> <code id="global-ids"></code></p><p><strong>Window top15:</strong> <code id="local-ids"></code></p></details>
<p class="muted">Repeated query selections are retained when one query meets multiple criteria. Individual-case percentages have no confidence interval; population uncertainty is reported separately. The original untapered window maps are used here.</p></main>
<script id="case-data" type="application/json">__DATA__</script><script>
const cases=JSON.parse(document.getElementById('case-data').textContent);
const el=id=>document.getElementById(id);
const labels=__LABELS__;
for(const [value,label] of Object.entries(labels)){const o=document.createElement('option');o.value=value;o.textContent=label;el('selection').append(o)}
const key=c=>[c.dataset,c.model,c.selection].join('|');
let initial=cases.find(c=>key(c)===decodeURIComponent(location.hash.slice(1)))||cases.find(c=>c.dataset==='openalex'&&c.model==='native16'&&c.selection==='largest_B2000_loss');
for(const field of ['dataset','model','selection'])el(field).value=initial[field];
const pct=x=>(100*x).toFixed(2)+'%';
const interval=(m,i)=>m.target_rank_min_one_based[i]<0?'Excluded':m.target_rank_min_one_based[i]===m.target_rank_max_one_based[i]?m.target_rank_min_one_based[i].toLocaleString():m.target_rank_min_one_based[i].toLocaleString()+'–'+m.target_rank_max_one_based[i].toLocaleString();
function render(){
 const c=cases.find(x=>['dataset','model','selection'].every(k=>x[k]===el(k).value));if(!c)throw new Error('Missing registered example');
 const a=c.maps.global,b=c.maps[c.model];el('plot').src='data:image/svg+xml;base64,'+c.svg_base64;el('plot').alt=c.dataset_label+' '+c.model+' '+c.selection_label+' query '+c.query_id;
 el('identity').textContent=c.references.toLocaleString()+' clean references · query '+c.query_id;
 el('local-name').textContent='Native '+c.model.slice(6)+' windows';
 for(const [label,m] of [['global',a],['local',b]]){el(label+'-quality').textContent='B15 '+pct(m.recall[0])+' · B250 '+pct(m.recall[1])+' · B2000 '+pct(m.recall[2]);el(label+'-coverage').textContent='Visible source-neighbor mass: '+pct(m.coverage);el(label+'-ids').textContent=m.map_top15_ids.join(', ')}
 el('targets').replaceChildren();c.source_target_ids.forEach((id,i)=>{const row=document.createElement('tr');for(const v of [i+1,id,c.source_target_weights[i].toFixed(6),interval(a,i),interval(b,i)]){const cell=document.createElement('td');cell.textContent=String(v);row.append(cell)}el('targets').append(row)});
 el('provenance').textContent='Family '+c.query_family+'; query-pack position '+c.query_pack_position+'; original overview owner '+c.original_overview_owner+'; original source-boundary cohort '+c.original_source_boundary+'; original overview-boundary cohort '+c.original_overview_boundary+'; source15 cutoff '+c.source15_cutoff.toPrecision(8)+'.';
 history.replaceState(null,'','#'+encodeURIComponent(key(c)));
 el('export').onclick=()=>{const a=document.createElement('a');a.href=el('plot').src;a.download=c.dataset+'-'+c.model+'-'+c.query_id+'.svg';a.click()};
}
for(const id of ['dataset','model','selection'])el(id).onchange=render;render();
</script></html>'''
    html=html.replace('__DATA__',json.dumps(payload,separators=(',',':')).replace('</','<\\/')).replace('__LABELS__',json.dumps(LABELS))
    path=DOCS/'global-window-full-cases.html';assert not path.exists();path.write_text(html)
    immutable(DOCS/'global-window-full-cases.sources.json',dict(created_utc=now(),renderer=bind(__file__),sources=sources,artifact=bind(path),previews=previews,cases=len(payload),stable_ids_encoded_as_strings=True,
        scope='Self-contained offline SVG case selector. No external scripts, requests or source metadata. Exact selected cases and rank intervals only.'))
    print(str(path))


if __name__=='__main__':run()
