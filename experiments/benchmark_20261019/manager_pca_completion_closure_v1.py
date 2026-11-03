"""Close six scientific cells against exact registered evidence."""
import xml.etree.ElementTree as ET
from .manager_checkpoint_0808_v1 import ROOT, REPO, read, sha, bind, execute, save

def main():
    cp=ROOT/'reports/pca768-2m-completion/candidate-v1-20261020T124233Z.json'
    assert sha(cp)=='19af0475509359b3d9bac42a667401414a864adeb8e9a7b7e7a90bc75acce029'; audit=read(cp)
    source='experiments/benchmark_20261019/audit_wiki_fineweb2m_completion_v3.py'; test='experiments/benchmark_20261019/tests/test_wiki_fineweb2m_completion_v4.py'
    deps={source:'449f122300d0aa17828bf31be6529672e1900f516369a1ae55f0018754642ea7',test:'dbe498ce61881ae9069e4419da24629da6d4380c5c54378888bcc0b5ac4b56ee'}
    qual=execute('wiki-fineweb2m-completion-v3-tests-v2-20261020T1215Z',deps)
    execution=execute('pca768-2m-completion-audit-v1-20261020T124233Z',{source:deps[source], 'experiments/benchmark_20261019/audit_pca768_2m_completion_v1.py':'1941c48a415115cda25c0af86a6b8e3cedd1b97679492892b8a30a1f2d83bbb7'})
    junit=ROOT/'reports/wiki-fineweb2m-completion-audit-v3/tests/v3-junit-v2.xml';suites=ET.parse(junit).getroot().iter('testsuite'); stats=[s.attrib for s in suites]
    assert sum(int(s['tests']) for s in stats)==5 and not any(int(s.get(k,0)) for s in stats for k in ('failures','errors','skipped'))
    for b in audit['authority'].values(): assert sha(b['path'])==b['sha256']
    assert audit['all_target_cells_scientifically_complete'] is True and audit['campaign_matrix_complete'] is False
    board=read(ROOT/'reviews.json'); snap=read(audit['authority']['reviews_snapshot']['path']); checked=[]
    for cell in audit['cells']:
        assert cell['dataset']=='monet-dino-pca768' and cell['training_rows']==2_000_000 and cell['method'] in ('N2','U2-d','U2-n60')
        assert cell['scientific_cell_complete'] and not cell['missing_requirements'] and cell['cost']['passed']
        old=next(c for c in snap['cells'] if (c['dataset'],c['size'],c['method'])==(cell['dataset'],cell['training_rows'],cell['method']))
        now=next(c for c in board['cells'] if (c['dataset'],c['size'],c['method'])==(cell['dataset'],cell['training_rows'],cell['method']))
        assert now==old
        refs=[]
        for k,c in cell['checks'].items():
            assert c.get('passed',True) and not c.get('failures')
            if c.get('path'): assert sha(c['path'])==c['sha256'];refs.append({'kind':k,'path':c['path'],'sha256':c['sha256']})
        checked.append({'dataset':cell['dataset'],'size':cell['training_rows'],'method':cell['method'],'scientific_cell_complete':True,'evidence':refs})
    assert len(checked)==3
    save(ROOT/'reports/pca768-2m-completion/manager-completion-review-v1.json',{'schema':'manager-scientific-cell-completion-review-v1','candidate':bind(cp),'qualification':qual,'execution':execution,'junit':bind(junit),'cells':checked,'campaign_matrix_complete':False,'scope':'Three registered PCA768 2M cells; all 88 matrix cells remain separately tracked; total campaign cost has an explicit snapshot cutoff.'})

if __name__=='__main__':main()
