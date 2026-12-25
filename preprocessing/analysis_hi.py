"""Descriptive Spearman diagnostics, strictly on the verified standard target keys."""
from pathlib import Path
from itertools import combinations
import hashlib,json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
HERE=Path(__file__).resolve().parent
SRC=HERE.parent/'data/processed'
HI=[f'HI{i}' for i in range(1,8)]
TASK=['same','next','delta']
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def load():
    m=json.loads((SRC/'manifest.json').read_text(encoding='utf8'))
    assert m['protocol']=='Window-R2-standard-v1.1'
    def get(f):
        assert sha(SRC/f)==m['files'][f]
        return pd.read_csv(SRC/f,low_memory=False,float_precision='round_trip')
    r=get('records.csv').set_index('target_id',drop=False)
    t=get('targets.csv')
    w=get('windows.csv')
    assert r.index.is_unique and t.target_id.is_unique and t.S.all()
    assert t.target_id.tolist()==w[w.S].target_id.tolist()
    current=r.loc[t.target_id].reset_index(drop=True)
    lag=r.loc[t.base_id].reset_index(drop=True)
    for a in (current,lag):
        assert a.C.all() and a.D.all() and a.cell.equals(t.cell)
    assert (lag.target+1==current.target).all() and (lag.end<current.start).all()
    np.testing.assert_array_equal(current.Q,t.Q)
    np.testing.assert_array_equal(lag.Q,t.base)
    np.testing.assert_allclose(current.Q-lag.Q,t.delta,atol=1e-13)
    for a in current,lag:
        a['valid_cycle_index']=t.valid_cycle_index
        a['response_id']=t.target_id
        a['capacity']=t.Q
        a['delta']=t.delta
        a['first_eis']=~a.duplicated(['cell','Rct_event']) | a.dataset.eq('CALCE')
        assert a.loc[a.dataset=='NASA','Rct_event'].notna().all()
    return current,lag

def coef(x,y):
    keep=x.notna()&y.notna()
    x=x[keep];y=y[keep]
    assert len(x)>3 and min(x.nunique(),y.nunique())>1
    rho=float(spearmanr(x,y).statistic)
    check=np.corrcoef(x.rank(method="average"),y.rank(method="average"))[0,1]
    np.testing.assert_allclose(rho,check,rtol=0,atol=2e-14)
    return dict(n=len(x),rho=rho)

def full(current,lag):
    rows=[]; pairs=[]; sensitivity=[]
    for task,frame,label in [('same',current,'capacity'),('next',lag,'capacity'),('delta',lag,'delta')]:
        for (ds,cell),g in frame.groupby(['dataset','cell']):
            for h in HI:
                sub=g[g.first_eis] if h=='HI7' else g
                tag=dict(dataset=ds,cell=cell,task=task,hi=h)
                rows.append(dict(**tag,**coef(sub[h],sub[label])))
                if ds=='NASA' and h=='HI7':
                    sensitivity.append(dict(**tag,method='per_cycle',**coef(g[h],g[label])))
                if ds=='CALCE' and h in ('HI3','HI4'):
                    normal=g[g.endpoint.eq(False)]
                    sensitivity.append(dict(**tag,method='exclude_endpoints',**coef(normal[h],normal[label])))
            if task=='same':
                for h,k in combinations(HI,2):
                    sub=g[g.first_eis] if k=='HI7' else g
                    pairs.append(dict(dataset=ds,cell=cell,x=h,y=k,**coef(sub[h],sub[k])))
    raw=pd.DataFrame(rows)
    red=pd.DataFrame(pairs)
    def summary(frame,keys):
        z=frame.groupby(keys).agg(cells=('cell','nunique'),n=('n','sum'),mean=('rho','mean'),
           sd=('rho','std'),minimum=('rho','min'),maximum=('rho','max'),
           mean_abs=('rho',lambda x:x.abs().mean())).reset_index()
        assert z.cells.eq(4).all()
        return z
    a=summary(raw,['dataset','task','hi'])
    b=summary(red,['dataset','x','y']).sort_values(['dataset','mean_abs'],ascending=[True,False])
    extra=pd.DataFrame(sensitivity).merge(raw,on=['dataset','cell','task','hi'],suffixes=('_alternative','_primary'))
    extra['change']=extra.rho_alternative-extra.rho_primary
    assert len(raw)==168 and len(red)==168 and len(a)==42
    for name,x in [('per_cell',raw),('summary',a),('pairs',red),('redundancy',b),('sensitivity',extra)]:
        x.to_csv(HERE/(name+'.csv'),encoding='utf-8-sig',index=False)
    for mode,x in [('concurrent',current),('prior',lag)]:
        x[['dataset','cell','target_id','response_id','valid_cycle_index','Rct_event','first_eis',
            'endpoint','Q','capacity','delta']+HI].to_csv(HERE/(mode+'.csv'),encoding='utf-8-sig',index=False)
    return raw,a,b,extra
if __name__=='__main__':
    raw,a,b,s=full(*load())
    print(a.round(5).to_string(index=False))
    print(b.groupby('dataset').head(5).round(5).to_string(index=False))
    print(s[s.task=='same'].round(4).to_string(index=False))
    print(raw[raw.task=='delta'].pivot(index='hi',columns='cell',values='rho').round(4))
