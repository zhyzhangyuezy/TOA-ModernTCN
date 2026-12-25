"""Independent reference checks on the pinned Window-R2 standard snapshot."""
from pathlib import Path
import numpy as np
import pandas as pd
from numpy.polynomial import Polynomial

from sources import ROOT, HI, charging, capacity, channel, read, require


def edge_cases():
    for lo,hi,kind in [(.49,.61,"CC"),(4.175,4.225,"CV"),(-1.17,-1.03,"DC")]:
        for val,expected in [(lo,True),(hi,True),(np.nextafter(lo,-np.inf),False),
                             (np.nextafter(hi,np.inf),False)]:
            a=np.zeros((3,17))
            a[:,1]=a[:,3]=[1,2,3]
            if kind=="DC":
                a[:,4]=7
                a[:,7]=[3.8,3.5,2.7]
                a[:,6]=val
                a[:,9]=-a[:,1]*val/3600
                block=np.vstack((np.zeros((1,17)),a,a[-1]))
                block[-1,4]=8
                valid=capacity(block,block[:1],a)[2]=="ok"
            else:
                a[:,6]=val if kind=="CC" else .04
                a[:,7]=val if kind=="CV" else 4.2
                valid=charging(a,kind=="CC")[0]=="ok"
            require(valid==expected, f"Failed {kind} limit {val}")


def physical_reference(b):
    cc,cv,ir,dc=[b[b[:,4]==s] for s in [2,4,6,7]]
    def valid(t):
        return (len(t)>=3 and np.isfinite(t[:,[1,3,6,7]]).all() and
                (np.diff(t[:,1])>0).all() and (np.diff(t[:,3])>0).all()
                and t[0,3]>=0 and t[-1,3]>0)
    c=bool(valid(cc) and valid(cv) and len(dc) and cc[-1,1]<cv[0,1]<cv[-1,1]<dc[0,1]
           and .49<=np.median(cc[:,6])<=.61 and cc[:,7].max()>=4.19
           and 4.175<=np.median(cv[:,7])<=4.225 and 0<cv[-1,6]<=.055)
    if len(dc)<3 or not len(ir):
        return c,False
    q=dc[-1,9]-b[0,9]
    integral=-np.trapezoid(np.r_[dc[0,6],dc[:,6]],np.r_[dc[0,1]-dc[0,3],dc[:,1]])/3600
    d=bool((np.diff(dc[:,1])>0).all() and np.isfinite(dc[:,[1,3,6,7,9]]).all()
           and q>0 and abs(q-integral)<=1e-4 and abs(b[0,9]-ir[-1,9])<=1e-6
           and (np.diff(b[:,9])>=-1e-7).all() and 2.65<=dc[-1,7]<=2.71
           and -1.17<=np.median(dc[:,6])<=-1.03 and b[-1,4]>7)
    return c,d


def reference_hi(b):
    cc,cv,ir,dc=[b[b[:,4]==s] for s in [2,4,6,7]]
    v=cc[:,7]
    t=cc[:,1]-cc[0,1]+cc[0,3]
    keep=[0]
    for j in range(1,len(v)):
        if v[j]-v[keep[-1]]>1e-6:
            keep.append(j)
    t[0]=0
    t,v=t[keep],v[keep]
    x=(v[1:]+v[:-1])/2
    y=np.median(cc[cc[:,6]>.1,6])*np.diff(t)/np.diff(v)/3600
    high=pos=np.nan
    if len(x)>=15:
        smooth=[]
        for j,point in enumerate(x):
            l=max(0,min(j-7,len(x)-15))
            smooth.append(Polynomial.fit(x[l:l+15],y[l:l+15],3)(point))
        j=int(np.argmax(smooth))
        high,pos=smooth[j],x[j]
    def cross(volts):
        u,s=dc[:,7],dc[:,1]
        idx=np.flatnonzero((u[:-1]>=volts)&(u[1:]<=volts)&(np.diff(u)<0))
        if not len(idx):
            return np.nan
        j=idx[0]
        return np.interp(volts,u[j:j+2][::-1],s[j:j+2][::-1])
    return [cc[-1,3],cv[-1,3],high,pos,np.min(np.diff(dc[:,7])/np.diff(dc[:,1])),
            cross(3.4)-cross(3.8),ir[-1,13]]


def raw_checks(r,files,raw):
    rows=r[r.dataset=="CALCE"]
    index=rows.set_index(["cell","file","source"])
    sample=set()
    for _,g in rows[rows.C & rows.D].groupby("cell"):
        sample.update(g.iloc[np.linspace(0,len(g)-1,6,dtype=int)].target_id)
    seen=set()
    for f in files.itertuples():
        if f.dataset!="CALCE" or f.duplicate:
            continue
        a=channel(raw/f.cell/f.file)
        for b in np.split(a,np.flatnonzero(np.diff(a[:,5]))+1):
            row=index.loc[(f.cell,f.file,int(b[0,5]))]
            require(physical_reference(b)==(row.C,row.D),row.target_id+" C/D")
            if row.target_id in sample:
                np.testing.assert_allclose(reference_hi(b),row[HI].to_numpy(float),
                    equal_nan=True,atol=3e-7,rtol=1e-9,err_msg=row.target_id)
            seen.add(row.target_id)
    require(seen==set(rows.target_id) and len(sample)==24,"Missing raw checks")


def independent(root,raw):
    edge_cases()
    r=read(root/"records.csv")
    w=read(root/"windows.csv")
    raw_checks(r,read(root/"files.csv"),raw)
    prev=r.groupby("cell").shift()
    reset=(prev.target.isna() | (r.start<=prev.end) | (r.dataset.eq("CALCE") &
           r.file.eq(prev.file)&(r.source-prev.source).ne(1)) |
           (~r.D & prev.D.eq(False)))
    seg=reset.cumsum()
    src=pd.DataFrame({h:r.index.to_series().where(r.D&r[h].notna()).groupby(seg).ffill(limit=3)
                      for h in HI})
    nasa=r.dataset.eq("NASA")
    src.loc[nasa,"HI7"]=r.index.to_series().where(r.HI7.notna()&r.D)[nasa]
    vals=r[HI].where(r.D,axis=0).groupby(seg).ffill(limit=3)
    vals.loc[nasa,"HI7"]=r.loc[nasa,"HI7"]
    np.testing.assert_allclose(vals,w[[h+"_value" for h in HI]],equal_nan=True)
    complete=vals.notna().all(axis=1)
    can=~reset & prev.D.eq(True)&complete.shift(fill_value=False)
    good=r.C&r.D&prev.C.eq(True)&prev.D.eq(True)&~reset
    selected=can&good
    for name,z in [("S",selected),("P",can),("V",good)]:
        np.testing.assert_array_equal(w[name],z)
    idx={}
    for i in np.flatnonzero(selected):
        suffix=[]
        for j in range(i-1,max(i-9,-1),-1):
            if seg[j]!=seg[i] or not complete[j]:
                break
            suffix.insert(0,j)
        require(suffix and suffix[-1]==i-1,"Non-adjacent input")
        idx[i]=[suffix[0]]*(8-len(suffix))+suffix
    def positions(keys):
        return np.asarray([idx[i] for i in keys])
    folds=read(root/"splits/folds.csv")
    for path,group in folds.groupby(folds.path.str.rsplit("/",n=1).str[0]):
        fit=group.loc[group.role.isin(["fit","refit"]),"members"].item().split("|")
        ids=np.flatnonzero(selected&r.cell.isin(fit))
        history=np.unique(positions(ids))
        means,scales=[],[]
        for h in HI:
            if h=="HI7" and fit[0].startswith("B"):
                observed=r.iloc[history].drop_duplicates(["cell","Rct_event"]).HI7.to_numpy()
            else:
                source=np.unique(src[h].to_numpy()[history]).astype(int)
                observed=r[h].to_numpy()[source]
            means.append(observed.mean())
            scales.append(observed.std() if observed.std()>=1e-8 else 1.)
        for f in group.itertuples():
            members=f.members.split("|")
            ids=np.flatnonzero(selected&r.cell.isin(members))
            pos=positions(ids)
            expected=(vals.to_numpy()[pos]-means)/scales
            mask=np.column_stack((np.diff(pos,axis=1),np.ones(len(ids))))
            with np.load(root/"splits"/f.path,allow_pickle=False) as z:
                require(np.isfinite(z["X"]).all() and len(ids)==f.n,f.path)
                np.testing.assert_array_equal(z["features"],HI+["position_mask"])
                np.testing.assert_allclose(z["X"][:,:,:7],expected,rtol=1e-9,atol=1e-10)
                np.testing.assert_array_equal(z["X"][:,:,7],mask)
                np.testing.assert_array_equal(z["target_id"],r.target_id.to_numpy()[ids])
                np.testing.assert_array_equal(z["base"],r.Q.to_numpy()[ids-1])
                np.testing.assert_array_equal(z["delta"],r.Q.to_numpy()[ids]-r.Q.to_numpy()[ids-1])
    return ["PASS  12 exact and adjacent float limits, all CALCE quality rows, 24 independent feature checks",
            "PASS  independent S, sources, masks, scaling and 64 split reconstructions"]
