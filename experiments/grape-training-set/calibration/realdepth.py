import pandas as pd, numpy as np
m=pd.read_csv('training_pilot/calibration/markers.tsv',sep='\t')
z=np.load('training_pilot/calibration/depth_profiles.npz'); D=z['depth']
good=D.sum(1)>=20000
meanprof=(D[good]/D[good].sum(1,keepdims=True)).mean(0)
for s in ['T20_18','T20_27','T69_15']:
    t=pd.read_csv(f'pilot1/{s}/refmap.tsv.gz',sep='\t',header=None,usecols=[2,5,7],names=['st','ref','cL'],quoting=3,dtype=str)
    t=t[t.st.isin(['EXACT','PLACED'])]
    t['c']=t.ref.str.replace('PN40024-T2T_',''); t['p']=t.cL.astype(int)
    dep=np.zeros(len(m),int)
    for c,x in t.groupby('c'):
        mm=m[m.chrom==c]
        if not len(mm): continue
        s0=mm.start.to_numpy(); e0=mm.end.to_numpy(); mid=(s0+e0)//2
        j=np.searchsorted(mid,x.p.to_numpy()); j=np.clip(j,0,len(mid)-1); j2=np.clip(j-1,0,len(mid)-1)
        pick=np.where(np.abs(mid[j]-x.p.to_numpy())<np.abs(mid[j2]-x.p.to_numpy()),j,j2)
        dd=np.abs(mid[pick]-x.p.to_numpy()); pick=pick[dd<1000]
        np.add.at(dep, mm.index.to_numpy()[pick], 1)
    np.save(f'training_full/tmp/stats/{s}_markerdepth.npy',dep)
    r=np.corrcoef(np.log1p(dep),np.log1p(meanprof*dep.sum()))[0,1]
    # best matching individual profile by log-corr
    L=np.log1p(D[good]); cs=[np.corrcoef(np.log1p(dep),l)[0,1] for l in L]
    print(s,'assigned reads',dep.sum(),'nonzero markers',(dep>0).sum(),'>=5', (dep>=5).sum(),'corr w/ mean profile',round(r,3),'best indiv corr',round(max(cs),3),'median indiv',round(np.median(cs),3))
    print('  depth pct',np.percentile(dep,[10,25,50,75,90,99]))
