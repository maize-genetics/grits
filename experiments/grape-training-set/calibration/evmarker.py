import pandas as pd, numpy as np, sys
s=sys.argv[1]
t=pd.read_csv(s+'/refmap.tsv.gz',sep='\t',header=None,usecols=[2,5,7,11],names=['st','ref','cL','nev'],quoting=3,dtype=str)
t=t[t.st.isin(['EXACT','PLACED','FILTERED'])&(t.cL!='.')].copy()
t['nev']=pd.to_numeric(t.nev,errors='coerce'); t['key']=t.ref+':'+(t.cL.astype(int)//300).astype(str)
g=t.groupby('key').agg(n=('nev','size'),e1=('nev',lambda v:(v>=1).mean()),e2=('nev',lambda v:(v>=2).mean()))
g=g[g.n>=30]
print(s,'loci n>=30:',len(g)); print(' hist of per-locus share reads with >=1 event:'); print(np.histogram(g.e1,bins=[0,.1,.2,.3,.4,.6,.8,.95,1.01])[0])
print(' hist >=2 events:', np.histogram(g.e2,bins=[0,.05,.1,.2,.4,.6,1.01])[0])
print(' median e1', g.e1.median(), 'mean', (g.e1*g.n).sum()/g.n.sum())
