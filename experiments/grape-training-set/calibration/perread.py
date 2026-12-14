import pandas as pd, numpy as np, sys
s=sys.argv[1]
t=pd.read_csv(s+'/refmap.tsv.gz',sep='\t',header=None,usecols=[0,1,2,3,4,5,7,11,15],names=['q','len','st','n','car','ref','cL','nev','core'],quoting=3,dtype=str)
t=t[t.st.isin(['EXACT','PLACED'])].copy()
par=('Vvini-F235','Vpias-DVIT2027')
t['par']=t.car.str.contains('Vvini-F235|Vpias-DVIT2027',regex=True)
# EXACT reads have car='.'? check
print(s, len(t), t.st.value_counts().to_dict())
print(' car==. share', (t.car=='.').mean())
t['nev']=pd.to_numeric(t.nev,errors='coerce')
for st in ['EXACT','PLACED']:
    x=t[t.st==st]
    print(' ',st,'no-parent-carrier share',round(1-x.par.mean(),4),' by nev:', x.groupby('nev').par.apply(lambda v: round(1-v.mean(),4)).to_dict(), 'nev dist', x.nev.value_counts(normalize=True).round(3).to_dict())
x=t[~t.par & (t.car!='.')]
fam=x.car.str.split(',').apply(lambda l: tuple(sorted(set(c.split('_')[0].rsplit('-hap',1)[0] for c in l))))
print(' top carrier accession-sets among no-parent reads:'); print(fam.value_counts().head(12).to_string())
print(' n carriers no-parent', x.n.astype(int).describe().round(1).to_dict())
