import numpy as np, pandas as pd, glob, sys
K=61
for pat in sys.argv[1:]:
    r=[]
    for s in sorted(glob.glob(pat)):
        a=np.load(s+'/reads.npy'); names=pd.read_csv(s+'/reads.npy.gametes.tsv',sep='\t').sampleName.tolist()
        t=a[:,K:2*K]; c=a[:,:K].max(1)
        pi=[names.index(x) for x in ['Vvini-F235-hap1','Vvini-F235-hap2','Vpias-DVIT2027-hap1','Vpias-DVIT2027-hap2']]
        npm=~(t[:,pi]==1).any(1)
        b=pd.read_csv(s+'/reads.npy.bins.tsv',sep='\t'); b['c']=c
        tot=b.groupby(['contig','bin']).c.transform('sum').to_numpy()
        r.append(((npm&(c>=5)).mean(), (npm&(c>=20)).mean(), (npm&(c>=5)&(c>=0.1*tot)).mean(), (c==1).mean()))
    print(pat, 'np&c>=5 %.4f  np&c>=20 %.4f  np&>=10%%bin %.4f  count1 %.3f' % tuple(np.mean(r,0)))
