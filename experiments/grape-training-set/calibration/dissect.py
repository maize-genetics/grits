import sys, numpy as np, pandas as pd, time
sys.path.insert(0,'/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape-wt/experiments/grape-training-set')
from row_provenance import row_provenance
m=pd.read_csv('/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/training_pilot/calibration/markers.tsv',sep='\t')
mid=((m.start+m.end)//2).to_numpy(); mc=m.chrom.to_numpy()
K=61
for d in sys.argv[1:]:
    t=time.time(); pr=row_provenance(d,mid,mc)
    a=np.load(d+'/reads.npy'); names=pd.read_csv(d+'/reads.npy.gametes.tsv',sep='\t').sampleName.tolist()
    pi=[names.index(x) for x in ['Vvini-F235-hap1','Vvini-F235-hap2','Vpias-DVIT2027-hap1','Vpias-DVIT2027-hap2']]
    t2=a[:,K:2*K]; npm=~(t2[:,pi]==1).any(1)
    n=pr['n_reads']; clean=pr['n_clean']==n
    cats={'all_clean':clean,'seqerr':pr['n_seqerr']>0,'private':pr['n_private']>0,'hop':pr['n_hop']>0,'chim':pr['n_chim']>0,'offsite':pr['n_offsite']>0}
    print(d, f'{time.time()-t:.1f}s', 'rows',len(a),'noparent',npm.mean().round(4))
    print('   no-parent rows containing:', {k:round(float(v[npm].mean()),3) for k,v in cats.items()})
    print('   all rows containing:', {k:round(float(v.mean()),3) for k,v in cats.items()})
