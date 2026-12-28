import sys, json, pandas as pd, numpy as np
# mkcfg.py NAME N_PER_SAMPLE SEED0 'json params' [targets=T20_18,T20_27]
name, n, seed0, pj = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
targets = (sys.argv[5] if len(sys.argv) > 5 else 'T20_18,T20_27').split(',')
tot = dict(T20_18=533803, T20_27=612330, T69_15=226631)
z=np.load('/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/training_pilot/calibration/depth_profiles.npz'); D=z['depth']
good=np.flatnonzero((D.sum(1)>=20000)&((D>0).sum(1)>=1500))
rng=np.random.default_rng(seed0)
rows=[]
for t in targets:
    for i in range(n):
        rows.append(dict(sample=f'{name}_{t}_{i}', seed=seed0*1000+len(rows), cross='f1', parents='Vvini-F235,Vpias-DVIT2027', profile=int(rng.integers(len(good))), total_reads=tot[t]))
pd.DataFrame(rows).to_csv(f'{name}.specs.tsv',sep='\t',index=False)
json.dump(json.loads(pj), open(f'{name}.params.json','w'))
