"""pilot1_batch2/analyze.py, unchanged except: run in an eval dir, the broad mode name is argv[1] (chrom for the maize
select-down, all61 for a K=61 model). Writes per_sample.tsv, replicates.json."""
import sys; BROAD = sys.argv[1]
import numpy as np, pandas as pd, glob, json, csv, os
K=61; A,B='Vvini-F235','Vpias-DVIT2027'; acc=lambda n: n.rsplit('-hap',1)[0]
S=pd.read_csv('samples.tsv',sep='\t',header=None,names=['kind','name','src'])
def load(kind,mode,name):
    d=f'{kind}/{mode}/{name}/'
    if not os.path.exists(d+'calls.tsv'): return None
    c=pd.read_csv(d+'calls.tsv',sep='\t').sort_values(['contig','pos','src_row']); m=pd.read_csv(d+'map_calls.tsv',sep='\t')
    a1,a2=c.parent1.map(acc),c.parent2.map(acc)
    c['cross']=(((a1==A)&(a2==B))|((a1==B)&(a2==A))).to_numpy()
    c['fa']=np.where(a1==A,c.parent1,np.where(a2==A,c.parent2,'')); c['fb']=np.where(a1==B,c.parent1,np.where(a2==B,c.parent2,''))
    m['pair']=['|'.join(sorted([x,y])) for x,y in zip(m.f1,m.f2)]; m['ap']=['|'.join(sorted([acc(x),acc(y)])) for x,y in zip(m.f1,m.f2)]
    u=m[m.use==1].drop_duplicates('src_row').set_index('src_row'); d2=m[m.use==0]
    rep=(d2.pair.to_numpy()==u.pair.reindex(d2.src_row).to_numpy()).mean(); repa=(d2.ap.to_numpy()==u.ap.reindex(d2.src_row).to_numpy()).mean()
    swa=swb=0
    for _,x in c[c.cross].groupby('contig'):
        swa+=(x.fa.to_numpy()[1:]!=x.fa.to_numpy()[:-1]).sum(); swb+=(x.fb.to_numpy()[1:]!=x.fb.to_numpy()[:-1]).sum()
    sh=pd.concat([a1,a2]).value_counts(normalize=True)
    return c,dict(rows=len(c),cross=100*c.cross.mean(),swa=swa/19,swb=swb/19,rep=100*rep,repa=100*repa,shA=100*sh.get(A,0),shB=100*sh.get(B,0),shCS=100*sh.get('Vvini-CabernetSauvignon',0))
rows=[];calls={}
for _,r in S.iterrows():
    raw=np.load(r.src+'/reads.npy'); reads=int(raw[:,:K].max(1).sum())
    for mode in ['parents4',BROAD]:
        o=load(r.kind,mode,r['name'])
        if o is None: continue
        c,st=o; calls[(r.kind,mode,r['name'])]=c
        st.update(kind=r.kind,mode=mode,name=r['name'],reads=reads)
        if r.kind=='sim':
            names=[l.strip() for l in open(f'{r.kind}/{mode}/{r["name"]}/all_founders.txt')]; rr=c.src_row.to_numpy(); la,lb=raw[rr,3*K],raw[rr,3*K+1]; g=(la>=0)&(lb>=0)
            ta=[names[i] for i in la[g]]; tb=[names[i] for i in lb[g]]; cc=c[g]
            hap=np.array([2 if sorted([a,b])==sorted([x,y]) else (1 if (a in (x,y) or b in (x,y)) else 0) for a,b,x,y in zip(cc.parent1,cc.parent2,ta,tb)])
            tp=np.array(['|'.join(sorted([x,y])) for x,y in zip(ta,tb)]); ct=cc.contig.to_numpy()
            st.update(pair_exact=100*(hap==2).mean(),hap_acc=100*hap.mean()/2,true_sw=int(((tp[1:]!=tp[:-1])&(ct[1:]==ct[:-1])).sum())/38)
        rows.append(st)
D=pd.DataFrame(rows); D.to_csv('per_sample.tsv',sep='\t',index=False,float_format='%.2f')
pd.set_option('display.width',250)
for kind in ['real','sim']:
    x=D[D.kind==kind]; cols=['rows','reads','cross','swa','swb','rep','repa','shA','shB','shCS']+(['pair_exact','hap_acc','true_sw'] if kind=='sim' else [])
    print(kind, x.groupby('mode').size().to_dict()); print(x.groupby('mode')[cols].agg(['median','min','max']).round(2).T.to_string())
# replicates: compare parental haplotype along genome at marker positions shared
def hapmap(c): 
    x=c[c.cross].drop_duplicates(['contig','pos']); return x.set_index(['contig','pos'])[['fa','fb']]
print('\nreplicate wells (parents4, then chrom):')
reps=[('T20_18_A05','T20_18_H04'),('T20_19_B05','T20_19_C05')]
R={}
for mode in ['parents4',BROAD]:
    names=[n for (k,m,n) in calls if k=='real' and m==mode]; H={n:hapmap(calls[('real',mode,n)]) for n in names}
    def conc(a,b):
        j=H[a].join(H[b],lsuffix='1',rsuffix='2',how='inner'); return len(j),100*(j.fa1==j.fa2).mean(),100*(j.fb1==j.fb2).mean(),100*((j.fa1==j.fa2)&(j.fb1==j.fb2)).mean()
    for a,b in reps: print(mode,a,b,'loci %d  F2-35 %.1f  DVIT %.1f  both %.1f'%conc(a,b)); R[f'{mode}|{a}']=conc(a,b)
    import itertools,random; random.seed(0); prs=[p for p in itertools.combinations(names,2) if p not in reps and p[0][:6]!=p[1][:6]]
    cs=np.array([conc(a,b)[1:] for a,b in random.sample(prs,60)]); print(mode,'unrelated pairs (60): F2-35 %.1f DVIT %.1f both %.1f'%tuple(cs.mean(0))); R[f'{mode}|unrel']=cs.mean(0).tolist()
    # segregation
    allh=pd.concat([H[n].assign(s=n) for n in names if n not in ('T20_18_H04','T20_19_C05')])
    fa1=(allh.fa==A+'-hap1').groupby(level=[0,1]).agg(['mean','size']); fb1=(allh.fb==B+'-hap1').groupby(level=[0,1]).agg(['mean','size'])
    fa1=fa1[fa1['size']>=20]; fb1=fb1[fb1['size']>=20]
    print(mode,'segregation: F2-35 hap1 share genome-wide %.3f (per-locus sd %.3f, loci with <0.2 or >0.8: %.1f%%) ; DVIT hap1 %.3f (sd %.3f, extreme %.1f%%); binomial sd expected %.3f'%(fa1['mean'].mean(),fa1['mean'].std(),100*((fa1['mean']<.2)|(fa1['mean']>.8)).mean(),fb1['mean'].mean(),fb1['mean'].std(),100*((fb1['mean']<.2)|(fb1['mean']>.8)).mean(),0.5/np.sqrt(30)))
    R[f'{mode}|seg']=[fa1['mean'].mean(),fa1['mean'].std(),fb1['mean'].mean(),fb1['mean'].std()]
json.dump(R,open('replicates.json','w'),indent=1,default=float)
