"""pilot1_batch2/ibd_rescore.py, unchanged except: run in an eval dir, the broad mode name is argv[1], absolute calibration path."""
import sys; BROAD = sys.argv[1]
import numpy as np, pandas as pd, json, bisect, collections
C='/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/training_pilot/calibration/'
fn=pd.read_csv(C+'founders.tsv',sep='\t'); gname=dict(zip(fn['index'],fn['founder'])); gidx={v:k for k,v in gname.items()}
mk=pd.read_csv(C+'markers.tsv',sep='\t'); 
T={}
name=None
for l in open(C+'amplicons.fa'):
    if l[0]=='>': name=l[1:].split()[0]
    else:
        m,g=name.split(':'); T[(int(m[1:]),int(g[1:]))]=l.strip().upper()
print('templates',len(T),'markers',len(mk))
A,B,CS='Vvini-F235','Vpias-DVIT2027','Vvini-CabernetSauvignon'; acc=lambda n:n.rsplit('-hap',1)[0]
def same(m,f1,f2):
    if f1==f2: return True
    a=T.get((m,gidx[f1])); b=T.get((m,gidx[f2])); return a is not None and a==b
# how much of F2-35 is identical to Cabernet Sauvignon at the markers
st=collections.Counter()
for m in range(len(mk)):
    e=[any(same(m,f'{A}-hap{h}',f'{CS}-hap{k}') for k in (1,2)) if (m,gidx[f'{A}-hap{h}']) in T else None for h in (1,2)]
    if None in e: st['missing']+=1
    else: st[sum(e)]+=1
print('markers where 0/1/2 F2-35 haplotypes are identical to a Cabernet Sauvignon haplotype:',dict(st))
# marker lookup by position
byc={c:x.sort_values('start') for c,x in mk.reset_index().groupby('chrom')}
def marker_of(ch,pos):
    x=byc.get(ch)
    if x is None: return -1
    s=x.start.to_numpy(); i=bisect.bisect_right(s,pos+256)-1
    for j in (i,i+1,i-1):
        if 0<=j<len(x) and x.start.iloc[j]-300<=pos<=x.end.iloc[j]+300: return int(x['index'].iloc[j])
    return -1
S=pd.read_csv('samples.tsv',sep='\t',header=None,names=['kind','name','src']); K=61; out=[]
parents=[f'{A}-hap1',f'{A}-hap2',f'{B}-hap1',f'{B}-hap2']
for _,r in S.iterrows():
    for mode in ([BROAD,'parents4'] if r.kind=='sim' else [BROAD]):
        try: c=pd.read_csv(f'{r.kind}/{mode}/{r["name"]}/calls.tsv',sep='\t')
        except FileNotFoundError: continue
        mm=np.array([marker_of(ch,p) for ch,p in zip(c.contig,c.pos)])
        def like(m,f,acc_):   # f behaves as accession acc_ at marker m
            if acc(f)==acc_: return True
            return m>=0 and any(same(m,f,f'{acc_}-hap{h}') for h in (1,2))
        p1,p2=c.parent1.tolist(),c.parent2.tolist()
        strict=np.array([{acc(a),acc(b)}=={A,B} for a,b in zip(p1,p2)])
        adj=np.array([ (like(m,a,A) and like(m,b,B)) or (like(m,a,B) and like(m,b,A)) for m,a,b in zip(mm,p1,p2)])
        csrows=np.array([(acc(a)==CS)+(acc(b)==CS) for a,b in zip(p1,p2)]); cs_ibd=np.array([ (acc(a)==CS and like(m,a,A))+(acc(b)==CS and like(m,b,A)) for m,a,b in zip(mm,p1,p2)])
        d=dict(kind=r.kind,mode=mode,name=r['name'],rows=len(c),on_marker=100*(mm>=0).mean(),cross_strict=100*strict.mean(),cross_ibd=100*adj.mean(),
               cs_share=100*csrows.sum()/(2*len(c)),cs_ibd_frac=100*cs_ibd.sum()/max(1,csrows.sum()),
               f235_share_ibd=100*sum(like(m,a,A)+like(m,b,A) for m,a,b in zip(mm,p1,p2))/(2*len(c)) )
        if r.kind=='sim':
            raw=np.load(r.src+'/reads.npy'); names=[l.strip() for l in open(f'{r.kind}/{mode}/{r["name"]}/all_founders.txt')]; rr=c.src_row.to_numpy(); la,lb=raw[rr,3*K],raw[rr,3*K+1]
            hs=[];ht=[]
            for m,a,b,x,y in zip(mm,p1,p2,la,lb):
                if x<0 or y<0: continue
                x,y=names[x],names[y]
                hs.append(max((a==x)+(b==y),(a==y)+(b==x)))
                e=lambda u,v: u==v or (m>=0 and same(m,u,v))
                ht.append(max(e(a,x)+e(b,y),e(a,y)+e(b,x)))
            hs,ht=np.array(hs),np.array(ht); d.update(hap_strict=100*hs.mean()/2,hap_ibd=100*ht.mean()/2,pair_strict=100*(hs==2).mean(),pair_ibd=100*(ht==2).mean())
        out.append(d)
D=pd.DataFrame(out); D.to_csv('ibd_rescore.tsv',sep='\t',index=False,float_format='%.2f'); pd.set_option('display.width',250)
x=D[(D.kind=='real')]; print('REAL chrom n',len(x)); print(x[['on_marker','cross_strict','cross_ibd','cs_share','cs_ibd_frac','f235_share_ibd']].agg(['median','min','max']).round(1).to_string())
s=D[(D.kind=='sim')&(D.rows>=2000)]; print('SIM'); print(s.groupby('mode')[['cross_strict','cross_ibd','hap_strict','hap_ibd','pair_strict','pair_ibd','cs_share','cs_ibd_frac']].agg(['mean','min','max']).round(1).T.to_string())
