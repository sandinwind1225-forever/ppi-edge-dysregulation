from common import *
rng=np.random.default_rng(20261231)
X=raw('validation_gse5281_all_expr_gene',index_col=0)
L=raw('validation_gse5281_all_labels',index_col=0).loc[X.index]
y=L.group.values=='AD'
a,b=[standard(X.values[g].T) for g in [y,~y]]
i,j=rng.integers(0,len(a),(2,300000))
j[i==j]=(i[i==j]+1)%len(a)
ra,rn=cor(a,i,j),cor(b,i,j)
t=F[F.source.isin(X.columns)&F.target.isin(X.columns)].copy()
i,j=X.columns.get_indexer(t.source),X.columns.get_indexer(t.target)
t['AD_r']=cor(a,i,j)
t['control_r']=cor(b,i,j)
t['ext_delta']=t.AD_r-t.control_r
t['same']=t.ext_delta*t.Z>0
save(t[['source','target','rank_main','AD_r','control_r','ext_delta','same']],'GSE5281_screen')
hist=raw('T11_gse118553_Temporal_Cortex')
match=hist.edge.isin(set(F.source+'-'+F.target)|set(F.target+'-'+F.source))
dump(dict(n_ad=y.sum(),n_ctrl=sum(~y),median_ctrl=np.nanmedian(rn),median_ad=np.nanmedian(ra),negative=np.mean(ra<rn),covered=len(t),same=t.same.sum(),historical_118553_n=len(hist),covered_118553=match.sum(),historical_118553_same=hist.same.sum(),historical_118553_joint=sum(hist.same&(hist.p<.05))),'screen')
del X,a,b
# Finer PPI sensitivity: within each sign, rank by |Z|. Fixed blocks of ~1000 PPI edges.
pool=np.ones(N,bool)
M={}
for tag,reg in [('CB','cerebellum'),('VC','visualcortex')]:
    stem='validation_hbtrc_'+reg
    data=raw(stem+'_expr_gene',index_col=0)
    g=raw(stem+'_labels',index_col=0).loc[data.index].group.values=='AD'
    Z=data.reindex(columns=G).values.T
    M[tag]=[standard(Z[:,k]) for k in (g,~g)]
    for z in M[tag]:pool&=np.isfinite(z).all(1)
i,j=idx(E)
mask=pool[i]&pool[j]&E.Z.notna().values&~E.edge_id.isin(F.edge_id).values
d=E.loc[mask,['Z']].copy()
for tag,(a,b) in M.items():
    z=(np.arctanh(cor(a,i[mask],j[mask]))-np.arctanh(cor(b,i[mask],j[mask])))/np.sqrt(1/(a.shape[1]-3)+1/(b.shape[1]-3))
    d[tag+'_same']=z*d.Z>0
    d[tag+'_sig_same']=d[tag+'_same']&(abs(z)>stats.norm.isf(.025))
d['tier1']=d.CB_sig_same&d.VC_sig_same
names=list(d.columns)[1:]
null=np.zeros((B,5))
refs=[]
for sign in [-1,1]:
    z=d[d.Z*sign>0].sort_values('Z',ascending=sign<0)
    ranks=np.searchsorted(-abs(z.Z),-abs(F.Z[F.Z*sign>0]))
    for binid,n in Counter(np.minimum(ranks//1000,len(z)//1000-1)).items():
        sub=z.iloc[binid*1000:None if binid==len(z)//1000-1 else (binid+1)*1000]
        indices=np.array([rng.choice(len(sub),n,replace=False) for _ in range(B)])
        null+=sub[names].values[indices].sum(1)
        refs.append([sign,binid,n,len(sub),abs(sub.Z).median()])
save(pd.DataFrame(refs,columns=['sign','bin','n','background','median_absZ']),'ppi_bins')
reg=read(out/'regional_summary.csv')
assert list(reg.metric)==names
reg['fine_mean']=null.mean(0)
reg['fine_upper']=(1+(null>=reg.obs.values).sum(0))/(B+1)
reg['fine_q']=bh(reg.fine_upper)
save(reg,'regional_sensitivity')
print(reg.to_string())
