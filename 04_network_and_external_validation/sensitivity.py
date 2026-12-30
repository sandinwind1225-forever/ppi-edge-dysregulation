from common import *
# marker panels taken verbatim by parsing the old script as text (no execution).
markers=assignment(src('s17_c_celltype.py'),'MARKERS')
X=raw('hbtrc_pfc_expr_gene',index_col=0)
L=raw('hbtrc_pfc_labels',index_col=0).loc[X.columns]
y=L.group.values=='AD'
scores={}
rows=[]
for name,syms in markers.items():
    syms=[g for g in syms if g in X.index]
    a=X.loc[syms].values
    a=np.where(np.isnan(a),np.nanmean(a,axis=1)[:,None],a)
    sc=stats.zscore(a,axis=1).mean(0)
    scores[name]=sc
    x1,x2=sc[y],sc[~y]
    d=(x1.mean()-x2.mean())/np.sqrt((x1.var(ddof=1)+x2.var(ddof=1))/2)
    rows.append([name,len(syms),' '.join(syms),d,stats.ttest_ind(x1,x2,equal_var=False).pvalue])
save(pd.DataFrame(rows,columns=['cell_type','n','markers','d','p_welch']),'cell_markers')
H=pd.DataFrame(scores)
ref=raw('Fig7_celltype_scores')
err=float(np.max(abs(H.values-ref[H.columns].values)))
print('score error',err,flush=True)
H['group']=np.where(y,'AD','Normal')
save(H.groupby('group').quantile([.05,.25,.5,.75,.95]).reset_index(),'cell_quantiles')
design=np.column_stack([np.ones(len(y)),*scores.values()])
def residual(x,d):
    return x-(d@np.linalg.lstsq(d,x.T,rcond=None)[0]).T
Z=X.loc[G].values
u,v=idx(C)
W=Z.copy()
for mask in [y,~y]:W[:,mask]=residual(Z[:,mask],design[mask])
V=residual(Z,design)
R=C[['source','target','Z','rank_main']].copy()
R['tier1']=keys(R).isin(keys(T))
R['global_Z']=scan(V,y,u,v)
R['within_Z']=scan(W,y,u,v,5)
R['within_n3_Z']=scan(W,y,u,v)
R['global_n8_Z']=scan(V,y,u,v,5)
ref=raw('Fig7_celltype_adjusted')
ref.index=keys(ref)
delta=max(abs(ref.loc[keys(C)].Z_celltype_adj.values-R.global_Z.values))
print('old Z max error',delta,flush=True)
assert delta<1e-5 and err<1e-5
info=dict(score_error=err,old_Z_error=delta)
for k in ['global','within','within_n3','global_n8']:
    R[k+'_p']=2*stats.norm.sf(abs(R[k+'_Z']))
    R[k+'_hit']=R[k+'_p']<.05/len(E)
    R[k+'_same']=R[k+'_Z']*R.Z>0
    info[k]={}
    for group,a in [('main',R),('top100',R[:100]),('tier1',R[R.tier1])]:
        info[k][group]=dict(n=len(a),hit=sum(a[k+'_hit']),same=sum(a[k+'_same']),hit_same=sum(a[k+'_same']&a[k+'_hit']),overlap_raw=sum(a[k+'_hit']&(abs(a.Z)>stats.norm.isf(.025/len(E)))))
save(R,'cell_edges')
dump(info,'cell')
del X,Z,W,V
# Cross-region joint metrics. Relabel shared nodes together in both tissues.
# Preserve direction per discovery edge, candidate topology and log2 PPI-degree bin.
top=prior(p3,'top100_main.csv')
names=sorted(ends(top))
rng=np.random.default_rng(20261230)
pool=np.ones(N,bool)
mats={}
samples={'PFC':set(L.index)}
for tag,reg in [('CB','cerebellum'),('VC','visualcortex')]:
    stem='validation_hbtrc_'+reg
    data=raw(stem+'_expr_gene',index_col=0)
    lab=raw(stem+'_labels',index_col=0).loc[data.index]
    samples[tag]=set(lab.index)
    d=data.reindex(columns=G).values.T
    group=lab.group.values=='AD'
    mats[tag]=[standard(d[:,mask]) for mask in (group,~group)]
    for x in mats[tag]:pool&=np.isfinite(x).all(axis=1)
    del data,d
bins=np.floor(np.log2(D)).astype(int)
which=G.get_indexer(names)
perms=np.zeros((B,len(names)),np.int32)
for g in np.unique(bins[which]):
    p=np.flatnonzero(pool&(bins==g))
    ix=np.flatnonzero(bins[which]==g)
    perms[:,ix]=np.array([rng.choice(p,len(ix),replace=False) for _ in range(B)])
assert (bins[perms]==bins[which]).all()
ai=pd.Index(names).get_indexer(top.source)
bi=pd.Index(names).get_indexer(top.target)
i,j=perms[:,ai].ravel(),perms[:,bi].ravel()
def region_z(tag,i,j):
    a,b=mats[tag]
    return (np.arctanh(cor(a,i,j))-np.arctanh(cor(b,i,j)))/np.sqrt(1/(a.shape[1]-3)+1/(b.shape[1]-3))
metrics={}
joint=np.ones((B,100),bool)
for tag in mats:
    z=region_z(tag,i,j).reshape(B,100)
    same=z*top.PFC_delta.values>0
    sig=same&(abs(z)>stats.norm.isf(.025))
    joint&=sig
    metrics[tag+'_same']=same.sum(1)
    metrics[tag+'_sig_same']=sig.sum(1)
metrics['tier1']=joint.sum(1)
save(pd.DataFrame(metrics),'regional_null')
rows=[]
for k,x in metrics.items():
    obs=sum(top.tier==1) if k=='tier1' else sum(top[k])
    rows.append([k,obs,x.mean(),*np.percentile(x,[2.5,97.5]),(1+sum(x>=obs))/(B+1)])
tab=pd.DataFrame(rows,columns=['metric','obs','mean','lo','hi','p_upper'])
tab['q']=bh(tab.p_upper)
save(tab,'regional_summary')
# Sensitivity: keep true PPI pairs & use observed discovery signs on each background edge.
# Stratify on discovery direction and absolute Z quintiles. Shared tissue samples stay fixed.
a,b=idx(E)
valid=pool[a]&pool[b]&np.isfinite(E.Z.values)
bg=E.loc[valid,['Z','edge_id']].copy()
both=np.ones(len(bg),bool)
for tag in mats:
    z=region_z(tag,a[valid],b[valid])
    bg[tag+'_same']=z*bg.Z.values>0
    bg[tag+'_sig_same']=bg[tag+'_same']&(abs(z)>stats.norm.isf(.025))
    both&=bg[tag+'_sig_same'].values
bg['tier1']=both
cuts=np.quantile(abs(bg.Z),[.2,.4,.6,.8])
def strata(x):return np.searchsorted(cuts,abs(x))+(x>0).astype(int)*5
s=strata(bg.Z)
mat=np.zeros((B,5))
for g,n in Counter(strata(top.PFC_Z)).items():
    vals=bg.loc[s==g,list(metrics)].values
    draw=np.array([rng.choice(len(vals),n,replace=False) for _ in range(B)])
    mat+=vals[draw].sum(axis=1)
tab['ppi_mean']=mat.mean(0)
tab['ppi_upper']=(1+(mat>=tab.obs.values).sum(0))/(B+1)
tab['ppi_q']=bh(tab.ppi_upper)
save(tab,'regional_summary')
dump(dict(common_complete_genes=pool.sum(),ppi_edges=len(bg),shared_all=len(set.intersection(*samples.values())),PFC_CB=len(samples['PFC']&samples['CB']),PFC_VC=len(samples['PFC']&samples['VC']),CB_VC=len(samples['CB']&samples['VC']),cuts=list(cuts)),'regional')
print(tab.to_string(),flush=True)
