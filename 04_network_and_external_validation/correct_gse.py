from common import *
import csv
path=src('GSE48350_series_matrix.txt')
chars=[]
with path.open(encoding='utf8') as f:
    for l,line in enumerate(f):
        parts=next(csv.reader([line],delimiter='\t'))
        if not parts:continue
        if parts[0]=='!Sample_geo_accession':ids=parts[1:]
        if parts[0]=='!Sample_title':titles=parts[1:]
        if parts[0]=='!Sample_description':descr=parts[1:]
        if parts[0]=='!Sample_characteristics_ch1':chars.append(parts[1:])
        if parts[0]=='!series_matrix_table_begin':break
meta=[]
for sid,t,description,row in zip(ids,titles,descr,zip(*chars)):
    m=dict(p.split(': ',1) for p in row if ': ' in p)
    ad='_AD_' in t
    assert ad!=('indiv' in t)
    assert ('cognitively intact' in description)==(not ad)
    donor=('AD_'+t.split('_')[-1]) if ad else 'C_'+m['individual'].split(',')[0]
    region={'superior frontal gyrus':'SFG','postcentral gyrus':'PCG','hippocampus':'HIP','entorhinal cortex':'EC'}[m['brain region'].lower().replace('-','')]
    meta.append([sid,t,donor,region,int(m['age (yrs)']),m['gender'],ad])
lab=pd.DataFrame(meta,columns=['sample','title','donor','region','age','sex','AD']).set_index('sample')
assert len(lab)==253 and lab.AD.sum()==80 and lab.groupby('donor').age.nunique().max()==1
old=raw('validation_gse48350_all_labels',index_col=0)
lab['old_label']=old.group.reindex(lab.index).fillna('omitted')
save(lab.reset_index(),'GSE48350_corrected_labels')
mp=raw('gpl570_probe_to_symbol',index_col=0).gene_symbol.to_dict()
mat=pd.read_csv(path,sep='\t',skiprows=l+1,comment='!',index_col=0)
assert list(mat.columns)==ids
X=mat.groupby(mat.index.map(mp)).mean().T
del mat
orig=raw('validation_gse48350_all_expr_gene',index_col=0)
err=np.max(abs(orig.values-X.loc[orig.index,orig.columns].values))
print('matrix error',err,flush=True)
assert err<1e-5
e=E[E.source.isin(X.columns)&E.target.isin(X.columns)].copy()
i=X.columns.get_indexer(e.source)
j=X.columns.get_indexer(e.target)
reg=lab.region!='EC'
match=reg & lab.age.between(60,95)
assert set(lab.index[~lab.AD])==set(old.index)
checks=[]
edges=e[['source','target','Z','rank_main']].copy()
def evaluate(label,sel,donor=False,aging=False,adjust=False):
    a=lab[sel].copy()
    data=X.loc[a.index]
    if adjust:
        # Preserve the diagnosis contrast; remove within-design linear terms.
        d=pd.get_dummies(a[['region','sex']],drop_first=True,dtype=float)
        x=np.column_stack([np.ones(len(a)),a.AD.astype(float),d,a.age-a.age.mean()])
        coef=np.linalg.lstsq(x,data.values,rcond=None)[0]
        data=data-x[:,2:]@coef[2:]
    if donor:
        data=data.groupby(a.donor).mean()
        a=a.groupby('donor').first().loc[data.index]
    y=(a.age>=75).values if aging else a.AD.values
    z=scan(data.values.T,y,i,j)
    assert np.isfinite(z).all()
    edges[label]=z
    hit=abs(z)>2
    for branch,sub in [('primary',e.rank_main.notna().values),('tier1',keys(e).isin(keys(T)))]:
        n=sum(sub)
        k=sum(hit&sub)
        checks.append(dict(contrast=label,branch=branch,case=sum(y),control=sum(~y),donors=a.shape[0] if donor else a.donor.nunique(),universe=len(e),hits=sum(hit),n=n,overlap=k,expected=hit.mean()*n,p_upper=stats.hypergeom.sf(k-1,len(e),sum(hit),n),same_direction=sum((z*e.Z>0)&sub),same_hit=sum((z*e.Z>0)&hit&sub),mean_abs=np.mean(abs(z)),inflation=np.median(z**2)/stats.chi2.ppf(.5,1)))
evaluate('age_sample',reg&~lab.AD&((lab.age<=50)|(lab.age>=75)),aging=True)
evaluate('age_donor',reg&~lab.AD&((lab.age<=50)|(lab.age>=75)),True,True)
evaluate('AD_all_sample',reg)
evaluate('AD_age60_95_sample',match)
evaluate('AD_age60_95_donor',match,True)
evaluate('AD_age60_95_donor_adjusted',match,True,adjust=True)
for r in ['SFG','PCG','HIP']:evaluate('AD_age60_95_'+r,match&(lab.region==r))
d=pd.DataFrame(checks)
save(d,'GSE48350_corrected')
print(d[d.branch=='primary'].to_string(),flush=True)
edges.to_csv(out/'GSE48350_corrected_Z.csv.gz',index=False,compression={'method':'gzip','compresslevel':1,'mtime':0})
# Recompute the supplemental DGCA comparison from stored edge Z and summarize historical label permutations.
dg=raw('dgca_ppi_edges')
dg.index=keys(dg)
dg=dg.loc[keys(E)]
mask=E.Z.notna().values
sign=2*stats.norm.sf(abs(dg.Z_dgca.values))<.05/len(E)
base=E.p_unctrl.values<.05/len(E)
assert sum(sign&base)==sum(base)
values={'PPI edges':len(E),'testable':sum(mask),'Z correlation (complete edges)':np.corrcoef(E.Z[mask],dg.Z_dgca.values[mask])[0,1],'Z correlation (legacy zero-coded)':np.corrcoef(E.Z.fillna(0),dg.Z_dgca)[0,1],'DGCA Bonferroni':sum(sign),'PFC Bonferroni':sum(base),'Jaccard':sum(sign&base)/sum(sign|base),'DGCA hits with missing PFC pair':sum(sign&~mask),'primary':len(C),'primary in DGCA':sum(sign&E.rank_main.notna()),'DGCA outside primary':sum(sign&E.rank_main.isna()),'primary outside DGCA':sum(~sign&E.rank_main.notna()),'top100 in DGCA':sum(sign&(E.rank_main<=100)),'Tier 1 in DGCA':sum(sign&keys(E).isin(keys(T)))}
null=raw('perm_null_dual_lambda_stats')
for col in ['n_sig05','n_bonf_m175263','lambda_full','lambda_valid']:
    for stat in ['mean','std','max']:values['legacy null '+col+' '+stat]=getattr(null[col],stat)()
values['observed lambda valid']=np.median(E.Z.dropna()**2)/stats.chi2.ppf(.5,1)
values['observed lambda zero-coded']=np.median(E.Z.fillna(0)**2)/stats.chi2.ppf(.5,1)
save(pd.DataFrame(values.items(),columns=['metric','value']),'TableS3_data')
print(values)
