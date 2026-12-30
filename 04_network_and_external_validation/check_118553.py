from common import *
import gzip,csv
data=Path(os.getenv('JAD_PUBLIC',home.parent/'work'))
path=data/'GSE118553_full.gz'
annot=here/'GPL10558_symbols.tsv'
with gzip.open(path,'rt',encoding='utf8') as f:
    chars=[]
    for l,line in enumerate(f):
        v=next(csv.reader([line],delimiter='\t'))
        if not v:continue
        if v[0]=='!Sample_geo_accession':ids=v[1:]
        if v[0]=='!Sample_characteristics_ch1':chars.append(v[1:])
        if v[0]=='!series_matrix_table_begin':break
labels=pd.DataFrame([dict(s.split(': ',1) for s in row) for row in zip(*chars)],index=ids)
assert labels.groupby('individual')['disease state'].nunique().max()==1
mat=pd.read_csv(path,sep='\t',skiprows=l+1,index_col=0,comment='!',compression='gzip')
assert list(mat.columns)==ids and len(ids)==401
mapping=read(annot,sep='\t',index_col=0).symbol.dropna()
assert mapping.index.is_unique
X=mat.groupby(mat.index.map(mapping.to_dict())).mean().T
hist=raw('T11_gse118553_Temporal_Cortex')
legacy=raw('discovery_top_candidates')
rng=np.random.default_rng(20261231)
summary=[]
allrows=[]
base=labels['disease state'].isin(['AD','control'])
for region in ['Temporal_Cortex','Frontal_Cortex','Entorhinal_Cortex','Cerebellum']:
    sub=labels[base&(labels.tissue==region)]
    for unit in ['sample','donor']:
        H=X.loc[sub.index]
        cond=sub['disease state']
        if unit=='donor':
            H=H.groupby(sub.individual).mean()
            cond=cond.groupby(sub.individual).first().loc[H.index]
        y=cond.values=='AD'
        a,b=[standard(H.values[g].T) for g in [y,~y]]
        ia,ib=rng.integers(0,len(a),(2,300000))
        ib[ia==ib]=(ia[ia==ib]+1)%len(a)
        rand=cor(a,ia,ib)-cor(b,ia,ib)
        for name,frame in [('primary',C),('top100',F),('tier1',T),('legacy',legacy)]:
            d=frame[frame.source.isin(X.columns)&frame.target.isin(X.columns)].copy()
            i,j=H.columns.get_indexer(d.source),H.columns.get_indexer(d.target)
            ra,rn=cor(a,i,j),cor(b,i,j)
            z=(np.arctanh(ra)-np.arctanh(rn))/np.sqrt(1/(sum(y)-3)+1/(sum(~y)-3))
            delta=ra-rn
            same=delta*(d.PFC_delta if name=='tier1' else d.Z).values>0
            p=2*stats.norm.sf(abs(z))
            assert np.isfinite(p).all()
            result=pd.DataFrame(dict(branch=name,unit=unit,region=region,edge=d.source+'-'+d.target,source=d.source,target=d.target,ra=ra,rn=rn,delta=delta,same=same,p=p))
            if name=='legacy' and region=='Temporal_Cortex' and unit=='sample':
                merged=result.merge(hist,on='edge')
                print('Legacy matched edges',len(merged),'median abs diff',abs(merged.delta-merged.d).median(),'max',abs(merged.delta-merged.d).max())
                save(merged,'GSE118553_legacy_check')
            summary.append(dict(branch=name,region=region,unit=unit,ad=y.sum(),control=sum(~y),n=len(d),median_delta=np.median(delta),direction=same.sum(),fraction=same.mean(),joint=sum(same&(p<.05)),joint_fraction=np.mean(same&(p<.05)),background_negative=np.nanmean(rand<0)))
            allrows.append(result)
res=pd.DataFrame(summary)
save(res,'GSE118553_summary')
save(pd.concat(allrows),'GSE118553_edges')
print(res[res.branch.isin(['top100','tier1'])].to_string())
dump(dict(series=sha(path),annotation=sha(annot),samples=len(labels),genes=len(X.columns),probes=len(mat),asymptomatic=sum(~base)),'GSE118553_inputs')
