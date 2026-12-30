from common import *
rng=np.random.default_rng(20261119)
g1,g2,g3,low=[E[c].values for c in ['gate1','gate2','gate3','low_bonf']]
dg=raw('dgca_ppi_edges')
dgset=set(keys(dg[2*stats.norm.sf(abs(dg.Z_dgca))<.05/len(E)]))
gates=dict(strong=sum(g1&g2&g3),low=sum(low),main=sum(g1&g2&g3&low),without_g1=sum(low&g2&g3),without_g2=sum(low&g1&g3),without_g3=sum(low&g1&g2),full_bonf=sum(E.p_unctrl<.05/len(E)),full_overlap=sum(C.p_unctrl<.05/len(E)),negative=sum(C.Z<0),dgca=len(dgset),dgca_main=len(set(keys(C))&dgset),dgca_top=len(set(keys(F))&dgset),dgca_tier1=len(set(keys(T))&dgset))
dump(gates,'gates')
refs={name:set(read(src(f+'.tsv'),sep='\t').gene)&set(G) for name,f in zip(['GWAS','DEG','KEGG'],['Jansen2019_AD_GWAS_genes','RNAseq_DEG_temporal_lobe_genes','KEGG_hsa05010_AD_pathway_genes'])}
assert list(map(len,refs.values()))==[144,28,329]
# Multivariate hypergeometric draws of the 8 joint reference membership patterns at each exact degree
bits=np.array([[n>>k&1 for k in range(3)] for n in range(8)])
code=sum(G.isin(r)*2**k for k,r in enumerate(refs.values()))
sets={'primary':C,'tier1':T,'no_gate3':E[low&g1&g2],'legacy':E[E.original_candidate]}
records=[]
for key,edges in sets.items():
    mask=G.isin(ends(edges))
    nt=sum(mask)
    null=np.zeros((B,3),int)
    for degree,n in sorted(Counter(D[mask]).items()):
        counts=np.bincount(code[D==degree],minlength=8)
        null+=rng.multivariate_hypergeometric(counts,n,size=B)@bits
    for k,(name,ref) in enumerate(refs.items()):
        hits=ref&ends(edges)
        obs=len(hits)
        v=null[:,k]
        pl=(1+sum(v<=obs))/(B+1)
        ph=(1+sum(v>=obs))/(B+1)
        records.append(dict(branch=key,reference=name,genes=nt,reference_size=len(ref),observed=obs,expected_uniform=nt*len(ref)/N,p_uniform_upper=stats.hypergeom.sf(obs-1,N,len(ref),nt),expected_matched=v.mean(),sd=v.std(ddof=1),lo=np.percentile(v,2.5),hi=np.percentile(v,97.5),p_lower=pl,p_upper=ph,p_two=min(1,2*min(pl,ph)),hits=' '.join(sorted(hits))))
    save(pd.DataFrame(null,columns=refs.keys()),'null_'+key)
df=pd.DataFrame(records)
df['q_three']=df.groupby('branch').p_two.transform(bh)
save(df,'external')
print(df[['branch','reference','observed','expected_matched','p_two']],flush=True)
