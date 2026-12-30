from common import *
from scipy.sparse.csgraph import connected_components
rng=np.random.default_rng(20261119)
U=E[E.full_status=='tested']
orig=E[E.original_candidate]
def hub(univ,cand):
    degs=deg(univ)
    counts=deg(cand)
    d=pd.DataFrame(dict(gene=G,degree=degs,hits=counts))
    d['expected']=d.degree*len(cand)/len(univ)
    d['p']=stats.binom.sf(counts-1,degs,len(cand)/len(univ))
    d['q_all']=bh(d.p)
    d.loc[d.degree>=3,'q_ge3']=bh(d.loc[d.degree>=3,'p'])
    return d.sort_values(['p','gene'])
h=hub(E,C)
ho=hub(E,orig)
hr=raw('FigS4_hub_degree_corrected')
print('reference',len(hr),len(ho.dropna()),sum(ho.q_ge3<.05),sum(ho.q_all<.05),flush=True)
match=hr.merge(ho,on='gene')
assert len(match)==len(hr) and (match.degree_x==match.degree_y).all() and (match.n_cand_edges==match.hits).all()
hu=hub(U,C)
save(h,'hub_all')
save(h[h.q_ge3<.05],'hub_ge3')
save(hu,'hub_testable')
s=dict(genes=N,old_ge3=len(match),old_q_error=max(abs(match.q_bh-match.q_ge3)),old_hubs=sum(ho.q_ge3<.05),hubs_ge3=sum(h.q_ge3<.05),hubs_all=sum(h.q_all<.05),tested_ge3=sum(hu.q_ge3<.05),rho=stats.spearmanr(h.degree,h.hits).statistic,rho_ge3=stats.spearmanr(h.dropna().degree,h.dropna().hits).statistic)
i,j=idx(C)
A=sparse.csr_matrix((np.ones(len(i)),(i,j)),shape=(N,N))
A=A+A.T
_,lab=connected_components(A,directed=False)
sizes=np.bincount(lab)
ix=np.where(lab==sizes.argmax())[0]
M=A[ix][:,ix].toarray()
s.update(components=sum(sizes>1),single=sum(sizes==2),giant_nodes=len(ix),giant_edges=int(M.sum()/2))
# Multilevel Louvain. Diagonal stores twice the internal edge weight.
def louvain(M,gamma,seed):
    rnd=np.random.default_rng(seed)
    m=M.copy()
    total=m.sum()
    parent=np.arange(len(m))
    while True:
        k=m.sum(1)
        vol=k.copy()
        group=np.arange(len(m))
        nbr=[np.flatnonzero(row) for row in m]
        for sweep in range(500):
            moved=0
            for a in rnd.permutation(len(m)):
                before=group[a]
                vol[before]-=k[a]
                w=defaultdict(float)
                for b in nbr[a]:
                    if a!=b:w[group[b]]+=m[a,b]
                def gain(c):return w[c]-gamma*vol[c]*k[a]/total
                chosen=before
                best=gain(before)
                for c in sorted(w):
                    if gain(c)>best+1e-12:chosen,best=c,gain(c)
                group[a]=chosen
                vol[chosen]+=k[a]
                moved+=int(before!=chosen)
            if not moved:break
        else:raise ValueError('no convergence')
        _,group=np.unique(group,return_inverse=True)
        parent=group[parent]
        if max(group)+1==len(m):break
        P=np.eye(max(group)+1)[group]
        m=P.T@m@P
    labels=sorted(set(parent),key=lambda t:(-sum(parent==t),t))
    parent=np.array([labels.index(c)+1 for c in parent])
    q=sum(M[np.ix_(parent==t,parent==t)].sum()/total-gamma*(M[parent==t].sum()/total)**2 for t in set(parent))
    return q,parent
module=raw('gene_modules')
assert set(module.gene)==ends(orig)
lm=assignment(src('fig3_modules_ms.py'),'LABEL_MAP')
lm.update({'\u7ebf\u7c92\u4f53/\u6c27\u5316\u78f7\u9178\u5316':'Mitochondria / OXPHOS','\u8f74\u7a81\u8fd0\u8f93/\u5fae\u7ba1':'Axonal transport','ECM/\u7ec6\u80de\u9ecf\u9644':'Cell adhesion','\u51cb\u4ea1/\u7ec6\u80de\u6b7b\u4ea1':'Apoptosis','\u8f6c\u5f55\u8c03\u63a7':'Transcription','\u9ad3\u9798/\u80f6\u8d28':'Myelin / glia'})
net=pd.DataFrame(dict(gene=G[ix],candidate_degree=deg(C)[ix],legacy_module=module.set_index('gene').module_id.reindex(G[ix]).values))
s['resolution']={}
trials=[]
for gamma in [.6,1.,1.4]:
    runs=[louvain(M,gamma,20261229+r) for r in range(20)]
    best=max(range(len(runs)),key=lambda k:runs[k][0])
    q,y=runs[best]
    for n,(v,lab0) in enumerate(runs):trials.append([gamma,n+20261229,v,max(lab0),n==best])
    net['community_'+str(gamma)]=y
    s['resolution'][str(gamma)]=dict(n=max(y),range=[min(max(r[1]) for r in runs),max(max(r[1]) for r in runs)],Q=q,seed=best+20261229)
save(net,'louvain_members')
save(pd.DataFrame(trials,columns=['resolution','seed','modularity','communities','selected']),'louvain_runs')
save(net.groupby('community_1.0').apply(lambda g:pd.Series(dict(n=len(g),leaders=' '.join(g.nlargest(8,'candidate_degree').gene))),include_groups=False).reset_index(),'community_summary')
# Locked module annotations were derived from legacy candidates. Descriptive only.
mods=[]
ii,jj=idx(E)
for mid,g in module.groupby('module_id'):
    mask=G.isin(g.gene)
    a,b=mask[i],mask[j]
    possible=sum(mask[ii]|mask[jj])
    obs=sum(a|b)
    mods.append(dict(module=mid,label=lm.get(g.module_label.iloc[0],g.module_label.iloc[0]),genes=len(g),within=sum(a&b),crossing=sum(a^b),incident=obs,negative=sum((a|b)&(C.Z.values<0)),universe=possible,expected=possible*len(C)/len(E),fold=obs*len(E)/(possible*len(C)),p_descriptive=stats.hypergeom.sf(obs-1,len(E),possible,len(C))))
mods=pd.DataFrame(mods)
assert (mods.within+mods.crossing==mods.incident).all()
mods['q_descriptive']=bh(mods.p_descriptive)
# Randomly relabel the entire candidate graph within equal PPI degrees.
# Sampling the fixed gene sets within degree strata is algebraically equivalent.
def draw(pool,k):
    if k==len(pool):return np.broadcast_to(pool,(B,k))
    if k==1:return rng.choice(pool,(B,1))
    return np.array([rng.choice(pool,k,replace=False) for _ in range(B)])
def sampled(ind):
    return np.hstack([draw(np.flatnonzero(D==d),n) for d,n in sorted(Counter(D[ind]).items())])
def incident_null(ind):
    sample=sampled(ind)
    tot=deg(C)[sample].sum(1)
    lookup=np.zeros((B,N),dtype=bool)
    lookup[np.arange(B)[:,None],sample]=True
    return tot-(lookup[:,i]&lookup[:,j]).sum(1)
for ix0 in mods.nlargest(14,'incident').index:
    row=mods.loc[ix0]
    ns=incident_null(G.get_indexer(module.loc[module.module_id==row.module,'gene']))
    mods.loc[ix0,'degree_null_mean']=ns.mean()
    mods.loc[ix0,'degree_null_upper']=(1+sum(ns>=row.incident))/(B+1)
save(mods.sort_values('incident',ascending=False),'fixed_modules')
dump(s,'network')
