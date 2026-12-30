"""JAD phase 3. Read-only inputs. Run python validate.py --out results_new"""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='2'
import argparse,hashlib,json,platform
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from input_paths import resolve_input
import numpy as np
import pandas as pd
import scipy
from scipy.stats import norm,binomtest,rankdata,spearmanr,pearsonr
P=argparse.ArgumentParser()
home=Path(__file__).resolve().parents[1]
P.add_argument('--manifest',type=Path,default=home/'01_inputs'/'input_manifest.json')
P.add_argument('--phase2',type=Path,default=home/'02_screening_and_ranking'/'results')
P.add_argument('--root',type=Path)
P.add_argument('--out',type=Path,required=True)
args=P.parse_args()
M=json.loads(args.manifest.read_text('utf8'))['data']
root=args.root or Path(M['source'])
s2=args.phase2
out=args.out
out.mkdir(parents=True,exist_ok=False)
B=2000
seeds=dict(PFC=20260730,CB=20260731,VC=20260801)
audit=dict(B=B,seeds=seeds,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,inputs={},regions={},branches={})
def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def check(f,h):
    assert sha(f)==h,f
    audit['inputs'][f.name]=h
    return f
def raw(name):
    (f,)=[a for a in M['files'] if Path(a[0]).name==name+'.csv']
    path = resolve_input(root, f[0], f[3])
    audit['inputs'][path.name] = f[3]
    return path
def read(f,**kw):
    return pd.read_csv(f,encoding='utf-8-sig',keep_default_na=False,na_values=['','NaN','nan'],**kw)
def save(d,name):
    d.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
def ids(d):
    return pd.Index(['|'.join(sorted(p)) for p in zip(d.source,d.target)],name='id')
def indexed(d):
    d.index=ids(d)
    assert d.index.is_unique
    return d
def count(x):return int(np.sum(x))
hashes=json.loads((s2/'audit.json').read_text('utf8'))['output_sha256']
for f,h in hashes.items():check(s2/f,h)
main=indexed(read(s2/'candidates_main.csv'))
branches={k:indexed(read(s2/('top100_'+k+'.csv'))) for k in ['main','n3','text','low']}
old=indexed(read(raw('T13_tier_all_100')))
assert main.index[:100].equals(branches['main'].index) and len(main)==1231
assert all(len(d)==100 and list(d['rank_'+k])==list(range(1,101)) for k,d in branches.items())
e=pd.concat([d[['source','target']] for d in [main,old,*branches.values()]])
e=e[~e.index.duplicated()].copy()
genes=pd.Index(pd.unique(e[['source','target']].values.ravel()))
u=genes.get_indexer(e.source)
v=genes.get_indexer(e.target)
def edgecor(Y,i,j):
    Y=Y-Y.mean(1,keepdims=True)
    with np.errstate(invalid='ignore',divide='ignore'):
        Y=Y/np.linalg.norm(Y,axis=1,keepdims=True)
    r=np.empty(len(i))
    for k in range(0,len(i),4096):
        s=slice(k,k+4096)
        r[s]=np.einsum('ij,ij->i',Y[i[s]],Y[j[s]])
    return r
def zscore(a,b,n,m):
    return (np.arctanh(a)-np.arctanh(b))/np.sqrt(1/(n-3)+1/(m-3))
def boot(X,Y,seed):
    rng=np.random.default_rng(seed)
    W=[np.empty((B,g.shape[1])) for g in [X,Y]]
    for b in range(B):
        for w in W:
            n=w.shape[1]
            w[b]=np.bincount(rng.choice(n,n,replace=True),minlength=n)
    def rboot(w,g):
        # Center before the weighted raw moments to reduce cancellation.
        invalid=~np.isfinite(g)
        g=np.nan_to_num(g-np.nanmean(g,axis=1,keepdims=True))
        n=g.shape[1]
        mu=w@g.T/n
        var=w@(g*g).T/n-mu**2
        cov=w@(g[u]*g[v]).T/n-mu[:,u]*mu[:,v]
        res=cov/np.sqrt(var[:,u]*var[:,v])
        bad=invalid.any(axis=1)
        for t in np.flatnonzero(bad[u]|bad[v]):
            x,y=g[u[t]],g[v[t]]
            keep=~(invalid[u[t]]|invalid[v[t]])
            d=w@keep
            mx,my=w@(x*keep)/d,w@(y*keep)/d
            vx,vy=w@(x*x*keep)/d-mx**2,w@(y*y*keep)/d-my**2
            res[:,t]=(w@(x*y*keep)/d-mx*my)/np.sqrt(vx*vy)
        return res
    dr=rboot(W[0],X)-rboot(W[1],Y)
    assert np.isfinite(dr).all()
    # Independent explicit resampling for selected replicates.
    errors=[]
    for b in [0,499,B-1]:
        for t in [0,49,99,500,1230]+list(np.flatnonzero((~np.isfinite(X)).any(1)[u]|(~np.isfinite(Y)).any(1)[v])[:2]):
            r=[]
            for w,g in zip(W,[X,Y]):
                xy=np.repeat(g[[u[t],v[t]]],w[b].astype(int),axis=1)
                r.append(pearsonr(*xy[:,np.isfinite(xy).all(0)]).statistic)
            errors.append(abs(dr[b,t]-r[0]+r[1]))
    assert max(errors)<1e-10
    return np.percentile(dr,[2.5,97.5],axis=0),max(errors)
for region,stem,expected in [('PFC','hbtrc_pfc',(383,165)),('CB','validation_hbtrc_cerebellum',(307,132)),('VC','validation_hbtrc_visualcortex',(228,133))]:
    lab=read(raw(stem+'_labels'),index_col=0)
    path=raw(stem+'_expr_gene')
    if region=='PFC':
        X=read(path,index_col=0)
    else:
        cols=read(path,nrows=0).columns
        X=read(path,index_col=0,usecols=[cols[0],*genes]).T
    assert X.index.is_unique and X.columns.is_unique and lab.index.is_unique and set(X.columns)==set(lab.index)
    a=lab.loc[X.columns,'group'].values=='AD'
    assert (a.sum(),(~a).sum())==expected and set(lab.group)=={'AD','Normal'}
    V=X.loc[genes].to_numpy(float)
    assert not np.isinf(V).any()
    A,N=V[:,a],V[:,~a]
    ra,rn=edgecor(A,u,v),edgecor(N,u,v)
    for g,r,group in [(A,ra,'AD'),(N,rn,'NO')]:
        ns=np.full(len(e),g.shape[1])
        for t in np.flatnonzero(~np.isfinite(r)):
            xy=g[[u[t],v[t]]]
            xy=xy[:,np.isfinite(xy).all(0)]
            ns[t]=xy.shape[1]
            r[t]=pearsonr(*xy).statistic
        e[region+'_n_'+group]=ns
    z=zscore(ra,rn,e[region+'_n_AD'].values,e[region+'_n_NO'].values)
    e[region+'_P_nominal_n']=2*norm.sf(abs(zscore(ra,rn,*expected)))
    e[region+'_incomplete']=(e[region+'_n_AD']<expected[0])|(e[region+'_n_NO']<expected[1])
    assert np.isfinite(z).all() and (z!=0).all()
    p=2*norm.sf(abs(z))
    assert (p>0).all()
    (lo,hi),err=boot(A,N,seeds[region])
    info=audit['regions'][region]=dict(n_AD=expected[0],n_NO=expected[1],max_boot_check_error=float(err))
    for col,vals in dict(r_AD=ra,r_NO=rn,delta=ra-rn,Z=z,P=p,ci_low=lo,ci_high=hi,ci_excludes_zero=(lo>0)|(hi<0)).items():
        e[region+'_'+col]=vals
    if region=='PFC':
        assert np.allclose(e.loc[main.index,'PFC_Z'],main.Z,atol=1e-9,rtol=0)
        ref=indexed(read(raw('FigS3b_bootstrap_ci'))).loc[main.index]
        d=e.loc[main.index]
        info['max_old_ci_difference']=float(max(abs(d.PFC_ci_low-ref.ci_low).max(),abs(d.PFC_ci_high-ref.ci_high).max()))
        info['old_ci_flag_mismatches']=count(d.PFC_ci_excludes_zero!=ref.ci_excludes_zero)
        # Re-scan full edge universe with ranks computed within each group
        full=read(s2/'all_edges.csv.gz',usecols=['source','target','Z','full_status'])
        full=full[full.full_status=='tested'].copy()
        ii=X.index.get_indexer(full.source)
        jj=X.index.get_indexer(full.target)
        assert min(ii.min(),jj.min())>=0
        rsa,rsn=[edgecor(rankdata(X.values[:,g],axis=1,method='average'),ii,jj) for g in (a,~a)]
        zs=zscore(rsa,rsn,*expected)
        assert np.isfinite(zs).all()
        full['rho_AD']=rsa
        full['rho_NO']=rsn
        full['Z_spearman']=zs
        full['same_sign']=zs*full.Z>0
        full['P_spearman']=2*norm.sf(abs(zs))
        full=indexed(full)
        info['spearman']={}
        for label,sub in [('all',full),('main',full.loc[main.index]),('top100',full.loc[main.index[:100]])]:
            info['spearman'][label]=dict(n=len(sub),same=count(sub.same_sign),rho=float(spearmanr(sub.Z,sub.Z_spearman).statistic))
        full.to_csv(out/'spearman_full.csv.gz',index=False,compression={'method':'gzip','mtime':0,'compresslevel':2})
        e=e.join(full.loc[e.index,['Z_spearman','same_sign','P_spearman']])
    else:
        pr=e.loc[old.index]
        info['old_max_r_error']=float(max(abs(pr[region+'_r_AD']-old[region+'_ra']).max(),abs(pr[region+'_r_NO']-old[region+'_rn']).max()))
        az,nz=edgecor(np.nan_to_num(A),u,v),edgecor(np.nan_to_num(N),u,v)
        ez=zscore(az,nz,*expected)
        e[region+'_zero_Z']=ez
        e[region+'_zero_delta']=az-nz
        e[region+'_zero_P']=2*norm.sf(abs(ez))
        e[region+'_zero_same']=ez*e.PFC_delta>0
        e[region+'_zero_sig_same']=e[region+'_zero_same']&(e[region+'_zero_P']<.05)
        ix=e.index.get_indexer(old.index)
        info['old_max_zero_fill_error']=float(max(abs(az[ix]-old[region+'_ra']).max(),abs(nz[ix]-old[region+'_rn']).max()))
        assert info['old_max_zero_fill_error']<1e-8
        info['original_incomplete']=count(pr[region+'_incomplete'])
        e[region+'_same']=e[region+'_delta']*e.PFC_delta>0
        e[region+'_sig_same']=e[region+'_same']&(p<.05)
    info['main_incomplete']=count(e.loc[main.index,region+'_incomplete'])
    info['top_incomplete']=count(e.loc[main.index[:100],region+'_incomplete'])
    info['top_changed_significance']=count((e.loc[main.index[:100],region+'_P_nominal_n']<.05)!=(e.loc[main.index[:100],region+'_P']<.05))
    print(region,info,flush=True)
    del X
c=e.CB_same.astype(int)+e.VC_same.astype(int)
h=e.CB_sig_same.astype(int)+e.VC_sig_same.astype(int)
e['tier']=np.select([h==2,c==2,c==1],[1,2,3],default=4)
e['tier2_sig_regions']=np.where(e.tier==2,h.astype(str),'')
e['old_top100']=e.index.isin(old.index)
e['old_tier1']=e.index.isin(old.index[old.tier==1])
e['all_three_ci_exclude_zero']=e.PFC_ci_excludes_zero&e.CB_ci_excludes_zero&e.VC_ci_excludes_zero
cz=e.CB_zero_same.astype(int)+e.VC_zero_same.astype(int)
hz=e.CB_zero_sig_same.astype(int)+e.VC_zero_sig_same.astype(int)
e['zero_tier']=np.select([hz==2,cz==2,cz==1],[1,2,3],default=4)
assert (e.loc[old.index,'zero_tier']==old.tier).all()
audit['complete_pair_changes_original']=count(e.loc[old.index,'tier']!=old.tier)
audit['complete_pair_changes_new']=count(e.loc[main.index[:100],'tier']!=e.loc[main.index[:100],'zero_tier'])
save(e[(e.CB_incomplete|e.VC_incomplete)&(e.old_top100|e.index.isin(main.index[:100]))],'missing_sensitivity')
e['edge_id']=e.index
e['rank_main']=main.rank_main.astype('Int64')
e['score']=main.score
audit['old_tier_matches']=len(old)
audit['union_edges']=len(e)
for name,d in {**branches,'original':old}.items():
    t=e.loc[d.index].copy()
    t.insert(0,'list_position',range(1,101))
    if name!='original':t['branch_score']=d[{'main':'score','low':'low_score','text':'score','n3':'score_n3'}[name]]
    desc=dict(tiers=[count(t.tier==i) for i in range(1,5)],tier2_none=count(t.tier2_sig_regions=='0'),tier1_negative=count((t.tier==1)&(t.PFC_delta<0)),tier1_original_overlap=count((t.tier==1)&t.old_tier1),PFC_ci=count(t.PFC_ci_excludes_zero))
    for r in ['CB','VC']:
        k=count(t[r+'_same'])
        desc[r]=dict(direction=k,significant_direction=count(t[r+'_sig_same']),p_binomial_direction_reference=float(binomtest(k,100,.5).pvalue),ci=count(t[r+'_ci_excludes_zero']))
    audit['branches'][name]=desc
    save(t,'top100_'+name)
    if name=='main':
        best=t[t.tier==1].copy()
        save(best,'Table1_Tier1')
        save(t[['source','target','rank_main','PFC_Z','PFC_r_AD','PFC_r_NO','PFC_delta','PFC_P','PFC_ci_low','PFC_ci_high','PFC_ci_excludes_zero','tier']],'TableS1_Top100')
        audit['tier1']=dict(genes=len(set(best.source)|set(best.target)),ci={r:count(best[r+'_ci_excludes_zero']) for r in seeds},all_ci=count(best.all_three_ci_exclude_zero))
        save(pd.DataFrame([dict(source=row.source,target=row.target,region=r,n_AD=row[r+'_n_AD'],n_NO=row[r+'_n_NO'],**{k:row[r+'_'+k] for k in ['r_AD','r_NO','delta','Z','P','ci_low','ci_high']}) for _,row in best.iterrows() for r in seeds]),'Figure5_data')
mainout=e.loc[main.index].drop(columns=['tier','tier2_sig_regions','zero_tier'])
audit['main_ci']={r:count(mainout[r+'_ci_excludes_zero']) for r in seeds}
save(mainout,'TableS2_candidates')
change=e[e.old_tier1|(e.index.isin(main.index[:100])&(e.tier==1))].copy()
change['new_tier1']=change.index.isin(best.index)
save(change[['source','target','old_tier1','new_tier1','rank_main','PFC_delta','CB_delta','VC_delta','CB_P','VC_P']],'tier1_comparison')
audit['script_sha256']=sha(Path(__file__))
audit['outputs']={f.name:sha(f) for f in out.iterdir() if f.is_file()}
(out/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),'utf8')
print(audit['branches']['main'],audit['tier1'],audit['main_ci'])
