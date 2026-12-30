"""Rebuild JAD steps 06-09 from frozen gene-level inputs. Python 3.11."""
import argparse, hashlib, json, sys, platform
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from input_paths import resolve_input
import numpy as np
import pandas as pd
import scipy
from scipy.special import log_ndtr
from scipy.stats import norm, pearsonr

parser=argparse.ArgumentParser()
parser.add_argument('--manifest',type=Path,default=Path(__file__).resolve().parents[1]/'01_inputs'/'input_manifest.json')
parser.add_argument('--root',type=Path)
parser.add_argument('--out',required=True,type=Path)
args=parser.parse_args()
meta=json.loads(args.manifest.read_text(encoding='utf-8'))['data']
root=args.root or Path(meta['source'])
out=args.out
out.mkdir(parents=True,exist_ok=False)
info=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,inputs={})
def digest(f):
    with f.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()
def read(name,**kw):
    (rec,)=[r for r in meta['files'] if Path(r[0]).name==name+'.csv']
    f=resolve_input(root, rec[0], rec[3])
    info['inputs'][rec[0]]=rec[3]
    return pd.read_csv(f,encoding='utf-8-sig',keep_default_na=False,na_values=['','NaN','nan'],**kw)
def save(x,name):
    x.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
def key(x):
    return pd.Index(['|'.join(sorted(a)) for a in zip(x.source,x.target)])
X=read('hbtrc_pfc_expr_gene',index_col=0)
labels=read('hbtrc_pfc_labels',index_col=0)
proxy=read('apoe_expression_proxy',index_col=0).eps4_proxy
e=read('discovery_edge_list')
m=len(e)
assert m==175263 and key(e).is_unique and (e.source!=e.target).all()
assert X.index.is_unique and labels.index.is_unique and proxy.index.is_unique
assert set(X.columns)==set(proxy.index)==set(labels.index) and len(X.columns)==548
groups=labels.loc[X.columns,'group'].to_numpy()
c=proxy.loc[X.columns].to_numpy(float)
A=groups=='AD'
B=groups=='Normal'
L=c<np.median(c)
assert np.isfinite(c).all() and [A.sum(),B.sum(),(A&L).sum(),(B&L).sum()]==[383,165,154,119]
i=X.index.get_indexer(e.source)
j=X.index.get_indexer(e.target)
assert min(i.min(),j.min())>=0
x=X.to_numpy(float)
assert not np.isinf(x).any()
old=read('hbtrc_pfc_all_edges_combined').set_index(['source','target']).loc[pd.MultiIndex.from_frame(e[['source','target']])].reset_index()
assert len(old)==m
def lp(z): return np.log(2.)+log_ndtr(-np.abs(z))
def fisher(a,b,na,nb,k=0):
    return (np.arctanh(a)-np.arctanh(b))/np.sqrt(1/(na-3-k)+1/(nb-3-k))
def scan(mask,partial):
    y=x[:,mask].copy()
    y-=y.mean(axis=1,keepdims=True)
    if partial:
        h=c[mask]-c[mask].mean()
        y-=np.outer(y@h/(h@h),h)
    scale=np.linalg.norm(y,axis=1)
    y/=np.where(scale>1e-12,scale,np.nan)[:,None]
    r=np.empty(m)
    for start in range(0,m,4096):
        sl=slice(start,start+4096)
        r[sl]=np.einsum('ij,ij->i',y[i[sl]],y[j[sl]])
    r[np.abs(r)>=1]=np.nan
    return r
info['checks']={}
for tag,mask,partial in [('',np.ones(len(c),bool),False),('_ctrl',np.ones(len(c),bool),True),('_strat_apoelow',L,False),('_strat_apoehigh',~L,False)]:
    a,b=scan(A&mask,partial),scan(B&mask,partial)
    na,nb=int((A&mask).sum()),int((B&mask).sum())
    z=fisher(a,b,na,nb,int(partial))
    ref=fisher(a,b,na,nb)
    zkey='Z'+tag
    sfx=tag.replace('_strat','') if not partial else ''
    for g,r in [('AD',a),('NO',b)]:
        e[('r_ctrl_' if partial else 'r_')+g+sfx]=r
    if not partial:
        e['n_AD'+sfx]=na
        e['n_NO'+sfx]=nb
    else: e['Z_ctrl_n3']=ref
    e[zkey]=z
    pk='p'+(tag or '_unctrl')
    e['log_'+pk]=lp(z)
    e[pk]=np.exp(lp(z))
    good=np.isfinite(ref)
    info['checks'][zkey]=dict(testable=int(good.sum()),max_abs_difference_n3=float(np.max(np.abs(ref[good]-old[zkey].to_numpy()[good]))))
    print(zkey,info['checks'][zkey],flush=True)
    # Independent check via explicit least squares and Pearson correlation
    errs=[]
    for t in np.random.default_rng(20261229).choice(np.flatnonzero(good),32,replace=False):
        for mg,r in [(A&mask,a),(B&mask,b)]:
            xy=x[[i[t],j[t]]][:,mg].T
            if partial:
                D=np.column_stack((np.ones(mg.sum()),c[mg]))
                xy=xy-D@np.linalg.lstsq(D,xy,rcond=None)[0]
            errs.append(abs(pearsonr(*xy.T).statistic-r[t]))
    assert max(errs)<1e-10
    info['checks'][zkey]['max_r_error']=float(max(errs))
for g,mask in [('AD',A),('NO',B)]:
    miss=~np.isfinite(x[:,mask])
    n=mask.sum()-np.array([(miss[u]|miss[v]).sum() for u,v in zip(i,j)])
    e['n_'+g]=n
    assert np.array_equal(n,old['n_'+g])
bad=(e.n_AD<383)|(e.n_NO<165)
assert np.array_equal(bad,e.Z.isna()) and np.array_equal(bad,old.Z==0)
e['diff_r']=e.r_AD-e.r_NO
e['full_status']=np.where(bad,'incomplete_pair','tested')
e['edge_id']=key(e)
e['original_candidate']=e.edge_id.isin(key(read('discovery_bonferroni_full')))
e['original_top100']=e.edge_id.isin(key(read('discovery_top_candidates')))
e['old_p_unctrl']=old.p_unctrl
e['old_p_ctrl']=old.p_ctrl
e['old_p_combined']=old.p_combined
e['old_shrink']=old.shrink_flag
e['gate1']=e.log_p_unctrl<np.log(.05)
e['low_bonf']=e.log_p_strat_apoelow<np.log(.05/m)
e['gate2']=(e.Z_strat_apoelow*e.Z_strat_apoehigh>0)&(e.log_p_strat_apoelow<np.log(.05))
e['gate2_text']=(e.Z_strat_apoelow*e.Z>0)&(e.log_p_strat_apoelow<np.log(.05))
e['log_ratio']=e.log_p_ctrl-e.log_p_unctrl
e['shrink']=e.log_ratio>=np.log(100.)
e['gate3']=(e.log_p_ctrl<np.log(.05))&(e.log_ratio<np.log(100.))
e['score']=-(e.log_p_strat_apoelow+e.log_p_ctrl)
e['score_n3']=-(e.log_p_strat_apoelow+lp(e.Z_ctrl_n3))
e['low_score']=-e.log_p_strat_apoelow
e['gate3_n3']=(lp(e.Z_ctrl_n3)<np.log(.05))&((lp(e.Z_ctrl_n3)-e.log_p_unctrl)<np.log(100.))
e['reason']=np.select([bad,~e.low_bonf,e.Z_strat_apoehigh.isna(),~e.gate2,~e.gate1,e.Z_ctrl.isna(),~(e.log_p_ctrl<np.log(.05)),e.shrink],['missing_full','low_not_bonf','missing_high','direction','full_not_nominal','invalid_ctrl','ctrl_not_nominal','shrink'],default='included')
def rank(g2,g3,score):
    ok=e.low_bonf & e.gate1 & g2 & g3
    idx=e[ok].sort_values([score,'edge_id'],ascending=[False,True]).index
    assert e.loc[idx,score].notna().all()
    return pd.Series(np.arange(1,len(idx)+1),index=idx).reindex(e.index).astype('Int64')
e['rank_main']=rank(e.gate2,e.gate3,'score')
e['rank_n3']=rank(e.gate2,e.gate3_n3,'score_n3')
e['rank_text']=rank(e.gate2_text,e.gate3,'score')
e['rank_low']=rank(e.gate2,e.gate3,'low_score')
main=e.rank_main.notna()
assert (main==(e.reason=='included')).all()
top=e.rank_main.fillna(m)<=100
info['counts']={k:int(v.sum()) for k,v in dict(all_tested=~bad,missing=bad,nominal=e.gate1,full_bonf=e.log_p_unctrl<np.log(.05/m),low_bonf=e.low_bonf,low_direction=e.low_bonf&e.gate2,after_full=e.low_bonf&e.gate2&e.gate1,after_ctrl=e.low_bonf&e.gate2&e.gate1&(e.log_p_ctrl<np.log(.05)),main=main,lost=e.original_candidate&~main,gained=main&~e.original_candidate,old_top_overlap=top&e.original_top100,old_zero_p=main&(old.p_unctrl==0),zero_corrected=main&(e.p_unctrl==0),n3_lost=e.rank_n3.notna()&~main,n3_gained=e.rank_n3.isna()&main).items()}
info['counts']['genes']=int(pd.unique(e.loc[main,['source','target']].values.ravel()).size)
info['branches']={}
for branch,score in [('main','score'),('n3','score_n3'),('text','score'),('low','low_score')]:
    rk='rank_'+branch
    d=e[e[rk].notna()].sort_values(rk)
    info['branches'][branch]=dict(n=len(d),main_top_overlap=int(top[d.index[:100]].sum()),original_top_overlap=int(d.original_top100[:100].sum()),boundary_gap=float(d[score].iloc[99]-d[score].iloc[100]))
    save(d.head(100),'top100_'+branch)
    if branch=='main': save(d,'candidates_main')
save(e[e.low_bonf],'screened_3000')
save(e[main^e.original_candidate],'candidate_changes')
save(e[top^e.original_top100],'top100_changes')
save(e.loc[bad,['source','target','n_AD','n_NO','full_status']],'incomplete')
save(e[e.low_bonf & (main^e.rank_n3.notna())],'df_changes')
info['excluded_original']=e.loc[e.original_candidate & ~main,'reason'].value_counts().to_dict()
print(info['counts'],info['branches'],flush=True)
e.to_csv(out/'all_edges.csv.gz',index=False,compression={'method':'gzip','compresslevel':2,'mtime':0})
info['script_sha256']=digest(Path(__file__))
info['output_sha256']={f.name:digest(f) for f in out.iterdir() if f.is_file()}
(out/'audit.json').write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf8')
