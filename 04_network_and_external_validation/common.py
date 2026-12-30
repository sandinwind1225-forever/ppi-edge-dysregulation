import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='2'
import numpy as np,pandas as pd,scipy,hashlib,json,ast,re,sys,platform
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from input_paths import resolve_input
from scipy import stats,sparse
from collections import Counter,defaultdict
here=Path(__file__).resolve().parent
home=here.parent
meta=json.loads((home/'01_inputs'/'input_manifest.json').read_text('utf8'))['data']
root=Path(os.getenv('JAD_DATA',meta['source']))
paths={a[0]:a[3] for a in meta['files']}
paths.update(json.loads((here/'extra_inputs.json').read_text('utf8')))
out=here/os.getenv('JAD_OUT','results')
out.mkdir(exist_ok=True)
p2=home/'02_screening_and_ranking'/'results'
p3=home/'03_cross_region_validation'/'results'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def src(file):
    (p,)=[s for s in paths if Path(s).name==file]
    return resolve_input(root, p, paths[p])
def read(p,**kw):return pd.read_csv(p,keep_default_na=False,na_values=['','nan','NaN'],encoding='utf-8-sig',**kw)
def raw(s,**kw):return read(src(s+'.csv'),**kw)
def prior(p,s):
    f=p/s
    assert sha(f)==json.loads((p/'audit.json').read_text('utf8'))['output_sha256' if p==p2 else 'outputs'][s]
    return read(f)
def save(d,s):d.to_csv(out/(s+'.csv'),index=False,encoding='utf-8-sig')
def dump(d,s):
    (out/(s+'.json')).write_text(json.dumps(d,indent=2,ensure_ascii=False,default=lambda v:v.item()),'utf8')
    print(s,str(d)[:500],flush=True)
def keys(d):return pd.Index(['|'.join(sorted(x)) for x in zip(d.source,d.target)])
def ends(d):return set(d.source)|set(d.target)
def bh(p):return stats.false_discovery_control(np.asarray(p))
def assignment(f,name):
    return next(ast.literal_eval(n.value) for n in ast.parse(f.read_text('utf-8-sig')).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')==name)
E=prior(p2,'all_edges.csv.gz')
C=prior(p2,'candidates_main.csv')
T=prior(p3,'Table1_Tier1.csv')
F=C.iloc[:100]
assert len(E)==175263 and len(C)==1231 and len(T)==24 and ends(T)<=ends(F) and set(keys(T))<=set(keys(F))
G=pd.Index(sorted(ends(E)))
def idx(d):return G.get_indexer(d.source),G.get_indexer(d.target)
def deg(d):return np.bincount(np.concatenate(idx(d)),minlength=len(G))
D=deg(E)
N=len(G)
B=10000
def standard(x):
    x=x-x.mean(axis=1,keepdims=True)
    with np.errstate(invalid='ignore',divide='ignore'):return x/np.linalg.norm(x,axis=1,keepdims=True)
def cor(Z,i,j):
    a=np.empty(i.shape)
    for start in range(0,len(i),4000):
        s=slice(start,start+4000)
        a[s]=np.einsum('ij,ij->i',Z[i[s]],Z[j[s]])
    return np.clip(a,-.999999,.999999)
def scan(X,y,i,j,k=0):
    a,b=[cor(standard(X[:,m]),i,j) for m in [y,~y]]
    return (np.arctanh(a)-np.arctanh(b))/np.sqrt(1/(y.sum()-3-k)+1/((~y).sum()-3-k))
