"""Read-only checks on H16, the packed source and context alignment."""
from dreamerv4.sources import source_file
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
from dreamerv4.data import diamond_data as dd

H16 = Path('runs/imagination-h16-1000-seed20261208')
MODEL = Path('runs/original-ft-full-seed0/model.npz')
BC = Path('runs/bc-frozen-original-ft-full-seed0-10000/policy.npz')
LABELS = Path('runs/inventory/labels.npz')
CACHE = MODEL.parent/'latent-cache'
DATA = Path('data/train.npz')
ROOT = Path('runs/imagination-improvements-20261212-v1')
SEEDS = list(range(6121201,6121206))
WORLDS = list(range(958000,958300))
NAMES = ['A','B','C','D','A1500','B1500']
ACTOR_KEY = 470512

def sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def dump(path,obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,ensure_ascii=False)+'\n',encoding='utf8')
    tmp.replace(path)

def inventory_stats(inv):
    x = inv.reshape(-1,8)
    return dict(n=len(x), early=float((x[:,5:]==0).all(1).mean()),
                present=dict(zip(dd.ITEMS,(x>0).mean(0).tolist())),
                bins=dict(zip(dd.ITEMS,[np.bincount(col,minlength=10).tolist() for col in x.T])))

def inputs():
    with np.load(DATA) as d, np.load(LABELS) as l:
        a, b = d['actions'], d['dones']|d['truncated']
        for k,x in [('actions',a),('boundary',b),('starts',d['starts'])]:
            np.testing.assert_array_equal(l[k],x)
        h = l['hud']
        assert h.shape==(2001,250,8) and h.min()>=0 and h.max()<=9
        assert not h[d['starts'].nonzero()].any()
    return a.astype(np.int32),b,h

def audit():
    p = read(H16/'plan.json')
    if (p['H'],p['B'],p['U'],p['stage'],p['seed']) != (16,16,1000,'pilot',20261208):
        raise ValueError('Expected the original H16-1000 protocol')
    if p['weights'].keys() != {str(MODEL),str(BC)}:
        raise ValueError('Unexpected H16 backbone or prior')
    reference = read(Path('configs/imagination/h16-1000.json'))
    for key in ('gamma','lambda_','optimizer_actor','optimizer_value','temperature','actor_loss'):
        assert p[key] == reference[key], key
    for f,v in p['weights'].items():
        assert sha(f)==v
    assert sha(H16/'policy.npz')==read(H16/'result.json')['policy_sha256']
    changed = [f for f,v in p['source_sha256'].items() if sha(source_file(f))!=v]
    man = read(CACHE/'manifest.json')
    assert sha(CACHE/'train.npy')==p['raw_cache_sha256']==man['arrays']['train']['sha256']
    assert sha(CACHE/'statistics.npz')==man['statistics_sha256']
    src = p['source_fingerprint']
    with zipfile.ZipFile(DATA) as z:
        assert {Path(f.filename).stem:f'{f.CRC:08x}' for f in z.infolist()}==src['array_crc32']
    a,b,h=inputs()
    with np.load(DATA) as z:
        assert hashlib.sha256(str(z['meta']).encode()).hexdigest()==src['meta_sha256'] and DATA.stat().st_size==src['size_bytes']
        deaths,trunc=int(z['dones'].sum()),int(z['truncated'].sum())
        # Exact HUD reread for a regular sample of all streams, both sides of each boundary.
        starts=z['starts']
        assert not (starts[1:len(a)] & ~b[:-1]).any()
        pairs=np.concatenate([np.argwhere(b),np.argwhere(b)+[1,0],np.argwhere(np.arange(a.size).reshape(a.shape)%83==0)])
        frames=z['frames'][tuple(pairs.T)]
    pix,_=dd.read_exact(frames[:,None],np.load(LABELS)['slots'])
    np.testing.assert_array_equal(pix[:,0],h[tuple(pairs.T)])
    index=np.load(H16/'context-index.npy')
    s,e,n,reset=index.T
    t=s+n-1
    np.testing.assert_array_equal(e*2000+t,np.arange(a.size))
    left=np.maximum.accumulate(np.where(np.vstack([np.ones((1,250),bool),b[:-1]]),np.arange(2000)[:,None],0),axis=0)[t,e]
    np.testing.assert_array_equal(s,np.maximum(left,t-31))
    np.testing.assert_array_equal(reset,s==left)
    inv=h[t,e]
    ids=np.load(H16/'sampled-contexts.npz')['ids']
    hist = dict(offline=inventory_stats(inv), H16=inventory_stats(inv[ids]))
    for k in range(3):
        increase=(h[1:,:,5+k]>h[:-1,:,5+k]) & ~b
        assert (a[increase]==11+k).all()
    out=dict(historical=hist,boundaries=int(b.sum()),deaths=deaths,truncations=trunc,
             pixel_checks=len(pairs),labels_sha256=sha(LABELS),index_sha256=sha(H16/'context-index.npy'),
             changed_sources=changed)
    print({k:v for k,v in out.items() if k!='historical'})
    print({k:(v if 'present' not in v else [v['early'],1-v['present']['wood_pickaxe']]) for k,v in hist.items()})
    ROOT.mkdir(exist_ok=True)
    path = ROOT/'audit.json'
    if path.exists() and read(path) != out:
        raise ValueError('Incompatible inputs for existing audit')
    if not path.exists(): dump(path,out)

if __name__=='__main__':
    audit()
