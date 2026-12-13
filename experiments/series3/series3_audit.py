from experiments.series3.series3_common import *
from experiments.signal.signal_diagnostics_metrics import returns,advantage,centered,agree,pairs
import zipfile, re, importlib.util
def prior():
    o={}
    for arm in ['BC','A','A1500','B','C','D','B1500']:
        r=[];a=[]
        for seed in ([0] if arm=='BC' else SEEDS):
            for i in range(10):
                with np.load(OLD/'real'/f'{arm}-{seed}/wave-{i}.npz') as z:
                    r.extend(z['reward'].sum(0,dtype=float))
                    a.extend(z['achievements'])
        o[arm]=[float(np.mean(r)),float(np.expm1(np.log1p(100*np.mean(a,0)).mean()))]
    def get(tag,n,folder='actions'):
        data=[]
        for i in range(n):
            with np.load(S2/folder/f'{tag}-{i:03}.npz') as z:
                data.append({k:z[k] for k in z.files if k in ['subset','w_v','w_reward','e_reward','w_done','e_done']})
        return {k:np.concatenate([d[k] for d in data]) for k in data[0]}
    def mc(z,k,h):return returns(z[k+'_reward'],z[k+'_done'],h)
    z=get('BC',64)
    o['BC_pair']=[agree(*[pairs(mc(z,k,h).mean(-1)) for k in 'we']).mean() for h in [8,16]]
    z=get('C',64)
    y=centered(mc(z,'e',16).mean(-1),z['subset'])
    x=advantage(z['w_reward'],z['w_done'],z['w_v'],16)
    u=x.mean(-1)
    o['C_sign']=dict(single=agree(x,y[...,None]).mean(),eight=agree(u,y).mean(),
        mc=agree(centered(mc(z,'w',16).mean(-1),z['subset']),y).mean(),
        centered=agree(centered(u,z['subset']),y).mean(),same=((u>=0).all(1)|(u<0).all(1)).mean(),
        shared_centered=agree(x-(x*z['subset'][...,None]).sum(1,keepdims=True)/z['subset'].sum(1)[:,None,None],y[...,None]).mean())
    rng=np.random.default_rng(746)
    p=z['subset']/z['subset'].sum(1,keepdims=True)
    rep=(rng.random((256,256,4,1))>p.cumsum(1)[:,None,None,:]).sum(-1)
    ii=np.arange(256)[:,None,None]
    q=x[ii,rep,np.arange(4)]
    o['C_sign']['approx_loo_4']=agree(q-q.mean(-1,keepdims=True),y[ii,rep]).mean()
    z=get('BC-0',24,'policies')
    for tag in ['C','A1500']:
        vals=[get(f'{tag}-{s}',24,'policies') for s in SEEDS]
        o[tag+'_probe']=dict(terminal={h:[np.mean([v[k+'_done'][...,:h].any(-1) for v in vals]) for k in 'ew'] for h in [4,8,16,32,64,128]},
            v=np.mean([v['w_v'][...,0] for v in vals],dtype=float),
            mc128=[np.mean([mc(v,k,128) for v in vals]) for k in 'ew'],
            delta64=[np.mean([mc(v,k,64) for v in vals])-mc(z,k,64).mean() for k in 'ew'])
    sleep=[]
    for tag in ['B','C','B_sleep_C','C_sleep_B']:
        arr=[]
        for s in SEEDS:
            for i in range(10):
                with np.load(S2/'sleep'/f'{tag}-{s}-{i}.npz') as z:
                    arr.extend(zip(z['reward'].sum(0,dtype=float),(z['ach'][:,:,15]&z['active']).any(0)))
        sleep.append(np.mean(arr,0))
    o['sleep_return_wake']=((sleep[2]-sleep[0]+sleep[1]-sleep[3])/2).tolist()
    return o
def data():
    file=Path('data/train.npz')
    with zipfile.ZipFile(file) as z:
        assert {Path(f.filename).stem:f'{f.CRC:08x}' for f in z.infolist()}==BASE['source_fingerprint']['array_crc32']
    a,b,h=inputs()
    with np.load(file) as z,np.load(LABELS) as l:
        y,t=z['dones'],z['truncated']
        assert not (y&t).any() and np.isfinite(z['rewards']).all() and np.isin(a,np.arange(17)).all()
        assert a.shape==y.shape==t.shape==(2000,250)
        assert not z['rewards'][t].any()
        return dict(meta=str(z['meta']),labels=l.files,death=int(y.sum()),trunc=int(t.sum()),negative=int((~b).sum()),
            starts=int(z['starts'].sum()),invalid=0,labels_hash=sha(LABELS))
if __name__=='__main__':
    plans=[p for p in Path('runs').rglob('*.json') if ('plan' in p.name or p.name=='protocol.json') and R not in p.parents]
    matches=[str(p) for p in plans if re.search(r'(?<!\d)962[012]\d\d(?!\d)',p.read_text(errors='replace'))]
    print('plans',len(plans),matches)
    assert not matches
    out=dict(data=data(),plans=[str(p) for p in plans],previous=prior(),
        modules={k:importlib.util.find_spec(k) is not None for k in ('scipy','sklearn','matplotlib','pandas')})
    dump(R/'audit.json',out)
    print(out['modules'],out['data']['labels'],out['previous']['C_sign'])
