"""Prepare common-state BC/random forks and death/control windows; no fitting."""
from dreamerv4.sources import source_file
import argparse
import json
import shutil
import time
from pathlib import Path
from dreamerv4.reward import evaluate_reward_long as long
from craftax.craftax_env import make_craftax_env_from_name

bc,np,jnp,jax,nnx=long.bc,long.np,long.jnp,long.jax,long.nnx
ANCHORS=(7,31,63,95)
HORIZONS=(8,16,32)


@nnx.jit
def policy_action(model,head,state,key):
    z,incoming,n,_=state
    kf,ka=jax.random.split(key)
    h=bc.frozen_features(model.wm,z,incoming,kf)[:,n-1]
    return jax.random.categorical(ka,head(h),axis=-1).astype(jnp.int32)


def freeze_inactive(old,new,active):
    return jax.tree.map(lambda after,before:jnp.where(jnp.asarray(active).reshape(
        (len(active),)+(1,)*(after.ndim-1)),after,before),new,old)


def context_at(latents,actions,episode,start):
    """Only RGB through start and executed incoming actions enter the context."""
    lo=max(0,start-31);length=start-lo+1
    z=np.zeros((32,4,4,32),np.float32);a=np.zeros(32,np.int32)
    z[:length]=latents[lo:start+1,episode]
    for slot,t in enumerate(range(lo,start+1)):
        a[slot]=actions[t-1,episode] if t>0 else 0
    return z,a,length


def dump_state(path,state,meta):
    """Persist all native EnvState leaves used by both forks, with leaf paths."""
    paths,_=jax.tree_util.tree_flatten_with_path(state)
    values={f'state_{i}':np.asarray(v) for i,(_,v) in enumerate(paths)}
    meta=dict(meta,leaf_paths=[str(p) for p,_ in paths])
    bc.train.atomic_save_npz(path,**values,meta=json.dumps(meta))
    with np.load(path,allow_pickle=False) as saved:
        for key,value in values.items():np.testing.assert_array_equal(saved[key],value)
    return bc.file_hash(path)


def run(args):
    started=time.perf_counter()
    source_plan=json.loads((args.source/'plan.json').read_text())
    result=json.loads((args.source/'result.json').read_text())
    replay=json.loads((args.source/'rgb-replay/replay.json').read_text())
    if bc.file_hash(args.source/'transitions.npz')!=replay['source_trace_sha256']:
        raise ValueError('Saved source trace changed.')
    if bc.file_hash(args.source/'rgb-replay/frames.npy')!=replay['frames_sha256']:
        raise ValueError('Replay RGB changed.')
    seeds=source_plan['diagnostic_seeds'];n=len(seeds)
    if n!=10:raise ValueError('Expected the declared ten development worlds.')
    with np.load(args.source/'transitions.npz',allow_pickle=False) as d:trace={k:d[k] for k in d.files}
    protected={str(v):bc.file_hash(v) for v in (args.model,args.policy,args.finetuned_reward)}
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'source').mkdir();(args.out/'states').mkdir()
    for name in ('prepare_reward_control_probes.py','train_bc_frozen.py','train.py','evaluate_reward_long.py'):
        shutil.copyfile(source_file(name),args.out/'source'/name)
    plan=dict(source=str(args.source),protected_files=protected,anchors=list(ANCHORS),horizons=list(HORIZONS),
        worlds=seeds,pairs=40,branches=['bc10000','random'],model_repeats=4,
        model_noise='Same key and batch shape in separate BC/random calls: common noise per pair/repeat',
        real_rng='Both branches share fresh future environment keys, distinct from source-prefix keys',
        true_return_tie_epsilon=1e-5,predicted_return_tie_epsilon=1e-5,death_tail=16,
        policy_sampling='BC10000 categoricalT1; random uniform17; actions generated in real env then replayed open-loop in WM',
        ordinary_window='start=min(31,length-horizon-1), ends strictly before recorded death; context lengths stored',
        post_terminal_actions='NOOP, true rewards absorbing zero after real death',
        final_test_used=False,optimizer_updates=0,new_training_data=False,
        source_sha256={v.name:bc.file_hash(v) for v in (args.out/'source').iterdir()})
    (args.out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    quick={}
    for name in ('reward-twohot-full-seed0','reward-post-ft-full-seed0'):
        path=Path('runs')/name/'evaluation/long-predictions.npz'
        with np.load(path,allow_pickle=False) as d:
            methods=[k for k in d.files if k not in ('true_reward','actions','latent_mse','done_real','done_generated')]
            quick[name]={}
            for h in HORIZONS:
                truth=d['true_reward'][:,:h].sum(1,dtype=np.float64)
                quick[name][str(h)]={k:float(np.abs(d[k][:,:h].sum(1,dtype=np.float64)-truth).mean()) for k in methods}
    (args.out/'saved-short-errors.json').write_text(json.dumps(dict(metrics=quick,
        limitation='Saved12 clips have different contexts per policy; these are MAEs, not strict paired ranking.'),indent=2)+'\n')
    model=bc.train.load_model(args.model);head,_=bc.load_policy(args.policy,protected[str(args.model)])
    frozen=[bc.state_hash(model),bc.state_hash(head)]
    frames=np.load(args.source/'rgb-replay/frames.npy',mmap_mode='r',allow_pickle=False)
    # This entire array is only an encoding cache; each use slices past/current frames.
    latent=long.encode_replay(model,frames)
    env=make_craftax_env_from_name(source_plan['environment'],auto_reset=False);params=env.default_params
    if str(params)!=result['native_params']:raise ValueError('Craftax params changed.')
    reset=jax.jit(jax.vmap(lambda key:env.reset(key,params)))
    advance=jax.jit(jax.vmap(lambda key,state,action:env.step(key,state,action,params)))
    keys=jax.vmap(jax.random.PRNGKey)(jnp.asarray(seeds,jnp.uint32))
    obs,state=reset(keys);source_ids=np.arange(n,2*n)
    snapshots={}
    for t in range(max(ANCHORS)):
        ks=jax.vmap(lambda k:jax.random.fold_in(k,t+1))(keys)
        obs,state,reward,done,_=advance(ks,state,jnp.asarray(trace['actions'][t,source_ids]))
        np.testing.assert_array_equal(np.asarray(reward),trace['rewards'][t,source_ids])
        np.testing.assert_array_equal(np.asarray(done),trace['done'][t,source_ids])
        np.testing.assert_array_equal(np.asarray(state.player_position),trace['positions'][t,source_ids])
        np.testing.assert_array_equal(np.asarray(state.player_health),trace['health'][t,source_ids])
        if t+1 in ANCHORS:
            pixels=np.asarray(jnp.round(jnp.clip(obs*255.,0,255)).astype(jnp.uint8))
            np.testing.assert_array_equal(pixels,frames[t+1,source_ids])
            snapshots[t+1]=state
    ranking={k:[] for k in ('context_z','context_actions','context_length','actions','true_reward','true_done','true_active','future_z')}
    state_hashes={}
    for anchor in ANCHORS:
        origin=snapshots[anchor]
        state_hashes[str(anchor)]=dump_state(args.out/f'states/anchor-{anchor:03d}.npz',origin,dict(anchor=anchor,seeds=seeds))
        state=jax.tree.map(lambda v:jnp.concatenate((v,v)),origin)
        for leaf in jax.tree.leaves(state):np.testing.assert_array_equal(np.asarray(leaf[:n]),np.asarray(leaf[n:]))
        contexts=[context_at(latent,trace['actions'],int(e),anchor) for e in source_ids]
        z=np.stack([v[0] for v in contexts]);a=np.stack([v[1] for v in contexts]);length=contexts[0][2]
        assert all(v[2]==length for v in contexts)
        history=(jnp.asarray(z),jnp.asarray(a),jnp.int32(length),jnp.int32(length))
        alive=np.ones(2*n,bool);values={k:[] for k in ('actions','true_reward','true_done','true_active','future_z')}
        for t in range(32):
            action_bc=policy_action(model,head,history,jax.random.fold_in(jax.random.key(8182),anchor*32+t))
            action_random=jax.random.randint(jax.random.fold_in(jax.random.key(9293),anchor*32+t),(n,),0,17)
            action=jnp.where(jnp.asarray(alive),jnp.concatenate((action_bc,action_random)),0)
            step_keys=jnp.tile(jax.vmap(lambda k:jax.random.fold_in(k,100000+anchor*64+t))(keys),(2,1))
            before=alive.copy()
            next_obs,next_state,reward,done,_=advance(step_keys,state,action)
            state=freeze_inactive(state,next_state,before)
            alive &= ~np.asarray(done,bool)
            # Terminal observation is retained, no auto-reset; post-terminal entries remain absorbing.
            if t==0:
                old_obs=jnp.concatenate((jnp.asarray(frames[anchor,source_ids])/255.,)*2)
            next_obs=jnp.where(jnp.asarray(before)[:,None,None,None],next_obs,old_obs)
            old_obs=next_obs
            pixels=jnp.round(jnp.clip(next_obs*255.,0,255)).astype(jnp.uint8)
            next_z=long.encode(model,pixels)
            history=long.append_real(history,next_z[:n],action[:n])
            values['actions'].append(np.asarray(action))
            values['true_reward'].append(np.where(before,np.asarray(reward),0.))
            values['true_done'].append(np.asarray(done,bool)&before)
            values['true_active'].append(before)
            values['future_z'].append(np.asarray(next_z))
        ranking['context_z'].append(z);ranking['context_actions'].append(a);ranking['context_length'].append(length)
        for name,value in values.items():
            array=np.stack(value,1) # [branch*world,time,...]
            ranking[name].append(np.stack((array[:n],array[n:]),axis=1))
        print(f'[prepare ranking] common anchor={anchor}, worlds={n}; both branches complete',flush=True)
    bc.train.atomic_save_npz(args.out/'ranking.npz',**{k:np.asarray(v) for k,v in ranking.items()})
    windows=[]
    death={k:[] for k in ('context_z','context_actions','context_length','actions','true_reward','true_done','true_active','future_z','horizon')}
    total_steps=trace['actions'].shape[0]
    for horizon in HORIZONS:
        for kind in ('death','ordinary'):
            for e,episode in enumerate(result['episodes']):
                length=episode['length']
                assert episode['terminated'] and length>horizon
                start=length-horizon if kind=='death' else min(31,length-horizon-1)
                z,a,c=context_at(latent,trace['actions'],e,start)
                window=dict(index=len(windows),horizon=horizon,kind=kind,episode=e,policy=episode['policy'],seed=episode['seed'],
                            start=start,length=length,context_length=c,full_context=c==32)
                windows.append(window)
                steps=start+np.arange(horizon+16)
                safe=np.minimum(steps,total_steps-1)
                active=(steps<length)
                acts=np.where(active,trace['actions'][safe,e],0)
                rewards=np.where(active,trace['rewards'][safe,e],0.)
                dones=(steps==length-1)
                future=latent[np.minimum(steps+1,len(latent)-1),e]
                future=np.where(active[:,None,None,None],future,latent[length,e])
                assert (not dones[:horizon].any()) if kind=='ordinary' else (dones[horizon-1] and dones[:horizon].sum()==1)
                death['context_z'].append(z);death['context_actions'].append(a);death['context_length'].append(c)
                death['horizon'].append(horizon)
                for name,value in (('actions',acts),('true_reward',rewards),('true_done',dones),('true_active',active)):
                    death[name].append(np.pad(value,(0,48-len(value))))
                death['future_z'].append(np.pad(future,((0,48-len(future)),(0,0),(0,0),(0,0))))
    bc.train.atomic_save_npz(args.out/'death-windows.npz',**{k:np.asarray(v) for k,v in death.items()})
    (args.out/'death-selection.json').write_text(json.dumps(windows,indent=2)+'\n')
    assert frozen==[bc.state_hash(model),bc.state_hash(head)]
    assert all(bc.file_hash(path)==digest for path,digest in protected.items())
    report=dict(status='complete',optimizer_updates=0,pairs=40,death_windows=90,ordinary_windows=90,
                native_fork_states_equal=True,source_prefix_replayed_exactly=True,protected_files_unchanged=True,
                frozen_state_before=frozen,frozen_state_after=[bc.state_hash(model),bc.state_hash(head)],
                state_files=state_hashes,ranking_sha256=bc.file_hash(args.out/'ranking.npz'),
                death_sha256=bc.file_hash(args.out/'death-windows.npz'),elapsed_s=time.perf_counter()-started)
    (args.out/'preparation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('runs/bc-real-diagnostic-seeds910000'))
    p.add_argument('--model',type=Path,default=Path('runs/original-ft-full-seed0/model.npz'))
    p.add_argument('--policy',type=Path,default=Path('runs/bc-frozen-original-ft-full-seed0-10000/policy.npz'))
    p.add_argument('--finetuned-reward',type=Path,default=Path('runs/reward-post-ft-full-seed0/reward.npz'))
    p.add_argument('--out',type=Path,default=Path('runs/reward-control-probes-seed20261208'))
    run(p.parse_args())
