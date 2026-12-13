"""Reward-only fine-tuning of a copy of the inherited post-state reward head.

Frozen world model/BC. All250 offline streams, no holdout. Post-frame targets
exclude death/truncation replacements. Overlap one context frame between windows
to cover every available outgoing transition once per epoch.
"""
from dreamerv4.sources import source_file
import argparse
import csv
import hashlib
import json
import shutil
import time
import zipfile
from pathlib import Path
from dreamerv4.reward import train_reward_twohot as r

bc, np, jnp, jax, nnx, optax = r.bc, r.np, r.jnp, r.jax, r.nnx, r.optax


class PostRewardHead(nnx.Module):
    def __init__(self, source):
        # A new module/Variable tree; no mutable references shared with the WM.
        self.network = jax.tree.map(lambda x: jnp.array(x, copy=True), source)

    def __call__(self, features, actions):
        """Same inherited MLP; action is already part of the post-state feature."""
        return self.network(features).astype(jnp.float32)


def post_windows(boundary):
    """[start_frame,stream,frame_count,reset]; never include replacement RGB.

    A boundary at outgoing transition t makes frame t+1 the next piece's first
    frame. Post-state supervision is limited to slots1..31 of each window.
    Adjacent windows overlap one frame to retain the otherwise missing pair.
    """
    if boundary.ndim != 2:
        raise ValueError('Expected [time,stream] boundaries.')
    result = []
    for stream in range(boundary.shape[1]):
        cuts = np.unique(np.r_[0, np.flatnonzero(boundary[:, stream]) + 1, len(boundary) + 1])
        for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
            for start in range(int(lo), int(hi)-1, 31):
                result.append((start, stream, min(32, int(hi)-start), int(start == lo)))
    return np.asarray(result, np.int32)


def real_windows(lengths):
    """Real replay retains actual terminal RGB, so its death target is evaluable."""
    return np.asarray([(start, e, min(32, int(length)+1-start), int(start == 0))
        for e, length in enumerate(lengths) for start in range(0, int(length), 31)], np.int32)


@jax.jit
def post_batch(raw, actions, rewards, mean, std, windows, active):
    """Post-frame j predicts rewards[j-1] under incoming actions[j-1]."""
    start, stream, length, reset = windows.T
    offset = jnp.arange(32)[None]
    frames = start[:, None] + offset
    valid = (offset > 0) & (offset < length[:, None]) & active[:, None]
    safe_frame = jnp.minimum(frames, len(raw)-1)
    safe_target = jnp.clip(frames-1, 0, len(actions)-1)
    z = (raw[safe_frame, stream[:, None]]-mean)/std
    incoming = actions[safe_target, stream[:, None]]
    incoming = jnp.where((frames == 0) | ((offset == 0) & reset[:, None].astype(bool)), 0, incoming)
    present = (offset < length[:, None]) & active[:, None]
    return (jnp.where(present[..., None, None, None], z, 0.),
            jnp.where(present, incoming, 0), rewards[safe_target, stream[:, None]], valid)


@nnx.jit
def pair_logits(model, head, features, actions):
    return head(features, actions), model.wm.reward(features).astype(jnp.float32)


def load_post_head(path, model, backbone_sha256):
    template = PostRewardHead(model.wm.reward)
    leaves, structure = jax.tree.flatten(template)
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive['meta']))
        if (meta.get('kind'), meta.get('backbone_sha256')) != ('post_reward_twohot_ft_v1', backbone_sha256):
            raise ValueError('Post-state reward checkpoint/backbone mismatch.')
        if {k for k in archive.files if k.startswith('arr_')} != {f'arr_{i}' for i in range(len(leaves))}:
            raise ValueError('Wrong post-state head array schema.')
        values = [archive[f'arr_{i}'] for i in range(len(leaves))]
        for value, expected in zip(values, leaves, strict=True):
            if value.shape != expected.shape or value.dtype != expected.dtype or not np.isfinite(value).all():
                raise ValueError('Invalid post-state head values.')
    return jax.tree.unflatten(structure, [jnp.asarray(v) for v in values]), meta


def diagnose(model, head, raw, actions, rewards, windows, batch=64, seed=991, normalized=False):
    """Paired head/control on identical post-state features, no parameter updates."""
    mean, std = (jnp.zeros(32), jnp.ones(32)) if normalized else (model.tok.mean[...], model.tok.std[...])
    collected = {k: [] for k in ('prediction','baseline','target','ce','baseline_ce','coordinates')}
    for start in range(0, len(windows), batch):
        block = windows[start:start+batch]
        padded = np.pad(block, ((0, batch-len(block)), (0, 0)))
        z, incoming, target, valid = post_batch(raw, actions, rewards, mean, std,
                                               jnp.asarray(padded), jnp.arange(batch) < len(block))
        h = bc.frozen_features(model.wm, z, incoming, jax.random.fold_in(jax.random.key(seed), start))
        logits, control = pair_logits(model, head, h, incoming)
        ce = -jnp.sum(r.twohot(target)*jax.nn.log_softmax(logits), -1)
        control_ce = -jnp.sum(r.twohot(target)*jax.nn.log_softmax(control), -1)
        pred, baseline, truth, ce, control_ce, mask = map(np.asarray, (r.decode(logits),r.decode(control),target,ce,control_ce,valid))
        for name, value in zip(('prediction','baseline','target','ce','baseline_ce'), (pred,baseline,truth,ce,control_ce), strict=True):
            collected[name].append(value[mask])
        times = padded[:, 0, None]+np.arange(32)-1
        streams = np.broadcast_to(padded[:, 1, None], times.shape)
        collected['coordinates'].append(np.stack((times[mask], streams[mask]), -1))
    arrays = {k: np.concatenate(v) for k,v in collected.items()}
    summary = {method: dict(r.metrics(arrays['target'], arrays[key]),
                           ce=float(arrays[ce].mean(dtype=np.float64)))
               for method,key,ce in (('finetuned','prediction','ce'),('inherited','baseline','baseline_ce'))}
    return summary, arrays


def run(args):
    started = time.perf_counter()
    if args.steps < 2 or args.batch < 1 or args.lr <= 0:
        raise ValueError('Expected steps>=2, batch>=1, lr>0.')
    cache = args.model.parent / 'latent-cache'
    manifest = json.loads((cache / 'manifest.json').read_text())
    if manifest['split']['train_stream_ids'] != list(range(250)) or manifest['split']['validation_stream_ids']:
        raise ValueError('Expected all250 source streams, no holdout.')
    if bc.file_hash(cache/'train.npy') != manifest['arrays']['train']['sha256'] or bc.file_hash(cache/'statistics.npz') != manifest['statistics_sha256']:
        raise ValueError('Cache/statistics fingerprint mismatch.')
    with zipfile.ZipFile(args.data) as archive:
        crc = {Path(v.filename).stem:f'{v.CRC:08x}' for v in archive.infolist()}
    with np.load(args.data, allow_pickle=False) as archive:
        actions, rewards = archive['actions'].astype(np.int32), archive['rewards']
        deaths, truncations = archive['dones'].astype(bool), archive['truncated'].astype(bool)
        meta_hash = hashlib.sha256(str(archive['meta']).encode()).hexdigest()
    source = manifest['split']['source']
    if (args.data.stat().st_size != source['size_bytes'] or crc != source['array_crc32'] or meta_hash != source['meta_sha256']):
        raise ValueError('Source/archive mismatch.')
    if actions.shape != (2000,250) or not np.isfinite(rewards).all():
        raise ValueError('Unexpected source labels.')
    boundary = deaths | truncations
    windows = post_windows(boundary)
    valid_count = int((windows[:,2]-1).sum())
    if valid_count != int((~boundary).sum()):
        raise ValueError('Post-state window coverage mismatch.')
    model = bc.train.load_model(args.model)
    if bc.train.load_meta(args.model)['split'] != manifest['split']:
        raise ValueError('Model/cache provenance mismatch.')
    with np.load(cache/'statistics.npz', allow_pickle=False) as stats:
        np.testing.assert_array_equal(np.asarray(model.tok.mean[...]),stats['mean'])
        np.testing.assert_array_equal(np.asarray(model.tok.std[...]),stats['std'])
    protected = {str(p):bc.file_hash(p) for p in (args.model,args.bc_policy,args.previous_reward)}
    model_before, inherited_before = bc.state_hash(model), bc.state_hash(model.wm.reward)
    head = PostRewardHead(model.wm.reward)
    assert bc.state_hash(head) == inherited_before
    warmup = min(100,max(1,args.steps//10))
    schedule = optax.warmup_cosine_decay_schedule(0.,args.lr,warmup,args.steps,end_value=args.lr*.1)
    optimizer = nnx.Optimizer(head,optax.chain(optax.clip_by_global_norm(1.),optax.adamw(schedule,weight_decay=0.)),wrt=nnx.Param)
    raw_host = np.load(cache/'train.npy',mmap_mode='r',allow_pickle=False)
    if raw_host.shape != (2001,250,4,4,32) or raw_host.dtype != np.float32:
        raise ValueError('Cache layout mismatch.')
    raw, a_gpu, r_gpu = jax.device_put(np.asarray(raw_host)),jnp.asarray(actions),jnp.asarray(rewards)
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'source').mkdir()
    for name in ('finetune_reward_post.py','train_reward_twohot.py','train_bc_frozen.py','train.py','original_ft_tokenizer.py','kernels.py'):
        shutil.copyfile(source_file(name),args.out/'source'/name)
    plan = dict(kind='post_reward_twohot_ft_v1',backbone_sha256=protected[str(args.model)],model=str(args.model),
        protected_files=protected,architecture='Exact copy of inherited Linear256,256 -> GELU -> Linear256,255',
        initialization='Inherited reward weights; fresh head-only AdamW state',head_initial_sha256=inherited_before,
        loss='Unweighted twohot symlog CE, same255 bins and[-20,20]',signal=.9,delta=0.,
        total_steps=args.steps,batch_windows=args.batch,peak_lr=args.lr,warmup_steps=warmup,seed=args.seed,
        train_streams=250,holdout_streams=0,source_targets=int(actions.size),valid_targets=valid_count,
        excluded_death=int(deaths.sum()),excluded_truncation=int(truncations.sum()),
        excluded_nonzero_rewards=int(np.count_nonzero(rewards[boundary])),
        excluded_reward_sum=float(rewards[boundary].sum(dtype=np.float64)),
        exclusion_reason='Missing post-transition RGB at packed death/truncation; never train on replacement reset frame',
        sampling='Episode-bounded32-frame windows, one context frame overlap, each available transition once/epoch',
        updates=dict(reward_copy=True,tokenizer=False,dynamics=False,original_reward=False,BC=False),
        selection='Final fixed step, not selected by real evaluation',
        source_sha256={p.name:bc.file_hash(p) for p in (args.out/'source').iterdir()})
    (args.out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    np.save(args.out/'windows.npy',windows)
    bc.train.save_model_checkpoint(head,args.out/'initial-reward.npz',dict(plan,completed_steps=0))
    ids = np.random.default_rng(20261209).choice(len(windows),min(256,len(windows)),replace=False)
    np.save(args.out/'diagnostic-window-ids.npy',ids)
    diagnostics=[]

    def monitor(step):
        values,_=diagnose(model,head,raw,a_gpu,r_gpu,windows[ids],args.batch,seed=817)
        values['step']=step;diagnostics.append(values)
        (args.out/'train-diagnostics.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
        print(f'[post train diagnostic] {step}: CE={values["finetuned"]["ce"]:.5f}; inherited={values["inherited"]["ce"]:.5f}',flush=True)

    monitor(0)
    rng=np.random.default_rng(args.seed);order=rng.permutation(len(windows));cursor=seen=0
    fit_started=time.perf_counter()
    with (args.out/'components.csv').open('x',newline='') as handle,bc.train.TrainingTrace(
            args.out/'traces/reward_post.csv',args.steps,log_every=100,plot_every=1000) as trace:
        writer=csv.writer(handle);writer.writerow(['step','ce','mae','grad_norm','lr','valid_targets'])
        for i in range(args.steps):
            if cursor==len(order):order,cursor=rng.permutation(len(windows)),0
            ids_batch=order[cursor:cursor+args.batch];cursor+=len(ids_batch)
            block=jnp.asarray(np.pad(windows[ids_batch],((0,args.batch-len(ids_batch)),(0,0))))
            z,incoming,target,valid=post_batch(raw,a_gpu,r_gpu,model.tok.mean[...],model.tok.std[...],block,jnp.arange(args.batch)<len(ids_batch))
            h=bc.frozen_features(model.wm,z,incoming,jax.random.fold_in(jax.random.key(args.seed),i))
            values=np.asarray(r.update(head,optimizer,h,incoming,target,valid),np.float64)
            if not np.isfinite(values).all():raise FloatingPointError('Nonfinite post reward update.')
            count=int(valid.sum());seen+=count
            writer.writerow([i+1,*values.tolist(),float(schedule(i)),count]);trace.record(values[0])
            if (i+1)%100==0:handle.flush()
            if (i+1)%2000==0 or i+1==args.steps:
                bc.train.save_model_checkpoint(head,args.out/f'checkpoints/reward-step{i+1:05d}.npz',dict(plan,completed_steps=i+1),optimizer_state=optimizer)
                monitor(i+1)
    fit_s=time.perf_counter()-fit_started
    bc.train.save_model_checkpoint(head,args.out/'reward.npz',dict(plan,completed_steps=args.steps),optimizer_state=optimizer)
    full,predictions=diagnose(model,head,raw,a_gpu,r_gpu,windows,args.batch)
    np.savez_compressed(args.out/'full-train-predictions.npz',**predictions)
    restored,_=load_post_head(args.out/'reward.npz',model,protected[str(args.model)])
    np.testing.assert_array_equal(np.asarray(r.read(head,h,incoming)),np.asarray(r.read(restored,h,incoming)))
    assert model_before==bc.state_hash(model) and inherited_before==bc.state_hash(model.wm.reward)
    assert inherited_before!=bc.state_hash(head) and int(optimizer.step[...])==args.steps
    assert all(bc.file_hash(p)==digest for p,digest in protected.items())
    assert full['finetuned']['n']==valid_count
    result=dict(status='complete',optimizer_updates=args.steps,seen_targets=seen,fit_s=fit_s,total_s=time.perf_counter()-started,
        full_train=full,frozen_before=model_before,frozen_after=bc.state_hash(model),
        inherited_head_unchanged=True,copy_initialized_exactly=True,copy_changed=True,roundtrip_exact=True,
        reward_sha256=bc.file_hash(args.out/'reward.npz'))
    (args.out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,default=Path('runs/original-ft-full-seed0/model.npz'))
    p.add_argument('--bc-policy',type=Path,default=Path('runs/bc-frozen-original-ft-full-seed0-10000/policy.npz'))
    p.add_argument('--previous-reward',type=Path,default=Path('runs/reward-twohot-full-seed0/reward.npz'))
    p.add_argument('--data',type=Path,default=Path('data/train.npz'))
    p.add_argument('--out',type=Path,default=Path('runs/reward-post-ft-full-seed0'))
    p.add_argument('--steps',type=int,default=10000);p.add_argument('--batch',type=int,default=64)
    p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--seed',type=int,default=0)
    run(p.parse_args())
