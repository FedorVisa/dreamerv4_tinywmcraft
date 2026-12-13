"""Matched post-state inherited versus head-only fine-tuned reward diagnostics."""
from dreamerv4.sources import source_file
import argparse
import json
import shutil
import time
from pathlib import Path
from dreamerv4.reward import finetune_reward_post as p
from dreamerv4.reward import evaluate_reward_long as previous

bc,r,np,jnp,jax,nnx=p.bc,p.r,p.np,p.jnp,p.jax,p.nnx


@nnx.jit
def state_values(model,head,state,key):
    z,incoming,n,_=state
    h=bc.frozen_features(model.wm,z,incoming,key)[:,n-1]
    fine,control=p.pair_logits(model,head,h,incoming[:,n-1])
    return r.decode(fine),r.decode(control)


def render(out,arrays,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    truth=arrays['true_reward'].cumsum(1)
    methods=('finetuned_real','inherited_real','finetuned_generated','inherited_generated')
    labels=('Fine-tuned / real post-states','Inherited / real post-states',
            'Fine-tuned / generated post-states','Inherited / generated post-states')
    fig,axes=plt.subplots(1,3,figsize=(18,5),layout='constrained')
    for method,label in zip(methods,labels,strict=True):
        value=arrays[method].cumsum(1)
        axes[0].plot(np.arange(1,129),np.abs(value-truth).mean(0),label=label)
        axes[1].plot(np.arange(1,129),(value-truth).mean(0),label=label)
        axes[2].scatter(truth[:,-1],value[:,-1],label=label,alpha=.7)
    axes[0].plot(np.arange(1,129),np.abs(truth).mean(0),'--',label='Zero baseline')
    axes[0].set(title='Cumulative return MAE',xlabel='Future steps',ylabel='Absolute error')
    axes[1].set(title='Cumulative return bias',xlabel='Future steps',ylabel='Predicted minus recorded')
    axes[1].axhline(0,color='gray',ls=':')
    limits=axes[2].get_xlim();axes[2].plot(limits,limits,':',color='gray')
    axes[2].set(title='128-step return',xlabel='Recorded',ylabel='Predicted')
    for ax in axes:
        ax.grid(alpha=.2);ax.legend(fontsize=7)
    for ax in axes[:2]:ax.axvline(64,color='gray',ls=':')
    fig.suptitle('Same post-state inputs: original control vs head-only fine-tuning;12 clips /4 development worlds')
    fig.savefig(out/'comparison.png',dpi=150);plt.close(fig)
    rows=''
    for horizon,values in summary['horizons'].items():
        for method,report in values['all'].items():
            rows+=f'<tr><td>{horizon}</td><td>{method}</td><td>{report["mae"]:.4f}</td><td>{report["bias"]:.4f}</td><td>{report["mean_predicted_return"]:.4f}</td></tr>'
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Post-state reward fine-tuning</title>'
        '<style>body{font:16px system-ui;max-width:1300px;margin:32px auto;padding:20px}img{width:100%}td,th{padding:9px;border-bottom:1px solid #bbb}table{border-collapse:collapse}</style>'
        '<h1>Post-state reward: frozen-backbone fine-tuning</h1><p>Both heads receive identical features after each transition. '
        'The original head is unchanged. Packed death/truncation targets were excluded from fine-tuning; real terminal targets are evaluated separately. '
        'Reused development episodes; no fitting on real evaluation data and no model selection from these scores.</p>'
        '<img src="comparison.png"><table><tr><th>Horizon</th><th>Method</th><th>Return MAE</th><th>Bias</th><th>Mean predicted return</th></tr>'
        +rows+'</table><p><a href="summary.json">Full metrics</a> · <a href="selection.json">Fixed cohort</a></p>')


def run(args):
    started=time.perf_counter()
    training=json.loads((args.reward.parent/'result.json').read_text())
    if training['status']!='complete':raise ValueError('Fine-tuning incomplete.')
    baseline_dir=Path('runs/reward-twohot-full-seed0/evaluation')
    selection=json.loads((baseline_dir/'selection.json').read_text())
    prior_plan=json.loads((baseline_dir/'plan.json').read_text())
    source_result=json.loads((args.source/'result.json').read_text())
    replay=json.loads((args.source/'rgb-replay/replay.json').read_text())
    if not replay['replay_rewards_dones_positions_health_achievements_exact']:raise ValueError('Replay not verified.')
    if bc.file_hash(args.source/'rgb-replay/frames.npy')!=replay['frames_sha256']:raise ValueError('Replay RGB changed.')
    model_hash,reward_hash=bc.file_hash(args.model),bc.file_hash(args.reward)
    if model_hash!=prior_plan['model_sha256']:raise ValueError('Different world model.')
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    (args.out/'source').mkdir()
    for name in ('evaluate_reward_post.py','finetune_reward_post.py','evaluate_reward_long.py','train_reward_twohot.py','train_bc_frozen.py'):
        shutil.copyfile(source_file(name),args.out/'source'/name)
    plan=dict(model_sha256=model_hash,reward_sha256=reward_hash,cohort='Exact previous12 clips /4 worlds',
        source=str(args.source),horizons=[64,128],context=8,window=32,optimizer_updates=0,
        comparison='Both heads read identical post-state features; no pre-action readout in this experiment',
        source_sha256={v.name:bc.file_hash(v) for v in (args.out/'source').iterdir()})
    (args.out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    model=bc.train.load_model(args.model)
    head,_=p.load_post_head(args.reward,model,model_hash)
    before=[bc.state_hash(model),bc.state_hash(head)]
    frames=np.load(args.source/'rgb-replay/frames.npy',mmap_mode='r',allow_pickle=False)
    latent=previous.encode_replay(model,frames)
    with np.load(args.source/'transitions.npz',allow_pickle=False) as archive:traces={k:archive[k] for k in archive.files}
    episodes=source_result['episodes']
    windows=p.real_windows([e['length'] for e in episodes])
    external,external_arrays=p.diagnose(model,head,jnp.asarray(latent),jnp.asarray(traces['actions']),
        jnp.asarray(traces['rewards']),windows,seed=719,normalized=True)
    coord=external_arrays['coordinates'];terminal=traces['done'][coord[:,0],coord[:,1]]
    for method,key in (('finetuned','prediction'),('inherited','baseline')):
        external[method]['terminal']=r.metrics(external_arrays['target'][terminal],external_arrays[key][terminal])
        external[method]['nonterminal']=r.metrics(external_arrays['target'][~terminal],external_arrays[key][~terminal])
    np.savez_compressed(args.out/'real-episode-predictions.npz',**external_arrays,terminal=terminal)
    indices=np.asarray([s['episode'] for s in selection])
    real_z=np.swapaxes(latent[:136,indices],0,1)
    incoming=np.concatenate((np.zeros((1,len(indices)),np.int32),traces['actions'][:135,indices]),0).T
    action=traces['actions'][7:135,indices].T
    targets=traces['rewards'][7:135,indices].T
    with np.load(baseline_dir/'long-predictions.npz',allow_pickle=False) as prior:
        np.testing.assert_array_equal(action,prior['actions']);np.testing.assert_array_equal(targets,prior['true_reward'])
        prior_real,prior_generated=prior['old_real'],prior['old_generated']
    z=jnp.zeros((len(indices),32,4,4,32)).at[:,:8].set(jnp.asarray(real_z[:,:8]))
    a=jnp.zeros((len(indices),32),jnp.int32).at[:,:8].set(jnp.asarray(incoming[:,:8]))
    teacher=generated=(z,a,jnp.int32(8),jnp.int32(8))
    collected={k:[] for k in ('finetuned_real','inherited_real','finetuned_generated','inherited_generated','latent_mse')}
    for i in range(128):
        act=jnp.asarray(action[:,i])
        teacher=previous.append_real(teacher,jnp.asarray(real_z[:,8+i]),act)
        generated,gen_z=previous.imagine(model,generated,act,jax.random.fold_in(jax.random.key(827),i))
        key=jax.random.fold_in(jax.random.fold_in(jax.random.key(318),i),1)
        real_values=state_values(model,head,teacher,key)
        gen_values=state_values(model,head,generated,key)
        for name,value in zip(('finetuned_real','inherited_real','finetuned_generated','inherited_generated'),
                              (*real_values,*gen_values),strict=True):collected[name].append(np.asarray(value))
        collected['latent_mse'].append(np.asarray(jnp.square(gen_z-real_z[:,8+i]).mean((1,2,3))))
        if (i+1)%32==0:print(f'[post reward eval] {i+1}/128',flush=True)
    arrays={k:np.stack(v,1) for k,v in collected.items()}
    arrays.update(true_reward=targets,actions=action)
    assert all(np.isfinite(v).all() for v in arrays.values())
    np.savez_compressed(args.out/'long-predictions.npz',**arrays)
    summary=dict(status='complete',optimizer_updates=0,external_real_steps=external,horizons={},
        prior_control_max_absolute_difference=dict(real=float(np.abs(arrays['inherited_real']-prior_real).max()),
                                                    generated=float(np.abs(arrays['inherited_generated']-prior_generated).max())),
        limitations=['Reused development evaluation;12 clips /4 shared worlds; long cohort excludes early deaths',
                     'Terminal post-state targets unavailable in packed train but available in real replay',
                     'Same128-step rollout supplies64-step prefix; not independent samples'])
    policies=json.loads((args.source/'plan.json').read_text())['policies']
    groups={'all':np.ones(len(selection),bool)}
    groups.update({name:np.asarray([s['policy']==name for s in selection]) for name in policies})
    for horizon in (64,128):
        truth=targets[:,:horizon].sum(1,dtype=np.float64)
        predictions={name:arrays[name][:,:horizon].sum(1,dtype=np.float64) for name in collected if name!='latent_mse'}
        predictions['zero']=np.zeros_like(truth)
        summary['horizons'][str(horizon)]={group:{name:previous.return_metrics(truth[mask],values[mask])
            for name,values in predictions.items()} for group,mask in groups.items()}
    after=[bc.state_hash(model),bc.state_hash(head)]
    assert before==after and bc.file_hash(args.model)==model_hash and bc.file_hash(args.reward)==reward_hash
    summary.update(state_hash_before=before,state_hash_after=after,elapsed_s=time.perf_counter()-started)
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    render(args.out,arrays,summary)
    print(json.dumps({h:summary['horizons'][h]['all'] for h in ('64','128')},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,default=Path('runs/original-ft-full-seed0/model.npz'))
    parser.add_argument('--reward',type=Path,default=Path('runs/reward-post-ft-full-seed0/reward.npz'))
    parser.add_argument('--source',type=Path,default=Path('runs/bc-real-diagnostic-seeds910000'))
    parser.add_argument('--out',type=Path,default=Path('runs/reward-post-ft-full-seed0/evaluation'))
    run(parser.parse_args())
