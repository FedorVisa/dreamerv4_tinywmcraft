from experiments.signal.signal_diagnostics_common import *
from experiments.signal.signal_diagnostics_metrics import tests
from experiments.signal import signal_diagnostics_sleep as sl
tests();sl.tests()
inputs=read(R/'inputs.json')
assert inputs['weights']==weights()
h=read(R/'smoke.json'); sh=read(R/'sleep-smoke.json')
plan=dict(**inputs,smoke=h,sleep_smoke=sh,training_seeds=SEEDS,worlds=WORLDS,
 checkpoints=ARMS+['BC'],aliases='bare letters denote 1000 actor steps, others explicit. policy/value from same training step.',
 hypotheses=['action pair concordance above 0.5 and improvement from averaging; primary H16 BC',
 'SLEEP transfer raises B wake and return, lowers C wake and return',
 'bootstrap reduces value bias vs own WM; evaluate independently vs native',
 'A1500 minus A1000 H64 predicted change exceeds native change'],
 starts='BC-0 saved traces. PCG64(92173) permute 300 worlds, one random uniform pre-action step per world, first 256. Extra <=64 worlds at highest pick stage, stone first, and <=64 eligible awake steps (energy<9) distinct; report separately. Cache last min(t+1,32) native frames, incoming actions including reset NOOP. Never feed native info to actor.',
 replay='reset PRNGKey(world), fold_in(world,t+1); all 300 BC trajectories vs saved. Two replay passes for context checksums.',
 actions=dict(policies=['BC','C seed 6121201'],N=[256,256],extra='BC only',draws=8,top=4,H=[4,8,16,32,64],
  intervention='force each top4 from single initial context and feature. Then own policy. Shared draws across alternatives, independent random streams ENV vs WM. BC open loop replay native actions within real survival, no extrapolation after real death.',
  advantage='self-normalized selected action mass for subset MC. PMPO lambda .95 with C own V on C rollouts, primary H16, others sensitivity. Single = average of metrics across individual forecasts vs 8-draw ENV.',
  metrics='pairwise and sign agreement, Pearson, within-state Spearman, top1, regret naive and two-way split-half ENV oracle evaluated out of fold minus WM-selected held-out return, Q bias, pair MAE, stage/action type and eligible energy stratification',
  ties='1e-6 absolute; any tie 0.5 for pairs/sign, top1 uniform among tied maxima in both; report strict results, near-tie 0.05, states with any distinct Q'),
 sleep=dict(arms=sl.TAGS,worlds=300,seeds=SEEDS,actor_key=ACTOR_KEY,protocol='fresh full paired 4-arm episodes using original batch 30 and keys. Shared h, replace SLEEP odds only. attack from native update_mobs before intrinsic. 3 independent checks per policy and seed.',
  metrics='return, score by seed, 22 achievements, return minus wake, entry, duration, energies, attacks, death, repeat, survival, resources'),
 value=dict(N=192,draws=4,arms=ARMS,seeds=SEEDS,H=[16,32,64,128],targets=['truncated','same-critic bootstrap on survival'],
  terminal='first 16 of 192, seed 6121201 all except A500; extend both domains to death or 2048. Report censoring separately.',
  metrics='V vs WM, V vs ENV, WM vs ENV, means, bias, MAE, RMSE, EV, Pearson, quartiles, paired MC SD and noise-adjusted MSE, by progression'),
 exploitation=dict(N=192,draws=4,H=[8,16,32,64],arms=['BC']+ARMS,seeds=SEEDS,
  metrics='paired predicted and actual deltas, difference-in-differences, KL, entropy, SLEEP, repeat placement attempts and reward >0.5, terminal, KL vs error'),
 random='batch32, 4 or 8 starts repeated 8 or 4 times. initial key 631000+batch (actions), 632000+batch (value). rollout seed 701000 or 702000 + batch + 500*wm. fold_in by block start, split into 16 then 5. Identical keys across checkpoints.',
 gamma=.997,terminal='include reward at first done, mask subsequent steps, no terminal bootstrap; no auto reset. Sample WM done pre-action, reward post. Undiscounted secondary.',
 inference='paired percentile 95%, >=3000 draws, cluster world and cross training seed (same resampling for contrasts, BC reused); retain MC draws in cluster. Pointwise exploratory outside primary. Conditional metrics undefined if no denominator; report counts. Missing files abort; resume from saved blocks.',
 budget='2-3h soft. 0.97 s per 1024 paired steps. ~3.54M paired value+1.31M paired action steps, 0.52M open loop, terminal subset, ~1500s sleep plus compilation and analysis. No training.',
 source={p.name:sha(p) for p in Path(__file__).parent.glob('signal_diagnostics_*.py')})
p=R/'protocol.json'
assert not p.exists()
dump(p,plan)
print(sha(p))
