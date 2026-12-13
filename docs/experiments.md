# Diagnostic experiments

All comparisons below are development experiments. The frozen backbone and BC are shared. The five training seeds vary the imagination stage only. None of the archived seed sets should be reused as fresh test worlds. The recorded JSON plans describe the original runs. The entry points use CLI arguments and named constants, with new outputs under `runs/`.

## Saved-data checks

```bash
python check_results.py
python check_results.py --bootstrap
```

The first command recomputes pilot intervals, Series 1 returns, scores, achievement rates and paired effects, plus Series 2 ranking, sign and sleep estimates. The second additionally runs the original 50,000-draw crossed bootstrap. Both read compact exports without training or environment calls. The complete trajectory-level audits require regenerating the underlying waves.

## BC and reward controls

After the [main BC run](reproduction.md), train an independent 3,000-update head. With the full weight bundle, restore `all` and skip the first command. The ten worlds 910000–910009 are reused development examples. This older video recorder expects the standard Debian/Ubuntu DejaVu Sans Mono installation (package `fonts-dejavu-core`) and FFmpeg with libx264. The final video exporter has a font fallback.

```bash
python train_bc_frozen.py --steps 3000
python evaluate_bc_real.py --ffmpeg ffmpeg
```

[Native results](../results/behavior_cloning/native.json) include Random, BC3000 and BC10000. [BC curves](../figures/bc.png) and [full training metrics](../results/behavior_cloning/bc10000/full-train-metrics.json) measure offline action prediction.

For the optional reward controls, keep the full raw cache, training data and newly generated native traces. The separate action-conditioned readout and fine-tuned copy of the post-state reward head are evaluated alongside the inherited head. The main actor always uses the inherited head.

```bash
python replay_bc_observations.py
python train_reward_twohot.py
python evaluate_reward_long.py
python finetune_reward_post.py
python evaluate_reward_post.py
python prepare_reward_control_probes.py
python evaluate_reward_control_probes.py
python summarize_reward_control_probes.py
python reward_choice_value.py
```

[Long predictions](../results/reward/twohot/summary.json) · [Post-state comparison](../results/reward/post/summary.json) · [Branch ranking and death windows](../results/reward/control/summary.json) · [Choice value](../results/reward/control/choice-value.json) · [Diagnostics](../figures/reward-control.png). Four anchors per world give 40 paired BC/random choices at H8, H16 and H32. Cluster resampling keeps starts from a world together.

## Horizon and budget

Use [H16-1000](reproduction.md) and its paired evaluation first. These extra trainings start independently from BC10000 with the same seed 20261208. After restoring `pilots` skip both training commands. The last probe requires the newly trained pilot's sampled context IDs and latent cache.

```bash
python train_imagination.py --stage pilot --steps 500 --horizon 16 --out runs/imagination-h16-pilot-seed20261208
python train_imagination.py --stage pilot --steps 1000 --horizon 8 --out runs/imagination-h8-1000-seed20261208
python evaluate_imagination.py
python evaluate_imagination.py --rl runs/imagination-h8-1000-seed20261208/policy.npz --name H8-1000 --out runs/imagination-h8-1000-real-seed920000
python evaluate_imagination.py --rl runs/imagination-h16-1000-seed20261208/checkpoints/policy-step00500.npz --checkpoint-step 500 --name H16-rerun500 --out runs/imagination-h16-rerun500-real-seed920000
python probe_imagination.py --batches 4 --horizon 16 --policies configs/evaluation/probe-policies.json --out runs/horizon-probe
```

H8-1000 and H16-500 each schedule 128,000 transitions, with different counts of updates and context starts. H16-1000 schedules 256,000. The original pilot and the [rerun at 500](../results/ablations/horizon/checkpoint500-comparison.json) have different weights. The [pilot training curves](../figures/h16-500.png) and [horizon figure](../figures/horizon.png) show the two scopes. The [historical comparison](../results/ablations/horizon/result.json) uses the pilot's BC return 3.9033. The [H16-1000 paired run](../results/imagination/h16-1000/native.json) uses its own BC mean 3.9450. Pair by world and repeat, keeping all three repeats together across 10,000 resamples of the 20 worlds 920000–920019. Intervals are descriptive and unadjusted. The [model probe](../results/ablations/horizon/fixed-model-probe.json) evaluates short continuations from offline contexts. Its scale differs from full native episodes.

## Series 1 · Sampling and critic warmup

[Training protocol](../configs/sampling/protocol.json) · [Native plan](../configs/sampling/native-plan-v2.json) · [All contrasts](../results/sampling/results.json) · [Episode rows](../results/sampling/episodes.csv)

| Arm | Start sampling | Critic-only updates | Actor updates |
|---|---|---:|---:|
| A | Uniform endpoints | 0 | 1,000 |
| B | Mixture | 0 | 1,000 |
| C | Uniform endpoints | 500 | 1,000 |
| D | Mixture | 500 | 1,000 |
| A1500 / B1500 | Continue A / B | 0 | 1,500 |

A Bernoulli draw per mixture batch selects either the uniform pool or endpoints without any pickaxe, with equal probability. [Inventory extraction](../prepare_data.py) uses eight exact training RGB slots and the evaluator's identical sprite templates. Only training data supplies the inventory labels. Each extracted array is checked against the historical sampling inputs. No goal-conditioned policy is involved.

Start from a newly trained H16-1000, its cache and data. Leave `IMPROVEMENTS_DIR` unset throughout both series. The preflight checks dataset alignment, path and weight hashes, the H16 protocol, context boundaries and sampled pixels. Historical controller comparisons and the prior workspace's seed scan remain in the [original audit](../configs/sampling/audit.json) only.

```bash
unset IMPROVEMENTS_DIR
python prepare_data.py --inventory
python improvements_audit.py
python improvements_train.py
python improvements_real.py
python improvements_probe.py
python improvements_stats.py
python improvements_behavior.py
python improvements_verify.py
python improvements_figures.py
```

Training seeds 6121201–6121205 are paired across arms. The working native evaluator uses 300 worlds 958000–958299, actor key 470512, batch 30 and one episode per policy and world. BC contributes 300 episodes once. The six RL evaluations contribute 9,000. Score is the geometric mean of one plus the 22 achievement percentages, minus one, averaged over training seeds. The bootstrap independently resamples seed and world indices using common draws across policies, with BC reused. Seven primary contrasts use Bonferroni-adjusted percentile intervals. Other contrasts are exploratory.

C minus A is +0.041 [−0.153, +0.235] at fixed actor updates. C minus A1500 is −0.061 [−0.234, +0.111] at fixed scheduled transitions. The data do not isolate an incremental benefit of critic warmup.

[Returns](../figures/sampling/returns.png) · [Actor and critic curves](../figures/sampling/training.png) · [Sampling and advantages](../figures/sampling/contexts-advantages.png) · [Critic probe](../figures/sampling/critic-mc.png) · [Achievements](../figures/sampling/achievements.png)

## Series 2 · Signal diagnostics

After a fresh Series 1 run, continue directly to the runner below. Alternatively, in a fresh copy with the release weights, regenerate only the native waves and summary first.

```bash
unset IMPROVEMENTS_DIR
python checkpoints.py --group series --restore
python improvements_real.py
python improvements_stats.py
```

This shortcut uses [compact BC rewards and value predictions](../results/sampling/probe-inputs.npz) for the prior-series audit only when the exact original protocol hash matches. The full route uses its own probe outputs. Use a fresh Series 2 output directory. The protocol is write-once. The runner logs each stage and passes through failures.

```bash
set -e
python signal_diagnostics_run.py common
python signal_diagnostics_run.py roll
python signal_diagnostics_run.py sleep smoke
python signal_diagnostics_run.py protocol
python signal_diagnostics_run.py contexts
python signal_diagnostics_run.py experiment actions
python signal_diagnostics_run.py sleep
python signal_diagnostics_run.py experiment policies
python signal_diagnostics_run.py experiment terminal
python signal_diagnostics_run.py extra
python signal_diagnostics_run.py stats
python signal_diagnostics_run.py explore
python signal_diagnostics_run.py verify
python signal_diagnostics_run.py figures
python signal_diagnostics_run.py tables
```

The [protocol](../configs/signal/protocol.json) reuses the same 300 worlds and five training seeds. No parameters change. Main estimates use paired percentile intervals from 5,000 resamples of worlds and, where applicable, training seeds. Action alternatives and Monte Carlo draws stay within their cluster. Blank CSV cells denote unavailable statistics. The historical protocol predates fixes to padding, masking and terminal-prefix checks. Some archived figures retain their original Russian labels. [Verification](../results/signal/verification.json) records the source snapshot used for the final analysis.

| Question | Design and outputs |
|---|---|
| Can the WM rank actions? | [256 primary starts](../configs/signal/contexts.json), four actions and eight draws each. BC also has 41 progression and 64 sleep starts. H16 BC pair agreement 56.45%, half credit for ties. [Ranking](../results/signal/ranking.csv) · [Figure](../figures/signal/01-ranking.png) |
| Does the PMPO sign agree? | C seed 6121201. At H16 the uncentered λ-advantage sign agrees with native subset-centered action values 51.56% of the time [48.93%, 54.30%]. [Raw and centered variants](../results/signal/signal.csv) · [Figure](../figures/signal/02-sign.png) |
| Does SLEEP explain changes? | 6,000 new paired episodes on reused worlds. Replace only SLEEP odds between B and C. [Episodes](../results/signal/sleep-episodes.csv) · [Estimates](../results/signal/sleep.csv) · [Figure](../figures/signal/06-sleep.png) |
| Is the critic calibrated? | 192 contexts, four draws and horizons up to 128. Compare truncated and bootstrapped targets. A separate [terminal subset](../results/signal/terminal.csv) uses 16 contexts and one seed. [Calibration](../figures/signal/08-calibration.png) |
| Does prediction error grow? | A1500 minus BC on discounted H64 continuations is +0.524 in imagination and +0.199 in the environment. This gap alone does not establish increasing exploitation. [Policy metrics](../results/signal/policies.csv) · [Figure](../figures/signal/11-gap.png) |

[Forced sleep](../results/signal/forced.csv) and [gap decomposition](../results/signal/partition.csv) are post hoc analyses. In terminal extensions, recompilation changed some action prefixes. See the [prefix audit](../results/signal/prefix.csv). Regenerated trajectories can change subgroup sizes. The scripts derive the last sleep block from the observed row count and expect 64 eligible extra starts.

## Series 3 · Discount, grouping and termination

[Protocol](../configs/series3/protocol.json) · [Group amendment](../configs/series3/group-amendment.json) · [Calibration](../configs/series3/calibrator.json) · [Verification](../results/series3/verification.json) · [Source and artifact digests](../results/series3/archive.json)

On 962000–962299 the common BC averaged 3.7933, A997 averaged 4.2030 and A1500 averaged 4.2537. Each trained method used five seeds. The 46 policies played 13,800 episodes. The original run checked 138 independent replays. G990 and G970 change the discount. K4 repeats four distinct contexts four times. LOO changes the actor advantage at the first action. CRN shares generation noise within groups. The synchronized control repeats the original recipe with the newer numerical execution. The four registered contrasts all include zero after Bonferroni adjustment. The held-out NLL criterion failed, so CAL997 did not proceed to a full training run.

[Summary](../results/series3/summary.csv) · [Per seed](../results/series3/by-seed.csv) · [Effects](../results/series3/effects.csv) · [Hazards](../results/series3/hazard.csv) · [Figures](../figures/series3/) · [Selected ablations](../results/final/ablations.csv)

For an independent development reproduction, complete the full training routes for Series 1 and 2 in a fresh copy first. This requires original data, raw cache, H16 context index, complete training histories and diagnostic arrays. The final-only bundle is for Part 4. The following order describes the archived branch with the calibration gate closed. Run stages from the root. The runner retains separate logs and exits on a failed stage. Generated protocols will reflect the sources and weights in that working copy.

```bash
python series3_run.py test
python series3_run.py audit
python series3_run.py common
python series3_run.py train discount
python series3_run.py group smoke
python series3_run.py group group
python series3_run.py calibration
python series3_run.py group crn
python series3_run.py real
python series3_run.py probe fixed variance paths
python series3_run.py diagnostics
python series3_run.py stats
python series3_run.py hazard
python series3_run.py verify
python series3_run.py paired
python series3_run.py figures
```

The code includes the shared initial value fix from the amendment. The archived full run discarded a partial 74-step attempt. Compact exports omit raw trajectories, optimizer snapshots, intermediate weights and the original report-specific scripts. The [checkpoint index](../configs/series3/checkpoints.json) contains the final 35 new actor/value pairs as metadata and hashes. The archived training controls A997 and A1500 came from Series 1. No diagnostic episode enters the [final evaluation](../results/final/main.csv).
