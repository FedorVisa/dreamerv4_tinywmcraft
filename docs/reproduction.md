# Reproduction guide

Use the repository root as the working directory. Scripts use relative paths and some copy their own sources to record provenance. Keep the root modules together. Use a fresh working copy for a new run because several stages refuse to overwrite earlier outputs. Keep assertions enabled.

## Environment

The recorded machine ran Linux under WSL on a GeForce RTX 5070 with 12 GB VRAM. The [environment snapshot](../checks/wsl-requirements.freeze.txt) lists Python packages including the JAX 0.10.1 CUDA 13 plugin, CUDA runtime 13.5.37, Flax 0.12.7, Optax 0.2.8 and NumPy 2.5.5. Python was 3.12.3. [pyproject.toml](../pyproject.toml) targets Python 3.12 or later and selects CUDA 13 to match this run. Minimum hardware and support for other Python versions, native Windows or CPU training have not been established.

```bash
uv sync --python 3.12 --extra cuda --extra dataset --extra diagnostics
source .venv/bin/activate
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
export MPLBACKEND=Agg
```

The dataset extra provides Hugging Face Hub. The diagnostics extra adds pandas and SciPy. Tracking is optional and disabled in the main workflow. The BC video recorder additionally requires an FFmpeg executable with libx264. No tracking credentials are required.

## CPU checks

From the unmodified repository root, check script dependencies, documentation links, CLI option names, reference files and the original H16 source fingerprints. Use Python 3.12 with NumPy for all three checks. For an isolated CPU environment use `uv venv --python 3.12`, `source .venv/bin/activate` and `uv pip install numpy==2.5.5`.

```bash
python check_repository.py
python check_results.py --bootstrap
python check_prefixes.py
```

Omit `--bootstrap` for a faster pass. [Compact prefixes](../checks/forecast-prefixes.npz) preserve each model draw's accumulated reward, termination indicator and soft risk at each horizon for both modes, plus the paired native returns. [The checker](../check_prefixes.py) compares them with the forecast and gap tables. Its export option requires the original raw waves, verifies their hashes and refuses to replace the file. The raw waves, offline dataset, optimizer histories and latent caches are outside the archive. Use the GPU route to regenerate trajectories. A new run can have different hashes and timing.

## Choose a starting point

| Starting point | First step | What remains |
|---|---|---|
| Saved tables only | `python check_results.py` | CPU checks with NumPy, no weights or dataset |
| Final evaluation | `python checkpoints.py --group final --restore` | Follow the [README](../README.md) starting at final_protocol.py |
| Original pilot weights | `python checkpoints.py --group pilots --restore` | Native paired evaluation directly, or provide `data/eval.npz` for the WM benchmark |
| Original Series 1 weights | `python checkpoints.py --group series --restore` | Regenerate native waves and analysis before Series 2 as in [experiments](experiments.md) |
| Original world model | `python checkpoints.py --group world --restore` | Supply training data, run `python rebuild_cache.py`, then train BC and RL |
| Original world model and BC | `python checkpoints.py --group bc --restore` | Supply training data, rebuild the cache, then train RL |
| Fresh training | Prepare data below | Run the selected stages in order |

The [bundle](checkpoints.md) is local only. Do not mix restored pilot output directories with new pilot training. `rebuild_cache.py` uses a temporary in-memory copy of the saved tokenizer with identity normalization. It checks the raw cache hash and model moments before publishing the reconstructed cache. A precision mismatch stops this shortcut. Use fresh training if the cache cannot be reproduced.

## Data

Download the two arrays from [tinywmcraft-v3](https://huggingface.co/datasets/maharishiva/tinywmcraft-v3) and materialize the fixed development samples.

```bash
python prepare_data.py --download --monitors
```

With archives already present, `python prepare_data.py` checks sizes and member CRCs, training metadata SHA-256 and the evaluation archive SHA-256 against [dataset fingerprints](../configs/dataset.json). Add `--monitors` to extract the saved [clip and time indices](../configs/tokenizer/monitor.json) and verify their RGB hashes. Only these monitoring samples and the assembly audit read evaluation pixels during preparation. No evaluation frame enters the fitting loss.

- `data/train.npz` contains uint8 `frames[2001,250,63,63,3]`, actions, rewards, dones, truncated and starts of shape [2000,250], and scalar JSON metadata. The packed streams include resets. The original source world seeds are unavailable.
- `data/eval.npz` supplies 2,048 play, 1,752 logic, 512 memory and 256 long clips, plus probe templates and labels. It was reused during development.
- [data-split-v1.json](../splits/data-split-v1.json) records the seed-0 PCG64 split by packed stream. The original 225/25 recipe is available in `train.py`. Its split is also used to build the two raw caches. The selected encoder and HUD decoder saw all 250 streams. The final dynamics and BC runs have zero validation streams. Historical relative filenames embedded in metadata are identifiers. The loaders use the paths passed to the scripts.

## Selected training path

```bash
python train_tokenizer_hud.py --steps 9000 --batch 256 --weight 0.001
python decoder_probe.py --steps 9000 --batch 256 --seed 19 --lr 0.0003
python prepare_original_ft.py --batch 256
python train_original_ft_full.py
```

The joint run initializes a fresh TinyWMCraft tokenizer. The older 225-stream baseline was checked for immutability in historical scripts and supplied no weights. The package skips that check, the detached control, the shared HUD branch and historical gallery generation. [Original HUD](../configs/tokenizer/hud.json) and [decoder](../configs/tokenizer/decoder.json) records include those controls for provenance. No downloaded author checkpoint initializes this pipeline.

Assembly writes `runs/original-ft-seed0/tokenizer.npz` and [raw split caches](../configs/tokenizer/cache.json). The 225-stream fitted tokenizer is a separate artifact. `train_original_ft_full.py` restores the original column order, fits [full250 statistics](../configs/world_model/cache.json), and trains fresh dynamics for 19,000 updates with batch 64, seed 0 and peak LR 9e-4. The resulting `runs/original-ft-full-seed0/` contains `model.npz` and `latent-cache/{train.npy,statistics.npz,manifest.json}`. All downstream training uses this directory.

```bash
python train_bc_frozen.py --steps 10000 --batch 64 --seed 0 --lr 0.0003 --out runs/bc-frozen-original-ft-full-seed0-10000
python train_imagination.py --stage pilot --steps 1000 --horizon 16 --batch 16 --actor-lr 3e-5 --value-lr 3e-4 --gamma 0.997 --lam 0.95 --seed 20261208 --out runs/imagination-h16-1000-seed20261208
```

`--stage pilot` is required for the native paired evaluator. The script default is a separate smoke run. PMPO α and KL β are constants in `actor_loss`. [BC training diagnostics](../results/behavior_cloning/bc10000/full-train-metrics.json) cover 500,000 targets with NLL 1.7284 and accuracy 43.19% on training data.

## Evaluation

```bash
python eval.py --model runs/original-ft-full-seed0/model.npz --every 1 --out runs/wm-evaluation/ledger.jsonl --gif
python evaluate_imagination.py --rl runs/imagination-h16-1000-seed20261208/policy.npz --name H16-1000 --worlds 20 --repeats 3 --seed-start 920000 --out runs/imagination-h16-1000-real-seed920000
```

The [unchanged evaluator](../eval.py) appends a row to the ledger. The [recorded row](../results/world_model/ledger.jsonl) covers 4,568 clips, with `eligible=false`. Its 720.8 seconds of checkpoint training time exceeded the 600-second contest budget and excluded tokenizer and decoder training. The native evaluator writes plans, episode summaries and traces separately. See [experiments](experiments.md) for Random, reward controls, horizon comparisons and all three series.

### From a new training run to evaluation

The H16 pilot supplies the context index and plan. Its actor is separate from the five Series 1 A heads. After the pilot, run the Series 1 commands in [experiments](experiments.md) through `improvements_train.py` once. The full script also trains the other diagnostic arms. New training produces new metadata and hashes even when the recipe is identical. Never replace the registered digests to accommodate new files.

```bash
python stage_retrained.py
cd runs/retrained-evaluation
python final_protocol.py
python final_evaluate.py
python final_forecast.py
python final_verify.py
python final_statistics.py
python check_forecasts.py
python final_videos.py
```

If following the README, staging has already run. Start at the `cd` line. The [staging helper](../stage_retrained.py) creates an evaluation-only tree with the new Series 1 protocol and 12 runtime files. It refuses to overwrite an existing tree. Outputs are local to that tree. Read `results/final/summary.json`, `intervals.csv` and `forecast.csv` there. The same 1,000 worlds now constitute a reproduction. The evaluator's fixed history string refers to the original registration only. The reference training curves, diagnostic exports and time summaries belong to the archived fits, so this route ends before the reference table and plot scripts.

## Compute and validation limits

| Recorded operation | Wall time | Scope |
|---|---:|---|
| Full250 dynamics | 683.4 s | 721.5 s including preparation, excluding prior tokenizer work |
| Full WM benchmark | 101.7 s | One model and one evaluation pass |
| BC10000 | 255.5 s | Fit only |
| H16-1000 | 191.9 s | Fit only |
| Series 1 | about 111.5 min | Training blocks, native evaluation with replay and model probe |
| Series 2 | about 118 min | Process logs including probes, retries and validation before table generation |

The dynamics process recorded 3,690,335,488 bytes of peak live JAX allocations and 6,574,571,520 bytes of peak JAX pool memory. The pool includes reserved space. See the [allocation log](../results/world_model/memory-report.json), [training trace](../results/world_model/world_model.csv) and [loss curve](../figures/world_model.png).

These measurements have different boundaries. They do not establish end-to-end GPU hours. Training loads roughly 6 GB of unpacked RGB into host RAM. The full raw latent payload is 1,024,512,000 bytes. Reserve additional space for split copies, optimizer checkpoints and generated traces.

## Frozen evaluation on 1,000 worlds

Use the [README sequence](../README.md) with the [final bundle](checkpoints.md) in a separate working copy. The tested WSL setup used Python 3.12.3, the CUDA 13 JAX stack in pyproject.toml and an RTX 5070. The video tool accepts Linux binaries or FFmpeg and ffprobe on the Windows PATH through WSL. The packaged GPU inference, forecasts, action replay and video export ran successfully. Training, cache reconstruction and the entire development workflow have not been rerun in this copy.

1. [Registration](../final_protocol.py) snapshots the [settings](../configs/evaluation/final.json), model digests, evaluator sources and world list. [Original protocol](../results/final/protocol.json) · [SHA-256](../results/final/protocol.sha256). Registration validates the existing digest when resumed. Keep the environment and files unchanged. Never combine waves from two protocols.
2. [Native evaluation](../final_evaluate.py) writes 25 atomic NPZ waves per policy. Rerun the same stage after an interruption. Completed waves are checked and skipped. A failed integrity check requires investigating the file. The raw run directory is ignored by Git.
3. [Forecasting](../final_forecast.py) reads reset pixels for the first 200 worlds. Each mode writes 20 batches per policy. Rerun the same command to resume. [Verification](../final_verify.py) compares stage hashes, validates traces, runs independent step_env replay, and prepares frames for [video export](../final_videos.py).
4. [Statistics](../final_statistics.py) exports episode rows, distributions, intervals, forecasts and cumulative returns. [Tables](../final_tables.py) combine archived logs and evaluation summaries. [Figures](../final_figures.py) consumes these CSVs. Restoring weights from scratch and importing all inference modules was tested with only the final bundle and its sidecar. BF16 behavior can vary across hardware and libraries.

For optional smoke checks, pass `--smoke` to final_evaluate.py, final_forecast.py, final_verify.py, final_statistics.py and final_videos.py in that order. This uses worlds 958000–958039 and the first ten of them for forecasting. Run `python test_final.py` after the smoke forecasts. Smoke outputs remain in `runs/part4-smoke/`.

### Data contracts

Native traces are time-major. Each row has up to 32 real frames with the incoming action, starting at NOOP. Reset uses PRNGKey(world). Environment step t, indexed from zero, folds t+1 into that key. Actor and feature noise come from a separate base key folded with world and t, split into feature and action keys. Uniform categorical logits give Random probability 1/17 per action. No score, inventory, value estimate or reward readout conditions any action.

`active` includes the first done step. Later rewards are zero. `packed` stores the 22 post-step achievement bits, `first` is one-based with −1 for absence. Inventory, sleep changes, health, energy and model hazard are diagnostics. Native reward equals new achievements plus 0.1 times the health change. The health term telescopes over a complete episode. Removing wake_up subtracts the single recorded bonus. Conditional pickaxe times in [distribution.csv](../results/final/distribution.csv) use successes only. Cumulative means keep every world after terminal.

Forecast arrays have shape [128, 10, 4]. Within each fixed batch, the initial key folds the first world into the forecast key. Draws and rows use distinct samples from the batched JAX distributions. The two modes share random numbers. Closed-loop action sampling sees only generated context after reset. Open-loop uses recorded outgoing actions followed by NOOP. Both compute hazard before the transition and reward from the next feature, including the sampled terminal transition. Open-loop reward additionally stops at the actual terminal. Continuous draws keep evolving separately for soft survival. Model termination frequency counts any sampled hit by H on the continuous path, including any NOOP tail in open loop. Soft risk is one minus the product of per-step survival probabilities.

Each forecast point compares the draw mean with one real return through exactly H. For A997, errors and correlations use the 5 × 200 paired seed/world observations. Environment and action randomness contribute to MAE and correlation. [Independent forecast checks](../check_forecasts.py) reconstruct each return from raw rewards and first-hit indices before averaging. The forecast gap is the predicted A997 minus BC difference less its observed counterpart. [Forecast table](../results/final/forecast.csv) · [Gaps](../results/final/gaps.csv)

### Uncertainty and cost

The primary contrast is full native mean return of A997 minus BC. Independently resample five training seeds and 1,000 worlds with replacement, using the same world indices everywhere. BC and Random are each sampled once per world. Compute each seed's score as exp(mean(log(1 + 100p))) − 1 over the 22 success probabilities, then average the five scores. Repeat 50,000 times and take percentiles 2.5 and 97.5. Forecast intervals resample 200 worlds. Secondary estimates have nominal intervals with no multiplicity correction. A zero bootstrap interval for an unobserved event is degenerate. For zero worlds with any success among the fixed heads, the one-sided 95% binomial upper bound under independent worlds is 1 − 0.05^(1/1000) ≈ 0.299%. This does not cover retraining on different backbones.

[Compute summary](../results/compute_summary.csv) · [Timing extracts and source hashes](../results/compute_sources.json). Selected training stages sum to 2,519.23 s for the shared pipeline and five PMPO fits. Other listed research stages sum to 22,213.54 s. The selected PMPO blocks have been removed from the other Series 1 blocks. Native and forecast stages took 871.28 and 683.53 s including loading and JIT. Their times exclude separate replay, analysis and rendering. The historical table above has broader Series 2 coverage including retries. Do not add these two breakdowns. Process-level peak live allocations exclude the reserved pool and driver. Blank fields denote unavailable or inapplicable measurements. Separate JIT times and GPU utilization were not measured.
