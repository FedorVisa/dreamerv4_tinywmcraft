# Architecture and training boundaries

## Pixels and the selected tokenizer

[train.Tokenizer](../train.py) takes uint8 RGB frames of shape 63 × 63 × 3. It splits the image into 9 × 9 tiles of 7 × 7 pixels, projects 147 inputs through widths 64 and 128, and mixes tiles with six transformer blocks. A stride-two convolution and four residual blocks produce 4 × 4 tokens with 32 channels each. The RGB decoder mirrors this layout.

[train_tokenizer_hud.py](../train_tokenizer_hud.py) initializes a fresh tokenizer with seed 0. The assignment's `joint_aux` run uses the original clean, masked and noisy RGB reconstruction objective plus 0.001 times a 16-slot categorical cross-entropy on the clean subset. The auxiliary head, initialized with seed 1, reads 512 latent features through RMSNorm and a 256-unit hidden layer. Classes are exact training RGB patches. The head is discarded for inference.

[decoder_probe.py](../decoder_probe.py) starts from that tokenizer and updates only `dec`, `tile` and `bias` on the bottom 14 rows. The [assembled tokenizer](../original_ft_tokenizer.py) retains the joint encoder and original map decoder for rows 0–48. The fine-tuned decoder supplies rows 49–62. Both share one 32-channel transform. Raw caches precede normalization. The final model fits population statistics over 8,004,000 positions per channel on all 250 streams.

## Dynamics and reward

[WorldModel](../train.py) projects 16 tokens per frame to width 256. Six blocks with eight heads mix spatial information and attend causally across a 32-frame window. Inputs include spatial and temporal positions, the incoming action embedding (17 actions), a noise-level embedding and a step-size signal. Flow matching predicts clean latents. A shortcut objective periodically compares one step with two half steps. Generation uses eight Euler steps. [kernels.py](../kernels.py) contains the GPU kernels.

The frame summary is the mean over the 16 normalized token features. The inherited reward MLP maps 256 → 256 → 255 logits over symlog bins from −20 to 20. Decoding applies symexp to the expected bin value. The done MLP takes the summary and the chosen action embedding, 512 → 256 → 1.

`incoming_labels` moves outgoing dataset labels into incoming slots. In `wm_loss`, the validity product masks the new frame at a packed boundary and subsequent frames in the window. There are 688 nonzero reward labels on boundary transitions in the source archive. The mask omits those reward targets. The preceding feature can still train done, with truncations excluded. The frozen backbone retains this limitation. [Separate reward probes](experiments.md) evaluate other readouts.

## Behavior cloning

[train_bc_frozen.py](../train_bc_frozen.py) shuffles 16,325 non-overlapping episode-bounded windows per epoch. Raw latents are normalized once. At frame t the model receives the previous action, with NOOP at resets. The outgoing action at t is the target. Causal features use signal 0.9 and delta 0. The only trainable module is `PolicyHead`, RMSNorm → Linear(256, 256) → GELU → Linear(256, 17). The loss is categorical negative log-likelihood over valid positions. BC10000 is the last scheduled update.

## Imagination

[train_imagination.py](../train_imagination.py) loads BC10000 twice into independent actor and prior modules. `context_index` includes each offline outgoing endpoint once with up to 32 history frames. Sampling with replacement shares a context length within each batch while preserving uniform endpoint marginals. The [sampling variants](../improvements_train.py) change this distribution or add value-only updates.

1. Sample an action at temperature 1 from the actor. Sample done from the inherited pre-transition hazard.
2. Generate the next latent with [evaluate_reward_long.imagine](../evaluate_reward_long.py). Decode reward on the next summary, including the terminal transition. Later padding contributes zero.
3. `ValueHead` uses RMSNorm, a 256-unit GELU layer and 255 initially zero output logits. It learns two-hot targets by cross-entropy. The implementation uses next-state indexing, with continuation c equal to zero on termination.

```text
G_H = V(s_H)
G_t = r_t + γ c_t [(1 − λ) V(s_{t+1}) + λ G_{t+1}]
A_t = G_t − V(s_t)
L_actor = 0.5 mean_{A<0}(log π) − 0.5 mean_{A≥0}(log π)
          + 0.3 mean_active KL(π || π_BC)
```

Only active transitions enter either group. An empty group contributes zero. The [H16 protocol](../configs/imagination/h16-1000.json) sets γ = 0.997, λ = 0.95, batch 16 and horizon 16. Adam learning rates are 3e-5 for the actor and 3e-4 for value, with global gradient norm clipping at 1. Both gradients use the same pre-update rollout. Features, prior probabilities, targets and advantages are detached. Explicit optimization barriers preserve BF16 layer boundaries.

The adaptation uses TinyWMCraft summaries in place of dedicated agent tokens, a one-step BC prior, sampled termination and a short imagination horizon. The tokenizer, dynamics, normalization, reward, done and prior stay frozen. Native evaluation encodes real observations and uses each policy's own action history.

### Connection to DreamerV4

[Section 3.3, equations 10–11](https://arxiv.org/pdf/2509.24527v1#page=7) motivates the frozen prior, one continuation per sampled context, two-hot critic and sign-balanced PMPO with KL from actor to prior. Equation 10 in v1 prints the current value in the mixture. Here reward is indexed by the outgoing action, so the one-step target at λ = 0 uses the **next** value, as tested in [the numerical contracts](../test_imagination.py). The shared frame summary and one-step predictors reuse the existing backbone without adding agent tokens or joint multi-step fine-tuning. The 16-step rollout bounds generation cost. The critic supplies a tail estimate and sampled termination excludes later rewards. These choices do not establish that the tail estimate is accurate.
