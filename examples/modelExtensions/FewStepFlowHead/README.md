# Few-step / one-step flow-matching action head

Opt-in options for `FlowmatchingActionHead`
(`starVLA/model/modules/action_model/GR00T_ActionHeader.py`) that let a policy
generate an action chunk with **1, 2 or 4** denoising evaluations instead of
4–10. The head is shared by the `QwenGR00T`, `QwenDual`, `CosmosGR00T`,
`LangForce`, `WanGR00T` and `CosmoPredict2GR00T` frameworks.

**All options are off by default.** With the default config the loss and
`predict_action` are bit-identical to the previous implementation, and existing
checkpoints load unchanged.

## Options

| Field (`framework.action_model.*`) | Default | Effect |
|---|---|---|
| `time_sampler` | `"beta"` | Training-time distribution. `"beta"` keeps `Beta(noise_beta_alpha, noise_beta_beta)`; `"noise_shift"` samples `t = u / (1 + (alpha - 1)(1 - u))`, `u ~ U[0,1]`, biasing training toward the noise end (`t = 0` in this head). |
| `noise_shift_alpha` | `4.0` | Shift strength for `"noise_shift"` (`>= 1`; `1` = uniform). |
| `self_distill_weight` | `0.0` | SnapFlow shortcut loss weight `lambda`. `0` disables self-distillation entirely (no new parameters are created). |
| `self_distill_fm_prob` | `0.5` | Probability `alpha` that a sample trains the ordinary flow-matching branch (destination = source time); otherwise it trains the shortcut branch (destination = clean end). |
| `self_distill_target_clip` | `20.0` | Absolute clip on the two-step Euler shortcut target. |
| `num_inference_timesteps` | framework default | Euler steps at inference. `1` works with or without distillation; with `self_distill_weight > 0` the single step uses the shortcut (destination-time) mode, while multi-step inference keeps the local flow-matching mode. |

## Method mapping

- **Noise-shifted time sampling** — *Let It Be Simple: One-Step Action
  Generation for Vision-Language-Action Models*
  ([arXiv:2606.05737](https://arxiv.org/abs/2606.05737)), Table 1: biasing only
  the training timestep distribution toward the noise endpoint (paper default
  `alpha = 4`) yields strong one-step policies without changing the objective.
  In this head `noisy = (1 - t) * noise + t * actions`, so `t = 0` is pure
  noise and the shift moves mass toward `0`.

- **Self-distillation** — *SnapFlow: One-Step Action Generation for
  Flow-Matching VLAs via Progressive Self-Distillation*
  ([arXiv:2604.05656](https://arxiv.org/abs/2604.05656)), Eqs. 9–12: each
  sample is either an ordinary flow-matching sample (weight 1) or a shortcut
  sample (weight `lambda`) whose target is the model's own two-step Euler
  endpoint under stop-gradient, `clip((v1 + v2) / 2, -20, 20)`. A single
  **zero-initialised** linear projection of the destination time (same
  sinusoidal basis as the source time) is added to the DiT time conditioning,
  so one network serves both objectives and the pretrained predictor is
  preserved exactly at initialisation. No teacher copy, EMA or critic.
  The paper's time convention (`t = 1` noise) is mirrored here (`t = 0` noise);
  the destination "clean end" is `t = 1` in this head.

## Training

Prepare the LIBERO LeRobot data as in
[`examples/simBenchmarks/LIBERO/README.md`](../../simBenchmarks/LIBERO/README.md),
then train with the example config (QwenGR00T + Qwen3.5-0.8B, one policy for
all four suites):

```bash
accelerate launch \
  --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes 1 \
  starVLA/training/train_starvla.py \
  --config_yaml examples/modelExtensions/FewStepFlowHead/starvla_few_step_libero.yaml \
  --run_root_dir ./playground/Checkpoints \
  --run_id few_step_libero
```

Ablations: set `self_distill_weight: 0.0` for noise-shift-only training, and
additionally `time_sampler: beta` for the unmodified baseline.

## Evaluation

Start the policy server as usual; the number of denoising steps can be
overridden per run without editing the checkpoint config:

```bash
python deployment/model_server/server_policy.py \
  --ckpt_path /path/to/checkpoints/steps_XXXXX_pytorch_model.pt \
  --use_bf16 --port 6694 \
  --config_override framework.action_model.num_inference_timesteps=1
```

Then run `examples/simBenchmarks/LIBERO/eval_files/eval_libero.sh` against it.

## Checkpoint compatibility

- Old checkpoints + old configs: no new parameters exist, loading is unchanged.
- Old checkpoints + self-distillation enabled (e.g. via `--config_override`
  for fine-tuning): the missing `dest_time_proj` entries are filled with their
  zero initialisation, so `strict=True` loading succeeds and the model starts
  out exactly equivalent to the pretrained predictor.

## Tests

```bash
pytest tests/test_flow_head_few_step.py -q
```