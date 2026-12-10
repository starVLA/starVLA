# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License.
"""Tests for the few-step / one-step options of FlowmatchingActionHead.

Covers:
  - default config is bit-identical to the original (pre-change) code path
  - the noise-shifted time sampler (arXiv:2606.05737)
  - SnapFlow self-distillation (arXiv:2604.05656): zero-init destination
    projection, two-step Euler shortcut target, mixed loss, backward pass
  - old-style state dicts load into the new head under strict=True
"""

import copy
import types
import unittest

import torch

from starVLA.model.modules.action_model.GR00T_ActionHeader import FlowmatchingActionHead


def make_config(**action_model_overrides):
    action_model = dict(
        action_model_type="DiT-B",
        diffusion_model_cfg={
            "cross_attention_dim": 12,
            "num_layers": 2,
            "output_dim": 8,
            "dropout": 0.0,
            "final_dropout": False,
            "positional_embeddings": None,
        },
        action_dim=3,
        state_dim=2,
        action_horizon=4,
        hidden_size=16,
        add_pos_embed=True,
        max_seq_len=16,
        num_target_vision_tokens=2,
        noise_beta_alpha=1.5,
        noise_beta_beta=1.0,
        noise_s=0.999,
        num_timestep_buckets=1000,
        num_inference_timesteps=4,
    )
    action_model.update(action_model_overrides)
    return types.SimpleNamespace(framework=types.SimpleNamespace(action_model=types.SimpleNamespace(**action_model)))


def make_head(seed=0, **overrides):
    torch.manual_seed(seed)
    return FlowmatchingActionHead(make_config(**overrides))


def make_inputs(head, batch_size=3, seed=123):
    gen = torch.Generator().manual_seed(seed)
    vl_embs = torch.randn(batch_size, 5, 12, generator=gen)
    actions = torch.randn(batch_size, head.action_horizon, head.action_dim, generator=gen)
    state = torch.randn(batch_size, 1, 2, generator=gen)
    mask = torch.ones(batch_size, 5, dtype=torch.bool)
    return vl_embs, actions, state, mask


# ---------------------------------------------------------------------------
# Reference implementation: the original head's forward / predict_action,
# rebuilt here verbatim on top of the (identical) submodules so the default
# path can be compared bit-for-bit.
# ---------------------------------------------------------------------------
def reference_sample_time(head, batch_size, device, dtype):
    sample = head.beta_dist.sample([batch_size]).to(device, dtype=dtype).clamp(max=head.config.noise_s)
    return (head.config.noise_s - sample) / head.config.noise_s


def reference_embed_and_run(head, actions, timesteps_tensor, vl_embs, state_features, encoder_attention_mask):
    action_features = head.action_encoder(actions, timesteps_tensor)
    if head.config.add_pos_embed:
        pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=actions.device)
        pos_embs = head.position_embedding(pos_ids).unsqueeze(0)
        action_features = action_features + pos_embs
    future_tokens = head.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
    sa_embs = (
        torch.cat((state_features, future_tokens, action_features), dim=1)
        if state_features is not None
        else torch.cat((future_tokens, action_features), dim=1)
    )
    model_output = head.model(
        hidden_states=sa_embs,
        encoder_hidden_states=vl_embs,
        encoder_attention_mask=encoder_attention_mask,
        timestep=timesteps_tensor,
    )
    pred = head.action_decoder(model_output)
    return pred[:, -actions.shape[1] :]


def reference_loss(head, vl_embs, actions, state, encoder_attention_mask):
    noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
    t = reference_sample_time(head, actions.shape[0], device=actions.device, dtype=actions.dtype)
    t = t[:, None, None]
    noisy_trajectory = (1 - t) * noise + t * actions
    velocity = actions - noise
    t_discretized = (t[:, 0, 0] * head.num_timestep_buckets).long()
    state_features = head.state_encoder(state) if state is not None else None
    pred_actions = reference_embed_and_run(
        head, noisy_trajectory, t_discretized, vl_embs, state_features, encoder_attention_mask
    )
    return ((pred_actions - velocity) ** 2).mean()


@torch.no_grad()
def reference_predict_action(head, vl_embs, state, encoder_attention_mask):
    batch_size = vl_embs.shape[0]
    device = vl_embs.device
    actions = torch.randn(size=(batch_size, head.action_horizon, head.action_dim), dtype=vl_embs.dtype, device=device)
    num_steps = head.num_inference_timesteps
    dt = 1.0 / num_steps
    state_features = head.state_encoder(state) if state is not None else None
    for t in range(num_steps):
        t_cont = t / float(num_steps)
        t_discretized = int(t_cont * head.num_timestep_buckets)
        timesteps_tensor = torch.full(size=(batch_size,), fill_value=t_discretized, device=device)
        pred_velocity = reference_embed_and_run(
            head, actions, timesteps_tensor, vl_embs, state_features, encoder_attention_mask
        )
        actions = actions + dt * pred_velocity
    return actions


class DefaultPathBitIdenticalTest(unittest.TestCase):
    def test_default_loss_bit_identical(self):
        head = make_head()
        vl_embs, actions, state, mask = make_inputs(head)
        for state_arg in (state, None):
            torch.manual_seed(7)
            loss_new = head(vl_embs, actions, state_arg, encoder_attention_mask=mask)
            torch.manual_seed(7)
            loss_ref = reference_loss(head, vl_embs, actions, state_arg, mask)
            self.assertTrue(torch.equal(loss_new, loss_ref), f"{loss_new.item()} vs {loss_ref.item()}")

    def test_default_predict_bit_identical_1_2_4_10_steps(self):
        for num_steps in (1, 2, 4, 10):
            head = make_head(num_inference_timesteps=num_steps)
            vl_embs, _, state, mask = make_inputs(head)
            torch.manual_seed(11)
            out_new = head.predict_action(vl_embs, state, encoder_attention_mask=mask)
            torch.manual_seed(11)
            out_ref = reference_predict_action(head, vl_embs, state, mask)
            self.assertEqual(out_new.shape, (vl_embs.shape[0], head.action_horizon, head.action_dim))
            self.assertTrue(torch.isfinite(out_new).all())
            self.assertTrue(torch.equal(out_new, out_ref), f"mismatch at num_steps={num_steps}")

    def test_default_state_dict_has_no_new_keys(self):
        head = make_head()
        self.assertFalse(any("dest_time_proj" in k for k in head.state_dict()))


class NoiseShiftSamplerTest(unittest.TestCase):
    def test_range_and_mean_shift_toward_noise_end(self):
        head = make_head(time_sampler="noise_shift", noise_shift_alpha=4.0)
        torch.manual_seed(3)
        t = head.sample_time(20000, device="cpu", dtype=torch.float32)
        self.assertTrue(((t >= 0) & (t < 1)).all())
        # t=0 is pure noise in this head; alpha=4 has analytic mean ~0.283.
        self.assertLess(t.mean().item(), 0.32)
        self.assertGreater(t.mean().item(), 0.24)
        head_beta = make_head()
        torch.manual_seed(3)
        t_beta = head_beta.sample_time(20000, device="cpu", dtype=torch.float32)
        self.assertLess(t.mean().item(), t_beta.mean().item())

    def test_alpha_one_reproduces_uniform(self):
        head = make_head(time_sampler="noise_shift", noise_shift_alpha=1.0)
        torch.manual_seed(5)
        t = head.sample_time(1000, device="cpu", dtype=torch.float32)
        torch.manual_seed(5)
        u = torch.rand(1000)
        self.assertTrue(torch.equal(t, u))

    def test_invalid_options_rejected(self):
        with self.assertRaises(ValueError):
            make_head(time_sampler="bogus")
        with self.assertRaises(ValueError):
            make_head(time_sampler="noise_shift", noise_shift_alpha=0.5)


class SelfDistillTest(unittest.TestCase):
    def test_zero_init_and_output_equals_plain_head(self):
        plain = make_head(seed=0)
        distill = make_head(seed=0, self_distill_weight=0.1)
        self.assertTrue(torch.all(distill.dest_time_proj.weight == 0))
        self.assertTrue(torch.all(distill.dest_time_proj.bias == 0))
        # Old-style weights load strictly; new params stay zero.
        distill.load_state_dict(plain.state_dict(), strict=True)
        self.assertTrue(torch.all(distill.dest_time_proj.weight == 0))

        vl_embs, _, state, mask = make_inputs(plain)
        for num_steps in (1, 4):
            plain.num_inference_timesteps = num_steps
            distill.num_inference_timesteps = num_steps
            torch.manual_seed(19)
            out_plain = plain.predict_action(vl_embs, state, encoder_attention_mask=mask)
            torch.manual_seed(19)
            out_distill = distill.predict_action(vl_embs, state, encoder_attention_mask=mask)
            self.assertTrue(torch.equal(out_plain, out_distill), f"mismatch at num_steps={num_steps}")

    def test_shortcut_target_equals_manual_two_step_euler(self):
        head = make_head(seed=0, self_distill_weight=0.1)
        # Non-zero destination projection so the test exercises the conditioning path.
        torch.manual_seed(1)
        torch.nn.init.normal_(head.dest_time_proj.weight, std=0.02)
        torch.nn.init.normal_(head.dest_time_proj.bias, std=0.02)
        vl_embs, actions, state, mask = make_inputs(head)

        torch.manual_seed(2)
        noise = torch.randn(actions.shape)
        t = torch.rand(actions.shape[0]) * 0.9
        t_b = t[:, None, None]
        noisy = (1 - t_b) * noise + t_b * actions
        t_disc = (t * head.num_timestep_buckets).long()
        state_features = head.state_encoder(state)

        target = head._shortcut_target(noisy, t_b, t_disc, vl_embs, state_features, mask)
        self.assertFalse(target.requires_grad)

        def manual_velocity(x, disc):
            basis = head.model.timestep_encoder.time_proj(disc).to(dtype=head.dest_time_proj.weight.dtype)
            extra_temb = head.dest_time_proj(basis)
            action_features = head.action_encoder(x, disc)
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long)
            action_features = action_features + head.position_embedding(pos_ids).unsqueeze(0)
            future_tokens = head.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
            sa_embs = torch.cat((state_features, future_tokens, action_features), dim=1)
            out = head.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embs,
                encoder_attention_mask=mask,
                timestep=disc,
                extra_temb=extra_temb,
            )
            return head.action_decoder(out)[:, -actions.shape[1] :]

        with torch.no_grad():
            v1 = manual_velocity(noisy, t_disc)
            half = (1.0 - t_b) / 2.0
            x_mid = noisy + half * v1
            t_mid_disc = ((t + half[:, 0, 0]) * head.num_timestep_buckets).long()
            v2 = manual_velocity(x_mid, t_mid_disc)
            expected = ((v1 + v2) / 2.0).clamp(-20.0, 20.0)
            # Eq. 11 equivalence: (x_end - x_t) / (1 - t) == (v1 + v2) / 2
            # (this head integrates toward t=1, the mirror of the paper's t=0).
            # Checked in float64 to avoid float32 cancellation in x_end - x_t.
            half_d = half.double()
            x_end_d = noisy.double() + half_d * v1.double() + half_d * v2.double()
            endpoint_form = ((x_end_d - noisy.double()) / (1.0 - t_b.double())).clamp(-20.0, 20.0)
        self.assertTrue(torch.equal(target, expected))
        self.assertTrue(torch.allclose(target.double(), endpoint_form, atol=1e-6))

    def test_fm_prob_one_reproduces_plain_loss_at_init(self):
        plain = make_head(seed=0)
        distill = make_head(seed=0, self_distill_weight=0.1, self_distill_fm_prob=1.0)
        distill.load_state_dict(plain.state_dict(), strict=True)
        vl_embs, actions, state, mask = make_inputs(plain)
        torch.manual_seed(23)
        loss_plain = plain(vl_embs, actions, state, encoder_attention_mask=mask)
        torch.manual_seed(23)
        loss_distill = distill(vl_embs, actions, state, encoder_attention_mask=mask)
        self.assertTrue(torch.equal(loss_plain, loss_distill))

    def test_mixed_loss_finite_and_branches_differ(self):
        head = make_head(seed=0, self_distill_weight=0.1)
        vl_embs, actions, state, mask = make_inputs(head)
        torch.manual_seed(29)
        loss_mixed = head(vl_embs, actions, state, encoder_attention_mask=mask)
        self.assertTrue(torch.isfinite(loss_mixed))
        head_fm_only = copy.deepcopy(head)
        head_fm_only.self_distill_fm_prob = 1.0
        torch.manual_seed(29)
        loss_fm = head_fm_only(vl_embs, actions, state, encoder_attention_mask=mask)
        self.assertFalse(torch.equal(loss_mixed, loss_fm))


class TrainingStepTest(unittest.TestCase):
    def test_forward_backward_each_option(self):
        variants = [
            {},
            {"time_sampler": "noise_shift", "noise_shift_alpha": 4.0},
            {"self_distill_weight": 0.1},
            {"time_sampler": "noise_shift", "noise_shift_alpha": 4.0, "self_distill_weight": 0.1},
        ]
        for overrides in variants:
            head = make_head(seed=0, **overrides)
            vl_embs, actions, state, mask = make_inputs(head)
            torch.manual_seed(31)
            loss = head(vl_embs, actions, state, encoder_attention_mask=mask)
            loss.backward()
            grads = [p.grad for p in head.parameters() if p.requires_grad]
            self.assertTrue(any(g is not None for g in grads), overrides)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads if g is not None), overrides)
            if head.self_distill_weight > 0:
                self.assertIsNotNone(head.dest_time_proj.weight.grad)
                self.assertTrue(torch.isfinite(head.dest_time_proj.weight.grad).all())


class OldCheckpointCompatTest(unittest.TestCase):
    def test_old_state_dict_loads_strictly_with_distill_enabled(self):
        old_head = make_head(seed=0)
        old_sd = old_head.state_dict()
        new_head = make_head(seed=1, self_distill_weight=0.1, time_sampler="noise_shift")
        missing, unexpected = new_head.load_state_dict(old_sd, strict=True)
        self.assertEqual(len(missing), 0)
        self.assertEqual(len(unexpected), 0)
        self.assertTrue(torch.all(new_head.dest_time_proj.weight == 0))
        self.assertTrue(torch.all(new_head.dest_time_proj.bias == 0))
        # Shared weights actually loaded.
        self.assertTrue(torch.equal(new_head.action_decoder.layer1.weight, old_head.action_decoder.layer1.weight))

    def test_new_state_dict_roundtrip(self):
        head = make_head(seed=0, self_distill_weight=0.1)
        torch.nn.init.normal_(head.dest_time_proj.weight, std=0.02)
        other = make_head(seed=1, self_distill_weight=0.1)
        other.load_state_dict(head.state_dict(), strict=True)
        self.assertTrue(torch.equal(other.dest_time_proj.weight, head.dest_time_proj.weight))


if __name__ == "__main__":
    unittest.main()
