# Copyright 2025-26 NVIDIA Corp. and affiliates. All rights reserved.
# Modified by [Jiajun Fu / Tsinghua University] in [2026].
# Modification: [extend the shared GR00T head with configurable capabilities].
# Modified by [Junqiu YU/ Fudan University] in [2025].
# Modification: [rm and add some connect adapter to match with starVLA, e.g., "rm "].
# Action repeat is inspired by CogACT


from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta
from transformers import PretrainedConfig
from transformers.feature_extraction_utils import BatchFeature

from starVLA.model.modules.action_model.flow_matching_head.action_encoder import (
    SinusoidalPositionalEncoding,
    swish,
)
from starVLA.model.modules.action_model.flow_matching_head.cross_attention_dit import (
    DiT,
    SelfAttentionTransformer,
)

# TODO try to meger DiT Modules with follow_match_head, they are just the same arch, but diff loss,
# use diffusers package will be simple


class CategorySpecificLinear(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim):
        super().__init__()
        self.num_categories = num_categories
        # For each category, we have separate weights and biases.
        self.W = nn.Parameter(0.02 * torch.randn(num_categories, input_dim, hidden_dim))
        self.b = nn.Parameter(torch.zeros(num_categories, hidden_dim))

    def forward(self, x, cat_ids):
        selected_W = self.W[cat_ids]
        selected_b = self.b[cat_ids]
        # import ipdb; ipdb.set_trace()
        return torch.bmm(x, selected_W) + selected_b.unsqueeze(1)


class CategorySpecificMLP(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.num_categories = num_categories
        self.layer1 = CategorySpecificLinear(num_categories, input_dim, hidden_dim)
        self.layer2 = CategorySpecificLinear(num_categories, hidden_dim, output_dim)

    def forward(self, x, cat_ids):
        hidden = F.relu(self.layer1(x, cat_ids))
        return self.layer2(hidden, cat_ids)


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.layer2(F.relu(self.layer1(x)))


class ActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.action_dim = action_dim
        self.layer1 = nn.Linear(action_dim, hidden_size)
        self.layer2 = nn.Linear(2 * hidden_size, hidden_size)
        self.layer3 = nn.Linear(hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps):
        """
        actions:   shape (B, T, action_dim)
        timesteps: shape (B,)  -- a single scalar per batch item
        returns:   shape (B, T, hidden_size)
        """
        B, T, _ = actions.shape

        # 1) Expand each batch's single scalar time 'tau' across all T steps
        #    so that shape => (B, T)
        #    e.g. if timesteps is (B,), replicate across T
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            # shape (B,) => (B,T)
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError("Expected `timesteps` to have shape (B,) so we can replicate across T.")

        # 2) Standard action MLP step for shape => (B, T, w)
        a_emb = self.layer1(actions)

        # 3) Get the sinusoidal encoding (B, T, w)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        # 4) Concat along last dim => (B, T, 2w), then layer2 => (B, T, w), swish
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.layer2(x))

        # 5) Finally W3 => (B, T, w)
        x = self.layer3(x)
        return x


class MultiEmbodimentActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size, num_embodiments):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_embodiments = num_embodiments

        # W1: R^{w x d}, W2: R^{w x 2w}, W3: R^{w x w}
        self.W1 = CategorySpecificLinear(num_embodiments, action_dim, hidden_size)  # (d -> w)
        self.W2 = CategorySpecificLinear(num_embodiments, 2 * hidden_size, hidden_size)  # (2w -> w)
        self.W3 = CategorySpecificLinear(num_embodiments, hidden_size, hidden_size)  # (w -> w)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps, cat_ids):
        """
        actions:   shape (B, T, action_dim)
        timesteps: shape (B,)  -- a single scalar per batch item
        cat_ids:   shape (B,)
        returns:   shape (B, T, hidden_size)
        """
        B, T, _ = actions.shape

        # 1) Expand each batch's single scalar time 'tau' across all T steps
        #    so that shape => (B, T)
        #    e.g. if timesteps is (B,), replicate across T
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            # shape (B,) => (B,T)
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError("Expected `timesteps` to have shape (B,) so we can replicate across T.")

        # 2) Standard action MLP step for shape => (B, T, w)
        a_emb = self.W1(actions, cat_ids)

        # 3) Get the sinusoidal encoding (B, T, w)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        # 4) Concat along last dim => (B, T, 2w), then W2 => (B, T, w), swish
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.W2(x, cat_ids))

        # 5) Finally W3 => (B, T, w)
        x = self.W3(x, cat_ids)
        return x


@dataclass
class FlowmatchingActionHeadConfig(PretrainedConfig):
    """NOTE: N1.5 uses XEmbFlowmatchingPolicyHeadConfig as action head"""

    add_pos_embed: bool = field(default=True, metadata={"help": "Whether to add positional embedding"})
    diffusion_model_cfg: dict = field(default=None, metadata={"help": "Diffusion model configuration."})
    input_embedding_dim: int = field(default=1536, metadata={"help": "Input embedding channel dimension."})

    hidden_size: int = field(default=1024, metadata={"help": "Input embedding dimension."})
    max_seq_len: int = field(default=1024, metadata={"help": "Maxium Sequence Length"})
    action_dim: int = field(default=None, metadata={"help": "Action dimension."})
    action_horizon: int = field(default=None, metadata={"help": "Action horizon."})
    noise_beta_alpha: float = field(default=1.5, metadata={"help": ""})
    noise_beta_beta: float = field(default=1.0, metadata={"help": ""})
    noise_s: float = field(default=0.999, metadata={"help": "Flow matching noise Beta distribution s."})
    time_sampler: str = field(
        default="beta",
        metadata={
            "help": (
                "Training-time distribution: 'beta' (default, Beta(noise_beta_alpha, noise_beta_beta)) "
                "or 'noise_shift' (t = u / (1 + (alpha - 1)(1 - u)), u ~ U[0,1], shifted toward the "
                "noise end t=0; arXiv:2606.05737)."
            )
        },
    )
    noise_shift_alpha: float = field(
        default=4.0, metadata={"help": "Shift strength for time_sampler='noise_shift' (>= 1; 1 = uniform)."}
    )
    self_distill_weight: float = field(
        default=0.0,
        metadata={
            "help": (
                "Loss weight lambda on SnapFlow shortcut samples (arXiv:2604.05656). "
                "0 (default) disables self-distillation and keeps the plain flow-matching head."
            )
        },
    )
    self_distill_fm_prob: float = field(
        default=0.5, metadata={"help": "Probability alpha that a sample uses the flow-matching branch (s=t)."}
    )
    self_distill_target_clip: float = field(
        default=20.0, metadata={"help": "Absolute clip applied to the two-step Euler shortcut target."}
    )
    num_timestep_buckets: int = field(default=1000, metadata={"help": "Number of timestep discretization buckets."})
    num_inference_timesteps: int = field(
        default=None,
        metadata={"help": "Number of inference steps for noise diffusion."},
    )
    max_num_embodiments: int = field(default=32, metadata={"help": "Number of embodiments."})
    tune_projector: bool = field(default=True, metadata={"help": "Whether to tune the projector."})
    tune_diffusion_model: bool = field(default=True, metadata={"help": "Whether to tune the diffusion model."})
    load_pretrained_det_decode_layer_path: str = field(
        default=None, metadata={"help": "Path to pretrained detection model."}
    )
    detection_coeff: float = field(default=1.0, metadata={"help": "Detection coefficient."})

    freeze_decode_layer: bool = field(default=False)
    expand_batch: int = field(default=None)
    use_multi_embodiment: bool = field(default=False)
    use_alternate_vl_dit: bool = field(default=False)
    attend_text_every_n_blocks: int = field(default=2)
    use_encoder_attention_mask: bool = field(default=True)
    use_vlln: bool = field(default=True)
    use_vl_layernorm: bool = field(default=False)
    use_vl_self_attention: bool = field(default=False)
    freeze_projector: bool = field(default=False)
    freeze_diffusion_model: bool = field(default=False)
    use_future_tokens: bool = field(default=True)
    state_history_length: int = field(default=1)
    state_dropout_prob: float = field(default=0.0)
    time_sampling: str = field(default="clipped_beta")
    tune_vlln: bool = field(default=True)

    vl_self_attention_cfg: dict = field(default=None)
    num_target_vision_tokens: int = field(default=32, metadata={"help": "Number of target vision tokens."})

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)


DiTConfig = {
    "DiT-B": {"input_embedding_dim": 768, "attention_head_dim": 64, "num_attention_heads": 12},
    "DiT-L": {"input_embedding_dim": 1536, "attention_head_dim": 48, "num_attention_heads": 32},
}


class FlowmatchingActionHead(nn.Module):
    def __init__(
        self,
        full_config,
    ):
        super().__init__()
        config = full_config.framework.action_model
        self.full_config = full_config

        # ------------------------------------------------------------------
        # DiT architecture selection
        #   action_model_type: "DiT-B" | "DiT-L"
        #     DiT-B → input_embedding_dim=768,  heads=12, head_dim=64
        #     DiT-L → input_embedding_dim=1536, heads=32, head_dim=48
        #   diffusion_model_cfg overrides/extends the base DiT shape.
        #   In particular, diffusion_model_cfg.cross_attention_dim MUST be
        #   set by the framework to match the VLM hidden size BEFORE calling
        #   get_action_model(), e.g.:
        #       cfg.framework.action_model.diffusion_model_cfg.cross_attention_dim
        #           = vlm.model.config.hidden_size
        # ------------------------------------------------------------------
        action_model_type = config.action_model_type
        action_model_cfg = DiTConfig[action_model_type]
        self.input_embedding_dim = action_model_cfg["input_embedding_dim"]

        diffusion_model_cfg = config.diffusion_model_cfg
        diffusion_model_cfg = {**action_model_cfg, **diffusion_model_cfg}
        for capability in ("use_alternate_vl_dit", "attend_text_every_n_blocks", "use_encoder_attention_mask"):
            if hasattr(config, capability):
                diffusion_model_cfg[capability] = getattr(config, capability)
        self.model = DiT(**diffusion_model_cfg)

        # ------------------------------------------------------------------
        # Action horizon (chunk length sent to the DiT)
        #   Single source of truth: `action_horizon` (e.g. 8).
        #   Legacy YAMLs that only provide `future_action_window_size` are
        #   normalised to `action_horizon` upstream by
        #   `share_tools.apply_config_compat`, so this code never touches
        #   the legacy alias.
        # ------------------------------------------------------------------
        self.action_horizon = int(config.action_horizon)

        # ------------------------------------------------------------------
        # Action / state dimensions
        #   action_dim: DoF of the robot action (e.g. 7 for 6-DoF + gripper)
        #   state_dim:  proprioception dimension; set to 0/None to disable
        #               the state_encoder branch entirely.
        # ------------------------------------------------------------------
        self.action_dim = config.action_dim

        # ------------------------------------------------------------------
        # Inference denoising steps
        #   num_inference_timesteps: Euler steps during predict_action().
        #   Typically 4-10; fewer = faster but less accurate.
        # ------------------------------------------------------------------
        self.num_inference_timesteps = config.num_inference_timesteps

        # ------------------------------------------------------------------
        # hidden_size: intermediate MLP width for state_encoder / action_decoder.
        #   Decoupled from input_embedding_dim so you can use a smaller hidden
        #   for the MLP without changing the DiT latent size.
        # ------------------------------------------------------------------
        self.hidden_size = config.hidden_size

        # Multiple state frames are flattened into one conditioning token before encoding.
        self.state_history_length = getattr(config, "state_history_length", 1)
        self.state_dropout_prob = getattr(config, "state_dropout_prob", 0.0)
        self.time_sampling = getattr(config, "time_sampling", "clipped_beta")
        if self.time_sampling not in ("clipped_beta", "scaled_beta"):
            raise ValueError(f"Unknown time sampling: {self.time_sampling}")
        # GR00T N1.7 uses embodiment-specific state/action encoders and action decoders.
        self.use_multi_embodiment = getattr(config, "use_multi_embodiment", False)
        mlp_class = CategorySpecificMLP if self.use_multi_embodiment else MLP
        mlp_kwargs = {"num_categories": config.max_num_embodiments} if self.use_multi_embodiment else {}
        action_encoder_class = MultiEmbodimentActionEncoder if self.use_multi_embodiment else ActionEncoder
        self.state_encoder = (
            mlp_class(
                input_dim=config.state_dim * self.state_history_length,
                hidden_dim=self.hidden_size,
                output_dim=self.input_embedding_dim,
                **mlp_kwargs,
            )
            if config.state_dim
            else None
        )

        self.action_encoder = action_encoder_class(
            action_dim=config.action_dim,
            hidden_size=self.input_embedding_dim,
            **({"num_embodiments": config.max_num_embodiments} if self.use_multi_embodiment else {}),
        )
        self.action_decoder = mlp_class(
            input_dim=self.model.config.output_dim,
            hidden_dim=self.hidden_size,
            output_dim=self.action_dim,
            **mlp_kwargs,
        )

        # GR00T N1.7 refines VLM features with LayerNorm and self-attention before DiT conditioning.
        self.vlln = (
            nn.LayerNorm(diffusion_model_cfg["cross_attention_dim"])
            if getattr(config, "use_vl_layernorm", False)
            else nn.Identity()
        )
        vl_self_attention_cfg = getattr(config, "vl_self_attention_cfg", None)
        if (
            getattr(config, "use_vl_self_attention", False)
            and vl_self_attention_cfg
            and vl_self_attention_cfg.get("num_layers", 0) > 0
        ):
            self.vl_self_attention = SelfAttentionTransformer(**vl_self_attention_cfg)
        else:
            self.vl_self_attention = nn.Identity()

        # ------------------------------------------------------------------
        # future_tokens: learnable query tokens prepended before the action
        #   sequence so the DiT has dedicated "planning" slots.
        #   num_target_vision_tokens controls how many such tokens are added.
        # ------------------------------------------------------------------
        num_target_vision_tokens = getattr(config, "num_target_vision_tokens", 32)
        self.future_tokens = None
        if getattr(config, "use_future_tokens", True):
            self.future_tokens = nn.Embedding(num_target_vision_tokens, self.input_embedding_dim)
            nn.init.normal_(self.future_tokens.weight, mean=0.0, std=0.02)

        # ------------------------------------------------------------------
        # Positional embedding over the action sequence
        #   add_pos_embed: whether to add sinusoidal-style learned PE
        #   max_seq_len:   max supported action sequence length
        # ------------------------------------------------------------------
        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        # ------------------------------------------------------------------
        # Flow-matching noise schedule (Beta distribution)
        #   noise_beta_alpha / noise_beta_beta: Beta(alpha, beta) shape params.
        #   noise_s: upper-clip of the sampled value so t ∈ [0, noise_s].
        #   num_timestep_buckets: discretise continuous t into N buckets for
        #     the timestep encoder inside DiT.
        # ------------------------------------------------------------------
        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)
        self.num_timestep_buckets = config.num_timestep_buckets
        self.config = config

        self.tune_projector = not getattr(config, "freeze_projector", False)
        self.tune_diffusion_model = not getattr(config, "freeze_diffusion_model", False)
        self.tune_vlln = getattr(config, "tune_vlln", True)
        if not self.tune_projector:
            if self.state_encoder is not None:
                self.state_encoder.requires_grad_(False)
            self.action_encoder.requires_grad_(False)
            self.action_decoder.requires_grad_(False)
            if self.future_tokens is not None:
                self.future_tokens.requires_grad_(False)
            if self.config.add_pos_embed:
                self.position_embedding.requires_grad_(False)
        if not self.tune_diffusion_model:
            self.model.requires_grad_(False)
        if not self.tune_vlln:
            self.vlln.requires_grad_(False)
            self.vl_self_attention.requires_grad_(False)

        # ------------------------------------------------------------------
        # Few-step / one-step options (opt-in; defaults reproduce the plain
        # flow-matching head exactly).
        #   time_sampler="noise_shift": bias training time toward the noise
        #     end t=0 (arXiv:2606.05737).
        #   self_distill_weight>0: SnapFlow self-distillation (arXiv:2604.05656)
        #     with a zero-initialised destination-time projection, so the
        #     pretrained predictor is unchanged at initialisation.
        # ------------------------------------------------------------------
        self.time_sampler = getattr(config, "time_sampler", "beta")
        if self.time_sampler not in ("beta", "noise_shift"):
            raise ValueError(f"time_sampler must be 'beta' or 'noise_shift', got {self.time_sampler!r}")
        self.noise_shift_alpha = float(getattr(config, "noise_shift_alpha", 4.0))
        if self.time_sampler == "noise_shift" and self.noise_shift_alpha < 1.0:
            raise ValueError(f"noise_shift_alpha must be >= 1, got {self.noise_shift_alpha}")
        self.self_distill_weight = float(getattr(config, "self_distill_weight", 0.0))
        self.self_distill_fm_prob = float(getattr(config, "self_distill_fm_prob", 0.5))
        self.self_distill_target_clip = float(getattr(config, "self_distill_target_clip", 20.0))
        if self.self_distill_weight > 0:
            self.dest_time_proj = nn.Linear(self.model.timestep_encoder.time_proj.num_channels, self.model.inner_dim)
            nn.init.zeros_(self.dest_time_proj.weight)
            nn.init.zeros_(self.dest_time_proj.bias)

    def sample_time(self, batch_size, device, dtype):
        if self.time_sampler == "noise_shift":
            # t=0 is pure noise in this head; the shift moves mass toward 0.
            u = torch.rand(batch_size, device=device, dtype=dtype)
            alpha = self.noise_shift_alpha
            return u / (1.0 + (alpha - 1.0) * (1.0 - u))
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        # GR00T N1.7 scales the inverted Beta sample; clipped_beta retains the original schedule.
        if self.time_sampling == "scaled_beta":
            return (1 - sample) * self.config.noise_s
        sample = sample.clamp(max=self.config.noise_s)
        return (self.config.noise_s - sample) / self.config.noise_s

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)

    def _predict_velocity(
        self,
        actions,
        t_discretized,
        vl_embs,
        state_features,
        encoder_attention_mask,
        dest_discretized=None,
        embodiment_id=None,
        image_mask=None,
    ):
        """One action-expert evaluation: embed (noised) actions at time t and decode a velocity.

        dest_discretized optionally conditions the network on a destination time
        (SnapFlow); None keeps the plain flow-matching path.
        """
        if self.use_multi_embodiment:
            action_features = self.action_encoder(actions, t_discretized, embodiment_id)
        else:
            action_features = self.action_encoder(actions, t_discretized)
        # Maybe add position embedding.
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=actions.device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        # state and action embedding along sequence dimension.
        future_tokens = (
            self.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
            if self.future_tokens is not None
            else action_features.new_empty((vl_embs.shape[0], 0, self.input_embedding_dim))
        )
        sa_embs = (
            torch.cat((state_features, future_tokens, action_features), dim=1)
            if state_features is not None
            else torch.cat((future_tokens, action_features), dim=1)
        )

        extra_temb = None
        if dest_discretized is not None:
            basis = self.model.timestep_encoder.time_proj(dest_discretized).to(dtype=self.dest_time_proj.weight.dtype)
            extra_temb = self.dest_time_proj(basis)

        model_output = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embs,
            encoder_attention_mask=encoder_attention_mask,
            timestep=t_discretized,
            extra_temb=extra_temb,
            image_mask=image_mask,
        )
        if self.use_multi_embodiment:
            pred = self.action_decoder(model_output, embodiment_id)
        else:
            pred = self.action_decoder(model_output)
        return pred[:, -actions.shape[1] :]

    def _shortcut_target(
        self,
        noisy_trajectory,
        t,
        t_discretized,
        vl_embs,
        state_features,
        encoder_attention_mask,
        embodiment_id=None,
        image_mask=None,
    ):
        """SnapFlow two-step Euler target (Eqs. 9-11), mapped to this head's time convention.

        The paper integrates from t=1 (noise) to s=0 (clean); here t=0 is noise
        and t=1 is clean, so the two half-steps advance by (1 - t) / 2 each and
        the shortcut target is the average of the two stop-gradient velocities.
        """
        with torch.no_grad():
            v1 = self._predict_velocity(
                noisy_trajectory,
                t_discretized,
                vl_embs,
                state_features,
                encoder_attention_mask,
                dest_discretized=t_discretized,
                embodiment_id=embodiment_id,
                image_mask=image_mask,
            )
            half = (1.0 - t) / 2.0
            x_mid = noisy_trajectory + half * v1
            t_mid_discretized = ((t[:, 0, 0] + half[:, 0, 0]) * self.num_timestep_buckets).long()
            v2 = self._predict_velocity(
                x_mid,
                t_mid_discretized,
                vl_embs,
                state_features,
                encoder_attention_mask,
                dest_discretized=t_mid_discretized,
                embodiment_id=embodiment_id,
                image_mask=image_mask,
            )
            return ((v1 + v2) / 2.0).clamp(-self.self_distill_target_clip, self.self_distill_target_clip)

    def forward(
        self,
        vl_embs: torch.Tensor,
        actions: torch.Tensor,
        state: torch.Tensor = None,
        encoder_attention_mask=None,
        *,
        embodiment_id=None,
        image_mask=None,
        action_mask=None,
    ):
        """
        vl_embs: shape (B, seq_length, feature_dim)
        actions: shape (B, action_horizon, action_dim)
        """
        device = vl_embs.device
        if self.use_multi_embodiment and embodiment_id is None:
            raise ValueError("Multi-embodiment encoders require embodiment_id")
        if action_mask is not None and action_mask.shape != actions.shape:
            raise ValueError("action_mask must have the same shape as actions")
        # Keep frozen modules in eval mode after the trainer calls model.train().
        if self.training:
            if not self.tune_projector:
                if self.state_encoder is not None:
                    self.state_encoder.eval()
                self.action_encoder.eval()
                self.action_decoder.eval()
                if self.future_tokens is not None:
                    self.future_tokens.eval()
                if self.config.add_pos_embed:
                    self.position_embedding.eval()
            if not self.tune_diffusion_model:
                self.model.eval()
            if not self.tune_vlln:
                self.vlln.eval()
                self.vl_self_attention.eval()
        vl_embs = self.vl_self_attention(self.vlln(vl_embs))
        state_dropout_mask = None
        if self.training and self.state_dropout_prob > 0 and state is not None:
            # Native dropout samples before the action noise; apply it after state encoding.
            state_dropout_mask = torch.rand(state.shape[0], device=state.device) < self.state_dropout_prob

        # Embed noised action trajectory.
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        t = self.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)
        t = t[:, None, None]  # shape (B,1,1) for broadcast

        noisy_trajectory = (1 - t) * noise + t * actions
        velocity = actions - noise

        # Convert (continuous) t -> discrete if needed
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()

        # embed state
        if state is not None and self.state_history_length > 1:
            if state.shape[1] != self.state_history_length:
                raise ValueError("State history does not match the action head configuration")
            state = state.reshape(state.shape[0], 1, -1)
        if self.use_multi_embodiment:
            state_features = self.state_encoder(state, embodiment_id) if state is not None else None
        else:
            state_features = self.state_encoder(state) if state is not None else None
        if state_dropout_mask is not None:
            state_features = state_features * (1 - state_dropout_mask[:, None, None].to(state_features.dtype))

        if self.self_distill_weight > 0:
            # SnapFlow Eq. 12: per sample, destination = source (FM branch,
            # weight 1) with probability alpha, else destination = clean end
            # (shortcut branch, weight lambda).
            fm_mask = torch.rand(actions.shape[0], device=device) < self.self_distill_fm_prob
            shortcut_target = self._shortcut_target(
                noisy_trajectory,
                t,
                t_discretized,
                vl_embs,
                state_features,
                encoder_attention_mask,
                embodiment_id=embodiment_id,
                image_mask=image_mask,
            )
            dest = torch.where(fm_mask, t[:, 0, 0], torch.ones_like(t[:, 0, 0]))
            dest_discretized = (dest * self.num_timestep_buckets).long()
            pred_actions = self._predict_velocity(
                noisy_trajectory,
                t_discretized,
                vl_embs,
                state_features,
                encoder_attention_mask,
                dest_discretized=dest_discretized,
                embodiment_id=embodiment_id,
                image_mask=image_mask,
            )
            target = torch.where(fm_mask[:, None, None], velocity, shortcut_target)
            weight = torch.where(fm_mask, 1.0, self.self_distill_weight)
            return (weight[:, None, None] * (pred_actions - target) ** 2).mean()

        pred_actions = self._predict_velocity(
            noisy_trajectory,
            t_discretized,
            vl_embs,
            state_features,
            encoder_attention_mask,
            embodiment_id=embodiment_id,
            image_mask=image_mask,
        )

        # Slice out only the action portion of pred and target.
        # Average only over valid action entries when the framework padded the target.
        if action_mask is not None:
            loss = F.mse_loss(pred_actions, velocity, reduction="none") * action_mask
            return loss.sum() / (action_mask.sum() + 1e-6)
        loss = ((pred_actions - velocity) ** 2).mean()
        return loss

    @torch.no_grad()
    def predict_action(
        self,
        vl_embs: torch.Tensor,
        state: torch.Tensor = None,
        encoder_attention_mask=None,
        *,
        embodiment_id=None,
        image_mask=None,
    ) -> torch.Tensor:
        if self.use_multi_embodiment and embodiment_id is None:
            raise ValueError("Multi-embodiment encoders require embodiment_id")
        vl_embs = self.vl_self_attention(self.vlln(vl_embs))

        # Set initial actions as the sampled noise.
        batch_size = vl_embs.shape[0]
        device = vl_embs.device
        actions = torch.randn(
            size=(batch_size, self.action_horizon, self.action_dim),
            dtype=vl_embs.dtype,
            device=device,
        )

        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps

        if state is not None and self.state_history_length > 1:
            if state.shape[1] != self.state_history_length:
                raise ValueError("State history does not match the action head configuration")
            state = state.reshape(state.shape[0], 1, -1)
        if self.use_multi_embodiment:
            state_features = self.state_encoder(state, embodiment_id) if state is not None else None
        else:
            state_features = self.state_encoder(state) if state is not None else None

        # Run denoising steps.
        for t in range(num_steps):
            t_cont = t / float(num_steps)  # e.g. goes 0, 1/N, 2/N, ...
            t_discretized = int(t_cont * self.num_timestep_buckets)

            # Embed noised action trajectory.
            timesteps_tensor = torch.full(size=(batch_size,), fill_value=t_discretized, device=device)

            dest_discretized = None
            if self.self_distill_weight > 0:
                # 1-NFE uses the shortcut mode (destination = clean end, t=1);
                # multi-step Euler keeps the local FM mode (destination = source),
                # following SnapFlow Appendix H.
                dest_cont = 1.0 if num_steps == 1 else t_cont
                dest_discretized = torch.full(
                    size=(batch_size,), fill_value=int(dest_cont * self.num_timestep_buckets), device=device
                )

            pred_velocity = self._predict_velocity(
                actions,
                timesteps_tensor,
                vl_embs,
                state_features,
                encoder_attention_mask,
                dest_discretized=dest_discretized,
                embodiment_id=embodiment_id,
                image_mask=image_mask,
            )

            # Update actions using euler integration.
            actions = actions + dt * pred_velocity
        return actions

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        # Checkpoints trained before self-distillation existed have no
        # dest_time_proj entries; fill them with their zero initialisation so
        # strict loading succeeds when the option is enabled on top of them.
        if self.self_distill_weight > 0:
            for name in ("weight", "bias"):
                key = prefix + "dest_time_proj." + name
                if key not in state_dict:
                    state_dict[key] = torch.zeros_like(getattr(self.dest_time_proj, name))
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype


def get_action_model(config=None):
    """
    Factory: build FlowmatchingActionHead from global framework config.

    Args:
        config: Global config (expects config.framework.action_model namespace).

    Returns:
        FlowmatchingActionHead: Initialized FlowMatchingActionHead.
    """
    return FlowmatchingActionHead(full_config=config)


def main():
    """Debug the configured head without loading a vision-language backbone."""
    import argparse

    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--config_yaml", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    head = get_action_model(OmegaConf.load(args.config_yaml)).to(args.device)
    cfg = head.config
    feature_dim = cfg.diffusion_model_cfg.cross_attention_dim
    state_dim = cfg.state_dim
    vl_embs = torch.randn(1, 4, feature_dim, device=args.device)
    state = torch.randn(1, head.state_history_length, state_dim, device=args.device) if state_dim else None
    actions = torch.randn(1, head.action_horizon, head.action_dim, device=args.device)
    mask = torch.ones(1, 4, dtype=torch.bool, device=args.device)
    kwargs = {}
    if head.use_multi_embodiment:
        kwargs["embodiment_id"] = torch.zeros(1, dtype=torch.long, device=args.device)
    if head.model.config.use_alternate_vl_dit:
        kwargs["image_mask"] = torch.tensor([[True, True, False, False]], device=args.device)
    head.train()
    loss = head(vl_embs, actions, state, mask, **kwargs)
    loss.backward()
    print(f"Differentiable loss: {loss.item()}")
    head.eval()
    print(f"Action shape: {tuple(head.predict_action(vl_embs, state, mask, **kwargs).shape)}")


if __name__ == "__main__":
    main()
