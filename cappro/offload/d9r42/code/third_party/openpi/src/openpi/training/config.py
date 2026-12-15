"""Model configuration and transforms for CapPro inference."""

from __future__ import annotations

import dataclasses
from pathlib import Path

from openpi import transforms
from openpi.models import pi0_config
from openpi.models.tokenizer import PaligemmaTokenizer
from openpi.policies import aloha_policy


CONFIG_NAME = "pi05_aloha_robotwin_cappro_lora"
ASSET_ID = "source_data_hovapi_repo"


@dataclasses.dataclass(frozen=True)
class DataConfig:
    asset_id: str
    data_transforms: transforms.Group
    model_transforms: transforms.Group
    use_quantile_norm: bool = True


@dataclasses.dataclass(frozen=True)
class AlohaInferenceDataConfig:
    """Match the input and output transforms used by the trained policy."""

    def create(self, assets_dirs: Path, model_config: pi0_config.Pi0Config) -> DataConfig:
        del assets_dirs
        delta_action_mask = transforms.make_bool_mask(6, -1, 6, -1)
        data_transforms = transforms.Group(
            inputs=[
                aloha_policy.AlohaInputs(adapt_to_pi=False),
                transforms.DeltaActions(delta_action_mask),
            ],
            outputs=[
                transforms.AbsoluteActions(delta_action_mask),
                aloha_policy.AlohaOutputs(adapt_to_pi=False),
            ],
        )
        model_transforms = transforms.Group(
            inputs=[
                transforms.InjectDefaultPrompt(None),
                transforms.ResizeImages(224, 224),
                transforms.TokenizePrompt(
                    PaligemmaTokenizer(model_config.max_token_len),
                    discrete_state_input=model_config.discrete_state_input,
                ),
                transforms.PadStatesAndActions(model_config.action_dim),
            ],
        )
        return DataConfig(
            asset_id=ASSET_ID,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class InferenceConfig:
    name: str
    model: pi0_config.Pi0Config
    data: AlohaInferenceDataConfig
    policy_metadata: dict | None = None

    @property
    def assets_dirs(self) -> Path:
        return Path(__file__).resolve().parents[3] / "assets"


_CONFIG = InferenceConfig(
    name=CONFIG_NAME,
    model=pi0_config.Pi0Config(
        pi05=True,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
        use_support_context=True,
        num_support_frames=8,
        use_support_progress=True,
        use_support_role_embedding=True,
        support_progress_embed_dim=128,
        use_support_grid_sampling=True,
        support_grid_hidden_dim=256,
        support_grid_tokens_per_frame=32,
        use_support_token_compression=False,
        use_caption_supervision=True,
        caption_max_len=96,
        caption_decode_chunk_size=4,
        caption_loss_weight=0.1,
        num_caption_queries=4,
        caption_action_gate_init=0.1,
        caption_robot_tokens_per_image=64,
    ),
    data=AlohaInferenceDataConfig(),
)


def get_config(config_name: str) -> InferenceConfig:
    if config_name != CONFIG_NAME:
        raise ValueError(f"Unknown config {config_name!r}; available: {CONFIG_NAME}")
    return _CONFIG
