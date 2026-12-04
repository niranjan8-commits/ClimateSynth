from src.models.attention import ConditionalBatchNorm2d, SelfAttention2d
from src.models.critic import AdversaryResBlock, Critic
from src.models.discriminator import Discriminator
from src.models.generator import Generator


def build_generator(model_cfg: dict, data_cfg: dict, device) -> Generator:
    return Generator(
        latent_dim=model_cfg["latent_dim"],
        base_channels=model_cfg["generator_base_channels"],
        num_channels=model_cfg["num_channels"],
        num_classes=model_cfg.get("num_classes", 12),
        embed_dim=model_cfg.get("embed_dim", 32),
        use_attention=model_cfg.get("use_attention", True),
        use_residual=model_cfg.get("use_residual", True),
        spatial_size=data_cfg["spatial_size"][0],
    ).to(device)


def build_adversary(model_cfg: dict, data_cfg: dict, model_type: str, device):
    common = dict(
        base_channels=model_cfg["critic_base_channels"],
        num_channels=model_cfg["num_channels"],
        num_classes=model_cfg.get("num_classes", 12),
        spatial_size=data_cfg["spatial_size"][0],
        use_attention=model_cfg.get("use_attention", True),
        use_residual=model_cfg.get("use_residual", True),
    )
    if model_type == "gan":
        return Discriminator(**common).to(device)
    if model_type == "wgan":
        return Critic(**common).to(device)
    raise ValueError(f"Unsupported model_type '{model_type}'. Choose 'wgan' or 'gan'.")


__all__ = [
    "SelfAttention2d",
    "ConditionalBatchNorm2d",
    "AdversaryResBlock",
    "Generator",
    "Critic",
    "Discriminator",
    "build_generator",
    "build_adversary",
]
