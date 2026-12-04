"""
utils.py

Shared helpers: EMA weight averaging, batched inference, WGAN-GP & R1 gradient
penalties, checkpoint persistence (with model_type metadata), and plots.
"""

import os
import random

import matplotlib.pyplot as plt
import numpy as np
import torch


class EMA:
    """Exponential Moving Average of generator weights with warmup for fast convergence."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.num_updates = 0
        self.shadow = {k: v.clone().detach() for k, v in model.state_dict().items()}

    def update(self, model: torch.nn.Module):
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.dtype.is_floating_point:
                    self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
                else:
                    self.shadow[k].copy_(v)

    def copy_to(self, model: torch.nn.Module):
        model.load_state_dict(self.shadow, strict=True)

    def state_dict(self):
        return {"shadow": self.shadow, "num_updates": self.num_updates}

    def load_state_dict(self, state_dict):
        if isinstance(state_dict, dict) and "shadow" in state_dict:
            self.shadow = {k: v.clone() for k, v in state_dict["shadow"].items()}
            self.num_updates = int(state_dict.get("num_updates", 0))
        else:
            self.shadow = {k: v.clone() for k, v in state_dict.items()}


def radial_power_spectrum(field: np.ndarray) -> np.ndarray:
    """Radially averaged 2D power spectral density of a single 2D field."""
    f = np.fft.fftshift(np.fft.fft2(field))
    psd_2d = np.abs(f) ** 2

    h, w = field.shape
    cy, cx = h // 2, w // 2
    y, x = np.indices((h, w))
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(int)

    radial_sum = np.bincount(r.ravel(), weights=psd_2d.ravel())
    radial_count = np.bincount(r.ravel())
    return radial_sum / np.maximum(radial_count, 1)


def batched_generate(
    generator,
    latent_dim: int,
    labels,
    batch_size: int,
    device,
    progress_callback=None,
    use_amp: bool = True,
    seed: int = None,
) -> np.ndarray:
    """
    Generate samples in fixed-size mini-batches so memory stays bounded from
    100 to 100,000+ samples.
    """
    total = len(labels)
    if not torch.is_tensor(labels):
        labels = torch.as_tensor(labels, dtype=torch.long)
    labels = labels.to(device)

    rng_gen = None
    if seed is not None:
        rng_gen = torch.Generator(device=device)
        rng_gen.manual_seed(int(seed))

    output = None
    generator.eval()
    amp_enabled = use_amp and (device.type == "cuda")

    with torch.inference_mode():
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch_labels = labels[start:end]
            z = torch.randn(end - start, latent_dim, device=device, generator=rng_gen)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                batch_out = generator(z, batch_labels)
            batch_np = batch_out.float().cpu().numpy()

            if output is None:
                output = np.empty((total,) + batch_np.shape[1:], dtype=batch_np.dtype)

            output[start:end] = batch_np
            if progress_callback is not None:
                progress_callback(end, total)

    return output


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def gradient_penalty(critic, real_samples, fake_samples, device):
    """Unconditional WGAN-GP gradient penalty."""
    batch_size = real_samples.size(0)
    epsilon = torch.rand(batch_size, 1, 1, 1, device=device)
    interpolates = (epsilon * real_samples + (1.0 - epsilon) * fake_samples).requires_grad_(True)
    critic_interpolates = critic(interpolates)

    gradients = torch.autograd.grad(
        outputs=critic_interpolates,
        inputs=interpolates,
        grad_outputs=torch.ones_like(critic_interpolates),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    gradients = gradients.view(batch_size, -1)
    return ((gradients.norm(2, dim=1) - 1.0) ** 2).mean()


def gradient_penalty_conditional(critic, real_samples, fake_samples, labels, device):
    """Conditional WGAN-GP gradient penalty evaluated in FP32 for stability."""
    batch_size = real_samples.size(0)
    real_f = real_samples.float()
    fake_f = fake_samples.float()
    epsilon = torch.rand(batch_size, 1, 1, 1, device=device)
    interpolates = (epsilon * real_f + (1.0 - epsilon) * fake_f).requires_grad_(True)

    with torch.amp.autocast("cuda", enabled=False):
        critic_interpolates = critic(interpolates, labels)
        gradients = torch.autograd.grad(
            outputs=critic_interpolates,
            inputs=interpolates,
            grad_outputs=torch.ones_like(critic_interpolates),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]

    gradients = gradients.reshape(batch_size, -1)
    gradient_norm = torch.sqrt(torch.sum(gradients ** 2, dim=1) + 1e-12)
    return ((gradient_norm - 1.0) ** 2).mean()


def r1_penalty_conditional(discriminator, real_samples, labels):
    """Lazy R1 gradient penalty on real samples for standard GAN stability."""
    real_req = real_samples.float().detach().requires_grad_(True)
    with torch.amp.autocast("cuda", enabled=False):
        real_logits = discriminator(real_req, labels)
        grads = torch.autograd.grad(
            outputs=real_logits.sum(),
            inputs=real_req,
            create_graph=True,
            only_inputs=True,
        )[0]
    grads = grads.reshape(real_req.size(0), -1)
    return 0.5 * grads.pow(2).sum(dim=1).mean()


def save_checkpoint(
    generator,
    adversary,
    optimizer_g,
    optimizer_a,
    epoch: int,
    path: str,
    model_type: str = "wgan",
    ema_state_dict=None,
    g_losses=None,
    c_losses=None,
    early_stopping_state=None,
    model_cfg=None,
    data_cfg=None,
):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "model_type": model_type,
        "generator_state_dict": generator.state_dict(),
        "critic_state_dict": adversary.state_dict(),
        "optimizer_g_state_dict": optimizer_g.state_dict(),
        "optimizer_c_state_dict": optimizer_a.state_dict(),
    }
    if ema_state_dict is not None:
        checkpoint["ema_generator_state_dict"] = ema_state_dict
    if g_losses is not None:
        checkpoint["g_losses"] = g_losses
    if c_losses is not None:
        checkpoint["c_losses"] = c_losses
    if early_stopping_state is not None:
        checkpoint["early_stopping_state"] = early_stopping_state
    if model_cfg is not None:
        checkpoint["model_cfg"] = model_cfg
    if data_cfg is not None:
        checkpoint["data_cfg"] = data_cfg
    torch.save(checkpoint, path)


def load_checkpoint(
    path,
    generator,
    critic=None,
    optimizer_g=None,
    optimizer_c=None,
    device="cpu",
    use_ema: bool = False,
):
    checkpoint = torch.load(path, map_location=device, weights_only=False)

    if use_ema and "ema_generator_state_dict" in checkpoint:
        ema_sd = checkpoint["ema_generator_state_dict"]
        if isinstance(ema_sd, dict) and "shadow" in ema_sd:
            ema_sd = ema_sd["shadow"]
        generator.load_state_dict(ema_sd)
    else:
        if use_ema:
            print("[warn] use_ema=True but no EMA weights in checkpoint; loading raw weights.")
        generator.load_state_dict(checkpoint["generator_state_dict"])

    if critic is not None and "critic_state_dict" in checkpoint:
        critic.load_state_dict(checkpoint["critic_state_dict"])
    if optimizer_g is not None and "optimizer_g_state_dict" in checkpoint:
        optimizer_g.load_state_dict(checkpoint["optimizer_g_state_dict"])
    if optimizer_c is not None and "optimizer_c_state_dict" in checkpoint:
        optimizer_c.load_state_dict(checkpoint["optimizer_c_state_dict"])
    return checkpoint.get("epoch", 0)


def plot_sample_grid(samples, channel_names, save_path, n_show=4):
    n_show = min(n_show, samples.shape[0])
    n_channels = samples.shape[1]

    fig, axes = plt.subplots(n_show, n_channels, figsize=(4.2 * n_channels, 3.8 * n_show))
    if n_show == 1 and n_channels == 1:
        axes = np.array([[axes]])
    elif n_show == 1:
        axes = axes.reshape(1, -1)
    elif n_channels == 1:
        axes = axes.reshape(-1, 1)

    for row in range(n_show):
        for col in range(n_channels):
            ax = axes[row, col]
            vname = channel_names[col] if col < len(channel_names) else f"ch{col}"
            cmap = "RdBu_r" if "tas" in vname.lower() else ("YlGnBu" if "pr" in vname.lower() else "viridis")
            im = ax.imshow(samples[row, col], cmap=cmap, origin="lower")
            ax.set_title(f"{vname} — sample {row}", fontsize=10)
            ax.axis("off")
            plt.colorbar(im, ax=ax, fraction=0.046)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_training_curves(g_losses, c_losses, save_path, title="Training Curves"):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(g_losses, label="Generator loss", color="#38bdf8", linewidth=1.4, alpha=0.9)
    ax.plot(c_losses, label="Critic / Discriminator loss", color="#f59e0b", linewidth=1.4, alpha=0.85)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
