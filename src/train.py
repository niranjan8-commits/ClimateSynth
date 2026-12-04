"""
train.py

High-speed conditional generative training pipeline supporting BOTH:
  - Conditional WGAN-GP (Residual Self-Attention Critic + Lazy Gradient Penalty)
  - Conditional Standard GAN (Spectral-Norm Residual Self-Attention Discriminator + Hinge/BCE + Lazy R1)

Features:
  - CUDA Automatic Mixed Precision (AMP) + FP32 GP/R1 stability
  - In-memory / GPU-resident FastTensorBatcher (eliminates Windows DataLoader spawn overhead)
  - EMA generator weights + early stopping on validation RMSE & Pearson correlation
  - `--model_type gan | wgan | both` to train either or benchmark both side-by-side

Usage:
    python -m src.train --config configs/config.yaml --model_type both
"""

import argparse
import copy
import glob
import json
import os
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import yaml
from tqdm import tqdm

from src.dataset import FastTensorBatcher, get_dataloader
from src.evaluate import evaluate_suite, pearson_corr, rmse
from src.models import build_adversary, build_generator
from src.utils import (
    EMA,
    batched_generate,
    gradient_penalty_conditional,
    load_checkpoint,
    plot_sample_grid,
    plot_training_curves,
    r1_penalty_conditional,
    save_checkpoint,
    set_seed,
)


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def find_latest_checkpoint(checkpoint_dir: str, model_type: str) -> str:
    candidates = glob.glob(os.path.join(checkpoint_dir, f"{model_type}_epoch*.pt"))
    if not candidates:
        return None

    def epoch_num(path):
        match = re.search(rf"{model_type}_epoch(\d+)\.pt$", path)
        return int(match.group(1)) if match else -1

    return max(candidates, key=epoch_num)


def _write_json(path: str, payload: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def _load_summary(summary_path: str) -> dict:
    if os.path.exists(summary_path):
        try:
            with open(summary_path, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def train_single_model(
    cfg: dict,
    model_type: str,
    resume_path: str = None,
    auto_resume: bool = False,
    epochs_override: int = None,
    progress_callback=None,
) -> dict:
    """Train either 'wgan' or 'gan' and return structured run results & paths."""
    model_type = model_type.lower().strip()
    if model_type not in ("wgan", "gan"):
        raise ValueError(f"Unsupported model_type '{model_type}'. Expected 'wgan' or 'gan'.")

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["train"]
    path_cfg = cfg["paths"]

    set_seed(train_cfg["seed"])
    use_cuda = torch.cuda.is_available() and train_cfg.get("device", "cuda") == "cuda"
    device = torch.device("cuda" if use_cuda else "cpu")
    use_amp = bool(train_cfg.get("use_amp", True) and device.type == "cuda")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    num_epochs = int(epochs_override or train_cfg["num_epochs"])
    batch_size = int(train_cfg["batch_size"])

    if train_cfg.get("cache_in_memory", True):
        train_loader = FastTensorBatcher(
            data_cfg["processed_dir"],
            split="train",
            batch_size=batch_size,
            shuffle=True,
            device=device,
        )
    else:
        train_loader = get_dataloader(
            data_cfg["processed_dir"],
            "train",
            batch_size=batch_size,
            num_workers=train_cfg.get("num_workers", 0),
            pin_memory=(device.type == "cuda"),
        )

    latent_dim = int(model_cfg["latent_dim"])
    num_classes = int(model_cfg.get("num_classes", 12))

    generator = build_generator(model_cfg, data_cfg, device)
    adversary = build_adversary(model_cfg, data_cfg, model_type=model_type, device=device)

    # Architecture-specific hyperparams
    arch_cfg = train_cfg.get(model_type, {})
    if model_type == "wgan":
        adv_iters = int(arch_cfg.get("critic_iters_per_gen_iter", train_cfg.get("critic_iters_per_gen_iter", 3)))
        gp_every = max(1, int(arch_cfg.get("gp_every", 2)))
        gp_lambda = float(arch_cfg.get("gradient_penalty_lambda", train_cfg.get("gradient_penalty_lambda", 10.0)))
        lr_g = float(arch_cfg.get("lr_g", train_cfg.get("lr", 0.0002)))
        lr_a = float(arch_cfg.get("lr_c", train_cfg.get("lr", 0.0002)))
        betas = (float(arch_cfg.get("beta1", 0.0)), float(arch_cfg.get("beta2", 0.9)))
    else:
        loss_type = arch_cfg.get("loss_type", "hinge").lower()
        adv_iters = int(arch_cfg.get("d_iters_per_g_iter", 1))
        r1_gamma = float(arch_cfg.get("r1_gamma", 1.0))
        r1_every = max(1, int(arch_cfg.get("r1_every", 16)))
        lr_g = float(arch_cfg.get("lr_g", 0.0002))
        lr_a = float(arch_cfg.get("lr_d", 0.0002))
        betas = (float(arch_cfg.get("beta1", 0.0)), float(arch_cfg.get("beta2", 0.999)))

    optimizer_g = optim.Adam(generator.parameters(), lr=lr_g, betas=betas)
    optimizer_a = optim.Adam(adversary.parameters(), lr=lr_a, betas=betas)
    scaler_g = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
    scaler_a = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    ema = EMA(generator, decay=float(train_cfg.get("ema_decay", 0.999)))
    ema_generator = copy.deepcopy(generator)

    # Validation / early stopping setup
    es_cfg = train_cfg.get("early_stopping", {})
    es_enabled = bool(es_cfg.get("enabled", True))
    es_patience = int(es_cfg.get("patience", 5))
    es_min_delta = float(es_cfg.get("min_delta", 0.001))
    es_val_samples = int(es_cfg.get("val_samples", 200))
    ckpt_every = int(train_cfg.get("checkpoint_every", 10))

    val_data, val_labels = None, None
    val_data_path = os.path.join(data_cfg["processed_dir"], "val", "data.npy")
    val_labels_path = os.path.join(data_cfg["processed_dir"], "val", "labels.npy")
    if os.path.exists(val_data_path):
        val_data = np.load(val_data_path)
        val_labels = np.load(val_labels_path) if os.path.exists(val_labels_path) else None
    elif es_enabled:
        print(f"[warn] No validation split at '{val_data_path}'; disabling early stopping.")
        es_enabled = False

    best_rmse = float("inf")
    best_corr = float("-inf")
    best_epoch = None
    patience_counter = 0
    early_stopped = False

    g_losses, c_losses = [], []
    start_epoch = 1

    if resume_path is None and auto_resume:
        resume_path = find_latest_checkpoint(path_cfg["checkpoint_dir"], model_type)

    if resume_path:
        if not os.path.exists(resume_path):
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        last_epoch = load_checkpoint(
            resume_path, generator, adversary, optimizer_g, optimizer_a, device=device, use_ema=False
        )
        ckpt_meta = torch.load(resume_path, map_location=device, weights_only=False)
        if "ema_generator_state_dict" in ckpt_meta:
            ema.load_state_dict(ckpt_meta["ema_generator_state_dict"])
        g_losses = ckpt_meta.get("g_losses", [])
        c_losses = ckpt_meta.get("c_losses", [])
        es_state = ckpt_meta.get("early_stopping_state") or {}
        best_rmse = es_state.get("best_rmse", best_rmse)
        best_corr = es_state.get("best_corr", best_corr)
        best_epoch = es_state.get("best_epoch", best_epoch)
        patience_counter = es_state.get("patience_counter", patience_counter)
        start_epoch = last_epoch + 1
        print(f"[{model_type.upper()}] Resumed from epoch {last_epoch} -> starting epoch {start_epoch}")
        if start_epoch > num_epochs:
            return {
                "model_type": model_type,
                "best_checkpoint": os.path.join(path_cfg["checkpoint_dir"], f"{model_type}_best.pt"),
                "final_checkpoint": resume_path,
                "epochs_completed": last_epoch,
                "best_rmse": best_rmse,
                "best_corr": best_corr,
            }

    print(
        f"\n=== Training {model_type.upper()} | device={device} | amp={use_amp} | "
        f"epochs={num_epochs} | batch_size={batch_size} ==="
    )

    os.makedirs(path_cfg["checkpoint_dir"], exist_ok=True)
    status_path = os.path.join(path_cfg["checkpoint_dir"], "train_status.json")
    t_start = time.time()
    global_step = 0
    last_completed_epoch = start_epoch - 1

    for epoch in range(start_epoch, num_epochs + 1):
        generator.train()
        adversary.train()
        epoch_g_losses = []
        epoch_a_losses = []

        pbar = tqdm(train_loader, desc=f"[{model_type.upper()}] Epoch {epoch}/{num_epochs}", leave=False)
        for real_batch, real_labels in pbar:
            bs = real_batch.size(0)
            if not isinstance(train_loader, FastTensorBatcher):
                real_batch = real_batch.to(device, non_blocking=True)
                real_labels = real_labels.to(device, non_blocking=True)

            # ---- Train Adversary (Critic for WGAN-GP / Discriminator for GAN) ----
            for _ in range(adv_iters):
                z = torch.randn(bs, latent_dim, device=device)
                optimizer_a.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    with torch.no_grad():
                        fake_batch = generator(z, real_labels)

                    score_real = adversary(real_batch, real_labels)
                    score_fake = adversary(fake_batch, real_labels)

                    if model_type == "wgan":
                        adv_loss = score_fake.mean() - score_real.mean()
                    else:
                        if loss_type == "hinge":
                            adv_loss = F.relu(1.0 - score_real).mean() + F.relu(1.0 + score_fake).mean()
                        else:
                            real_t = torch.ones_like(score_real)
                            fake_t = torch.zeros_like(score_fake)
                            adv_loss = 0.5 * (
                                F.binary_cross_entropy_with_logits(score_real, real_t)
                                + F.binary_cross_entropy_with_logits(score_fake, fake_t)
                            )

                # Lazy gradient penalty (WGAN-GP) or lazy R1 penalty (GAN) in FP32
                if model_type == "wgan" and (global_step % gp_every == 0):
                    gp = gradient_penalty_conditional(adversary, real_batch, fake_batch, real_labels, device)
                    adv_loss = adv_loss + (gp_lambda * gp_every) * gp
                elif model_type == "gan" and r1_gamma > 0 and (global_step % r1_every == 0):
                    r1 = r1_penalty_conditional(adversary, real_batch, real_labels)
                    adv_loss = adv_loss + (r1_gamma * r1_every) * r1

                if scaler_a is not None:
                    scaler_a.scale(adv_loss).backward()
                    scaler_a.step(optimizer_a)
                    scaler_a.update()
                else:
                    adv_loss.backward()
                    optimizer_a.step()
                global_step += 1

            # ---- Train Generator ----
            z = torch.randn(bs, latent_dim, device=device)
            optimizer_g.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                fake_batch = generator(z, real_labels)
                score_fake = adversary(fake_batch, real_labels)

                if model_type == "wgan":
                    g_loss = -score_fake.mean()
                else:
                    if loss_type == "hinge":
                        g_loss = -score_fake.mean()
                    else:
                        g_loss = F.binary_cross_entropy_with_logits(score_fake, torch.ones_like(score_fake))

            if scaler_g is not None:
                scaler_g.scale(g_loss).backward()
                scaler_g.step(optimizer_g)
                scaler_g.update()
            else:
                g_loss.backward()
                optimizer_g.step()

            ema.update(generator)

            g_val = float(g_loss.item())
            a_val = float(adv_loss.item())
            g_losses.append(g_val)
            c_losses.append(a_val)
            epoch_g_losses.append(g_val)
            epoch_a_losses.append(a_val)
            pbar.set_postfix({"g": f"{g_val:.3f}", "adv": f"{a_val:.3f}"})

        last_completed_epoch = epoch
        mean_g = float(np.mean(epoch_g_losses)) if epoch_g_losses else 0.0
        mean_a = float(np.mean(epoch_a_losses)) if epoch_a_losses else 0.0

        _write_json(
            status_path,
            {
                "model_type": model_type,
                "epoch": epoch,
                "num_epochs": num_epochs,
                "mean_g_loss": mean_g,
                "mean_adv_loss": mean_a,
                "elapsed_sec": round(time.time() - t_start, 2),
                "best_rmse": None if best_rmse == float("inf") else round(best_rmse, 4),
                "best_corr": None if best_corr == float("-inf") else round(best_corr, 4),
            },
        )
        if progress_callback is not None:
            progress_callback(epoch, num_epochs, mean_g, mean_a)

        # Periodic checkpoint + validation + preview
        if epoch % ckpt_every == 0 or epoch == num_epochs:
            es_state = {
                "best_rmse": best_rmse,
                "best_corr": best_corr,
                "best_epoch": best_epoch,
                "patience_counter": patience_counter,
            }
            ckpt_path = os.path.join(path_cfg["checkpoint_dir"], f"{model_type}_epoch{epoch}.pt")
            save_checkpoint(
                generator,
                adversary,
                optimizer_g,
                optimizer_a,
                epoch,
                ckpt_path,
                model_type=model_type,
                ema_state_dict=ema.state_dict(),
                g_losses=g_losses,
                c_losses=c_losses,
                early_stopping_state=es_state,
                model_cfg=model_cfg,
                data_cfg=data_cfg,
            )

            ema.copy_to(ema_generator)
            ema_generator.eval()
            with torch.inference_mode():
                sample_labels = torch.arange(4, device=device) % num_classes
                z_vis = torch.randn(4, latent_dim, device=device)
                samples_vis = ema_generator(z_vis, sample_labels).cpu().numpy()
            plot_sample_grid(
                samples_vis,
                channel_names=data_cfg["variables"],
                save_path=os.path.join(path_cfg["figures_dir"], f"{model_type}_samples_epoch{epoch}.png"),
            )

            if es_enabled and val_data is not None:
                if val_labels is not None:
                    val_sample_labels = np.random.choice(val_labels, size=min(es_val_samples, len(val_labels)))
                else:
                    val_sample_labels = np.random.randint(0, num_classes, size=es_val_samples)

                val_gen = batched_generate(
                    ema_generator,
                    latent_dim,
                    val_sample_labels,
                    batch_size=min(256, es_val_samples),
                    device=device,
                    use_amp=use_amp,
                )
                val_rmse = rmse(val_gen, val_data)
                val_corr = pearson_corr(val_gen, val_data)
                print(
                    f"  [{model_type.upper()} Epoch {epoch}] Val RMSE={val_rmse:.4f} "
                    f"(best={best_rmse:.4f}), Corr={val_corr:.4f} (best={best_corr:.4f})"
                )

                improved = (best_rmse - val_rmse > es_min_delta) or (val_corr - best_corr > es_min_delta)
                if improved:
                    best_rmse = min(best_rmse, val_rmse)
                    best_corr = max(best_corr, val_corr)
                    best_epoch = epoch
                    patience_counter = 0

                    best_path = os.path.join(path_cfg["checkpoint_dir"], f"{model_type}_best.pt")
                    save_checkpoint(
                        generator,
                        adversary,
                        optimizer_g,
                        optimizer_a,
                        epoch,
                        best_path,
                        model_type=model_type,
                        ema_state_dict=ema.state_dict(),
                        g_losses=g_losses,
                        c_losses=c_losses,
                        early_stopping_state={
                            "best_rmse": best_rmse,
                            "best_corr": best_corr,
                            "best_epoch": best_epoch,
                            "patience_counter": 0,
                        },
                        model_cfg=model_cfg,
                        data_cfg=data_cfg,
                    )
                else:
                    patience_counter += 1
                    if patience_counter >= es_patience:
                        print(f"  [{model_type.upper()}] Early stopping at epoch {epoch} (best epoch: {best_epoch}).")
                        early_stopped = True
                        break

    elapsed = time.time() - t_start
    final_path = os.path.join(path_cfg["checkpoint_dir"], f"{model_type}_final.pt")
    save_checkpoint(
        generator,
        adversary,
        optimizer_g,
        optimizer_a,
        last_completed_epoch,
        final_path,
        model_type=model_type,
        ema_state_dict=ema.state_dict(),
        g_losses=g_losses,
        c_losses=c_losses,
        early_stopping_state={
            "best_rmse": best_rmse,
            "best_corr": best_corr,
            "best_epoch": best_epoch,
            "patience_counter": patience_counter,
        },
        model_cfg=model_cfg,
        data_cfg=data_cfg,
    )

    best_path = os.path.join(path_cfg["checkpoint_dir"], f"{model_type}_best.pt")
    if not os.path.exists(best_path):
        best_path = final_path

    plot_training_curves(
        g_losses,
        c_losses,
        save_path=os.path.join(path_cfg["figures_dir"], f"{model_type}_training_curves.png"),
        title=f"{model_type.upper()} Training Curves ({last_completed_epoch} epochs, {elapsed:.1f}s)",
    )

    # Final held-out test evaluation using EMA best weights
    eval_report = {}
    test_data_path = os.path.join(data_cfg["processed_dir"], "test", "data.npy")
    test_labels_path = os.path.join(data_cfg["processed_dir"], "test", "labels.npy")
    if os.path.exists(test_data_path):
        test_real = np.load(test_data_path)
        test_lbl = np.load(test_labels_path) if os.path.exists(test_labels_path) else np.zeros(len(test_real), dtype=np.int64)
        load_checkpoint(best_path, ema_generator, device=device, use_ema=True)
        test_gen = batched_generate(
            ema_generator, latent_dim, test_lbl, batch_size=min(256, len(test_lbl)), device=device, use_amp=use_amp
        )
        eval_report = evaluate_suite(test_gen, test_real, data_cfg["variables"])

    result = {
        "model_type": model_type,
        "epochs_completed": last_completed_epoch,
        "early_stopped": early_stopped,
        "elapsed_sec": round(elapsed, 2),
        "best_epoch": best_epoch or last_completed_epoch,
        "best_rmse": None if best_rmse == float("inf") else round(best_rmse, 4),
        "best_corr": None if best_corr == float("-inf") else round(best_corr, 4),
        "best_checkpoint": best_path,
        "final_checkpoint": final_path,
        "test_metrics": eval_report,
        "final_g_loss": round(g_losses[-1], 4) if g_losses else None,
        "final_adv_loss": round(c_losses[-1], 4) if c_losses else None,
    }

    summary_path = os.path.join(path_cfg["checkpoint_dir"], "training_summary.json")
    summary = _load_summary(summary_path)
    summary[model_type] = result
    _write_json(summary_path, summary)

    print(
        f"[{model_type.upper()}] Finished in {elapsed:.1f}s ({last_completed_epoch} epochs). "
        f"Best checkpoint: {best_path}"
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument(
        "--model_type",
        choices=["wgan", "gan", "both"],
        default=None,
        help="Train WGAN-GP ('wgan'), standard GAN ('gan'), or both ('both').",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override configured num_epochs")
    parser.add_argument("--resume", default=None, help="Specific checkpoint path to resume from")
    parser.add_argument("--auto_resume", action="store_true", help="Auto-resume from latest epoch checkpoint")
    args = parser.parse_args()

    cfg = load_config(args.config)
    selected = (args.model_type or cfg["model"].get("architecture", "both")).lower()
    targets = ["gan", "wgan"] if selected == "both" else [selected]

    for m_type in targets:
        train_single_model(
            cfg,
            model_type=m_type,
            resume_path=args.resume if len(targets) == 1 else None,
            auto_resume=args.auto_resume,
            epochs_override=args.epochs,
        )


if __name__ == "__main__":
    main()
