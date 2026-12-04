"""
generate.py

Loads a trained GAN or WGAN-GP generator checkpoint, produces synthetic climate
fields at scale (100 to 100,000 samples), saves .npy tensors, AND exports
self-documenting CSV files with dynamic descriptive headers and physical units.

Usage:
    python -m src.generate --checkpoint outputs/checkpoints/wgan_best.pt --num_samples 1000 --even_months
    python -m src.generate --checkpoint outputs/checkpoints/gan_best.pt --num_samples 2000 --csv_mode both
"""

import argparse
import os

import numpy as np
import torch
import yaml
from tqdm import tqdm

from src.export import export_synthetic_csvs
from src.models import build_generator
from src.utils import batched_generate, load_checkpoint, plot_sample_grid

MIN_SAMPLES = 100
MAX_SAMPLES = 100000


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def build_labels(num_samples: int, num_classes: int, month: int = None, even_months: bool = False) -> np.ndarray:
    if month is not None:
        return np.full(num_samples, month, dtype=np.int64)

    if even_months:
        base = num_samples // num_classes
        remainder = num_samples % num_classes
        counts = [base + (1 if i < remainder else 0) for i in range(num_classes)]
        labels = np.concatenate([np.full(c, m, dtype=np.int64) for m, c in enumerate(counts)])
        np.random.shuffle(labels)
        return labels

    return np.random.randint(0, num_classes, size=num_samples).astype(np.int64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num_samples", type=int, required=True)
    parser.add_argument("--month", type=int, default=None, help="0-11 to condition on a single month")
    parser.add_argument("--even_months", action="store_true", help="Evenly distribute across 12 months")
    parser.add_argument("--inference_batch_size", type=int, default=512)
    parser.add_argument("--output_name", default=None)
    parser.add_argument("--no_ema", action="store_true")
    parser.add_argument("--csv_mode", choices=["both", "summary", "grid", "none"], default=None)
    parser.add_argument("--grid_stride", type=int, default=None)
    parser.add_argument("--max_grid_samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not (MIN_SAMPLES <= args.num_samples <= MAX_SAMPLES):
        raise ValueError(f"--num_samples must be between {MIN_SAMPLES} and {MAX_SAMPLES}.")

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_meta = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model_type = ckpt_meta.get("model_type", cfg["model"].get("architecture", "wgan"))
    model_cfg = ckpt_meta.get("model_cfg", cfg["model"])
    data_cfg = ckpt_meta.get("data_cfg", cfg["data"])
    path_cfg = cfg["paths"]
    export_cfg = cfg.get("export", {})
    num_classes = model_cfg.get("num_classes", 12)

    if args.month is not None and not (0 <= args.month < num_classes):
        raise ValueError(f"--month must be between 0 and {num_classes - 1}")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    generator = build_generator(model_cfg, data_cfg, device)
    use_ema = not args.no_ema
    load_checkpoint(args.checkpoint, generator, device=device, use_ema=use_ema)
    generator.eval()
    print(f"Loaded {model_type.upper()} ({'EMA' if use_ema else 'raw'}) from {args.checkpoint}")

    labels = build_labels(args.num_samples, num_classes, args.month, args.even_months)
    pbar = tqdm(total=args.num_samples, desc=f"Generating ({model_type.upper()})")

    def on_progress(done, total):
        pbar.n = done
        pbar.refresh()

    samples = batched_generate(
        generator,
        model_cfg["latent_dim"],
        labels,
        batch_size=args.inference_batch_size,
        device=device,
        progress_callback=on_progress,
        seed=args.seed,
    )
    pbar.close()

    os.makedirs(path_cfg["generated_dir"], exist_ok=True)
    output_name = args.output_name or f"{model_type}_generated_{args.num_samples}samples.npy"
    out_path = os.path.join(path_cfg["generated_dir"], output_name)
    np.save(out_path, samples)
    np.save(out_path.replace(".npy", "_labels.npy"), labels)
    print(f"Saved tensors: {out_path} ({samples.nbytes / (1024 ** 2):.1f} MB)")

    csv_mode = args.csv_mode or export_cfg.get("csv_mode", "both")
    grid_stride = args.grid_stride or export_cfg.get("grid_stride", 2)
    max_grid_samples = args.max_grid_samples if args.max_grid_samples is not None else export_cfg.get("max_grid_samples", 250)
    include_phys = export_cfg.get("include_physical_units", True)

    csv_info = export_synthetic_csvs(
        samples,
        labels,
        cfg,
        out_path,
        model_type=model_type,
        csv_mode=csv_mode,
        grid_stride=grid_stride,
        max_grid_samples=max_grid_samples,
        include_physical_units=include_phys,
    )
    if "summary_csv" in csv_info:
        print(f"Saved summary CSV ({csv_info['summary_rows']} rows): {csv_info['summary_csv']}")
    if "grid_csv" in csv_info:
        print(f"Saved grid CSV ({csv_info['grid_rows']} rows): {csv_info['grid_csv']}")

    preview_path = os.path.join(path_cfg["figures_dir"], f"{model_type}_generated_preview.png")
    plot_sample_grid(samples[:4], channel_names=data_cfg["variables"], save_path=preview_path)
    print(f"Saved preview grid: {preview_path}")


if __name__ == "__main__":
    main()
