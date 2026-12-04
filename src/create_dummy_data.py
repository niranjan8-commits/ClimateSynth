"""
create_dummy_data.py

Generates physically structured synthetic climate fields that mimic preprocessed
CMIP6 grids: latitudinal gradients, smooth spatially correlated weather patterns,
and realistic seasonal cycles per calendar month. Saves normalized tensors in
[-1, 1] AND norm_stats.yaml so physical unit denormalization and CSV export work
out-of-the-box.

Usage:
    python -m src.create_dummy_data --config configs/config.yaml --num_samples 1200
"""

import argparse
import os

import numpy as np
import yaml
from scipy.ndimage import gaussian_filter


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def make_spatially_correlated_field(h: int, w: int, smoothness: float = 3.0, rng=None) -> np.ndarray:
    """Smooth spatially correlated atmospheric anomaly field."""
    noise = rng.standard_normal((h, w)) if rng is not None else np.random.randn(h, w)
    return gaussian_filter(noise, sigma=smoothness)


def generate_dummy_dataset(
    n_samples: int,
    spatial_size: tuple,
    variables: list,
    var_meta: dict,
    num_classes: int = 12,
    seed: int = 42,
):
    """
    Generate synthetic multi-variable climate fields with realistic latitudinal
    structure, spatial autocorrelation, and seasonal cycles, plus norm_stats.
    """
    rng = np.random.default_rng(seed)
    h, w = spatial_size
    n_channels = len(variables)

    lat_grid = np.linspace(-np.pi / 2, np.pi / 2, h)[:, None]
    lon_grid = np.linspace(0, 2 * np.pi, w)[None, :]
    cos_lat = np.cos(lat_grid)

    raw_data = np.zeros((n_samples, n_channels, h, w), dtype=np.float32)
    labels = np.zeros(n_samples, dtype=np.int64)

    for i in range(n_samples):
        month = i % num_classes
        labels[i] = month
        phase = 2.0 * np.pi * month / num_classes

        for c, var in enumerate(variables):
            v_lower = var.lower()
            anomaly = make_spatially_correlated_field(h, w, smoothness=3.0 + 0.5 * c, rng=rng)
            wave = 0.25 * np.sin(2 * lon_grid + phase) * cos_lat

            if "tas" in v_lower or "temp" in v_lower:
                # Temperature-like field: warmer equator, cooler poles, seasonal NH/SH tilt
                seasonal_tilt = 12.0 * np.sin(phase - np.pi / 3) * np.sin(lat_grid)
                field = 260.0 + 38.0 * cos_lat + seasonal_tilt + 4.5 * anomaly + 3.0 * wave
            elif "pr" in v_lower or "precip" in v_lower:
                # Precipitation-like field: tropical ITCZ rainbelt + mid-lat storm tracks, >= 0
                itcz_shift = 0.22 * np.sin(phase - np.pi / 4)
                rain_belt = np.exp(-((lat_grid - itcz_shift) / 0.45) ** 2)
                storm_tracks = 0.45 * np.exp(-((np.abs(lat_grid) - 0.85) / 0.3) ** 2)
                raw_pr = np.maximum(0.0, 1.2e-4 * (rain_belt + storm_tracks) + 3.5e-5 * anomaly + 1.5e-5 * wave)
                field = raw_pr
            else:
                # Generic climate variable
                seasonal_shift = 1.5 * np.sin(phase + c * np.pi / 2)
                field = anomaly + seasonal_shift + 0.5 * cos_lat

            raw_data[i, c] = field.astype(np.float32)

    # Shuffle sample order before splitting so splits get balanced months
    perm = rng.permutation(n_samples)
    raw_data = raw_data[perm]
    labels = labels[perm]

    # Normalize each channel independently to [-1, 1] and record norm_stats
    norm_data = np.empty_like(raw_data)
    norm_stats = {}
    for c, var in enumerate(variables):
        c_min = float(raw_data[:, c].min())
        c_max = float(raw_data[:, c].max())
        norm_data[:, c] = 2.0 * (raw_data[:, c] - c_min) / (c_max - c_min + 1e-8) - 1.0
        meta = var_meta.get(var, {})
        norm_stats[var] = {
            "min": c_min,
            "max": c_max,
            "units": str(meta.get("units", "units")),
            "display_units": str(meta.get("display_units", meta.get("units", "units"))),
            "long_name": str(meta.get("long_name", var)),
        }

    return norm_data, labels, norm_stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--num_samples", type=int, default=1200)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg, model_cfg = cfg["data"], cfg["model"]

    spatial_size = tuple(data_cfg["spatial_size"])
    variables = data_cfg["variables"]
    var_meta = data_cfg.get("variable_metadata", {})
    num_classes = model_cfg.get("num_classes", 12)
    seed = cfg["train"].get("seed", 42)

    print(f"Generating {args.num_samples} structured synthetic samples "
          f"({len(variables)} vars: {variables}, grid: {spatial_size}, {num_classes} months)...")

    full_data, full_labels, norm_stats = generate_dummy_dataset(
        args.num_samples, spatial_size, variables, var_meta, num_classes, seed=seed
    )
    norm_stats["_spatial"] = {
        "lat_range": list(data_cfg.get("lat_range", [-90.0, 90.0])),
        "lon_range": list(data_cfg.get("lon_range", [0.0, 360.0])),
    }

    n = full_data.shape[0]
    n_train = int(n * data_cfg["train_split"])
    n_val = int(n * data_cfg["val_split"])

    splits = {
        "train": (full_data[:n_train], full_labels[:n_train]),
        "val": (full_data[n_train:n_train + n_val], full_labels[n_train:n_train + n_val]),
        "test": (full_data[n_train + n_val:], full_labels[n_train + n_val:]),
    }

    os.makedirs(data_cfg["processed_dir"], exist_ok=True)
    for split_name, (split_data, split_labels) in splits.items():
        split_path = os.path.join(data_cfg["processed_dir"], split_name)
        os.makedirs(split_path, exist_ok=True)
        np.save(os.path.join(split_path, "data.npy"), split_data)
        np.save(os.path.join(split_path, "labels.npy"), split_labels)
        print(f"  saved {split_name}: {split_data.shape}, labels {split_labels.shape} -> {split_path}/")

    stats_path = os.path.join(data_cfg["processed_dir"], "norm_stats.yaml")
    with open(stats_path, "w") as f:
        yaml.safe_dump(norm_stats, f, sort_keys=False)
    print(f"  saved normalization stats -> {stats_path}")


if __name__ == "__main__":
    main()
