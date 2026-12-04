"""
data_preprocessing.py

Converts raw CMIP6 NetCDF files (in data/raw/) into normalized numpy arrays
ready for GAN / WGAN-GP training, saved into data/processed/{train,val,test}/.
Also writes data/processed/norm_stats.yaml with per-variable min/max bounds,
units, long names, and spatial coordinate bounds for physical denormalization
and CSV export.

Usage:
    python -m src.data_preprocessing --config configs/config.yaml
"""

import argparse
import glob
import os
from collections import defaultdict

import numpy as np
import xarray as xr
import yaml


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_cmip6_files(raw_dir: str, variables: list) -> xr.Dataset:
    """
    Load and merge all NetCDF files found in raw_dir.
    Groups files by variable first (concatenating multi-file time chunks per
    variable), then merges across variables on matching coordinates so separate
    per-variable files (e.g. tas_*.nc and pr_*.nc) align properly instead of
    introducing NaNs.
    """
    nc_files = sorted(glob.glob(os.path.join(raw_dir, "*.nc")))
    if not nc_files:
        raise FileNotFoundError(
            f"No .nc files found in '{raw_dir}'. Download CMIP6 data using "
            f"src/download_from_cloud.py or place .nc files there."
        )

    per_var_slices = defaultdict(list)
    for fpath in nc_files:
        ds = xr.open_dataset(fpath)
        found = [v for v in variables if v in ds.variables]
        if not found:
            print(f"[warn] {fpath} contains none of {variables}, skipping.")
            continue
        for v in found:
            per_var_slices[v].append(ds[[v]])

    if not per_var_slices:
        raise ValueError(f"None of the requested variables {variables} were found in {raw_dir}.")

    merged_vars = []
    for v in variables:
        if v not in per_var_slices:
            print(f"[warn] Variable '{v}' not found in any NetCDF file.")
            continue
        slices = per_var_slices[v]
        if len(slices) > 1:
            v_ds = xr.concat(slices, dim="time").sortby("time")
        else:
            v_ds = slices[0]
        merged_vars.append(v_ds)

    combined = xr.merge(merged_vars, join="inner") if len(merged_vars) > 1 else merged_vars[0]
    return combined


def extract_month_labels(ds: xr.Dataset) -> np.ndarray:
    """Extract 0-11 calendar month index from the dataset's time coordinate."""
    if "time" not in ds.coords:
        n_time = ds.sizes.get("time", 0)
        print("[warn] No 'time' coordinate found — using all-zero month labels.")
        return np.zeros(n_time, dtype=np.int64)

    try:
        months = ds["time"].dt.month.values
        return (months - 1).astype(np.int64)
    except (TypeError, AttributeError):
        n_time = ds.sizes.get("time", 0)
        print("[warn] Could not parse month from time coordinate — using all-zero month labels.")
        return np.zeros(n_time, dtype=np.int64)


def _fill_nans_per_slice(data: np.ndarray) -> np.ndarray:
    """Fill NaNs with per-timestep spatial mean (or 0.0) before regridding."""
    out = data.astype(np.float32, copy=True)
    if not np.isnan(out).any():
        return out
    for i in range(out.shape[0]):
        nan_mask = np.isnan(out[i])
        if nan_mask.all():
            out[i] = 0.0
        elif nan_mask.any():
            out[i, nan_mask] = float(np.nanmean(out[i]))
    return out


def regrid_to_fixed_size(data: np.ndarray, target_size: tuple) -> np.ndarray:
    """Resize each 2D lat/lon slice to a fixed (H, W) grid via bilinear interpolation."""
    from scipy.ndimage import zoom

    data = _fill_nans_per_slice(data)
    h, w = data.shape[-2], data.shape[-1]
    target_h, target_w = target_size
    if (h, w) == (target_h, target_w):
        return data

    zoom_factors = (target_h / h, target_w / w)
    out = np.empty((data.shape[0], target_h, target_w), dtype=np.float32)
    for i in range(data.shape[0]):
        out[i] = zoom(data[i], zoom_factors, order=1)
    return out


def normalize(data: np.ndarray) -> tuple:
    """Min-max normalize to [-1, 1] matching generator Tanh output."""
    data_min = float(np.nanmin(data))
    data_max = float(np.nanmax(data))
    normalized = 2.0 * (data - data_min) / (data_max - data_min + 1e-8) - 1.0
    normalized = np.nan_to_num(normalized, nan=0.0).clip(-1.0, 1.0)
    return normalized.astype(np.float32), {"min": data_min, "max": data_max}


def extract_spatial_bounds(ds: xr.Dataset, data_cfg: dict) -> dict:
    """Detect lat/lon coordinate bounds from dataset or fall back to config."""
    lat_range = list(data_cfg.get("lat_range", [-90.0, 90.0]))
    lon_range = list(data_cfg.get("lon_range", [0.0, 360.0]))

    for lat_name in ("lat", "latitude", "y"):
        if lat_name in ds.coords:
            vals = ds.coords[lat_name].values
            lat_range = [float(np.min(vals)), float(np.max(vals))]
            break

    for lon_name in ("lon", "longitude", "x"):
        if lon_name in ds.coords:
            vals = ds.coords[lon_name].values
            lon_range = [float(np.min(vals)), float(np.max(vals))]
            break

    return {"lat_range": lat_range, "lon_range": lon_range}


def split_indices(n_samples: int, train_split: float, val_split: float, seed: int):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n_samples)
    n_train = int(n_samples * train_split)
    n_val = int(n_samples * val_split)
    return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    var_meta = data_cfg.get("variable_metadata", {})

    print("Loading CMIP6 data...")
    ds = load_cmip6_files(data_cfg["raw_dir"], data_cfg["variables"])
    month_labels = extract_month_labels(ds)
    print(f"Extracted {len(month_labels)} month labels "
          f"(distribution: {np.bincount(month_labels, minlength=12)})")

    spatial_bounds = extract_spatial_bounds(ds, data_cfg)
    channel_arrays = []
    norm_stats = {"_spatial": spatial_bounds}

    for var in data_cfg["variables"]:
        if var not in ds.variables:
            continue
        da = ds[var]
        arr = da.values
        if arr.ndim > 3:
            # Squeeze singleton level/height dims if present
            arr = np.squeeze(arr)
        arr = regrid_to_fixed_size(arr, tuple(data_cfg["spatial_size"]))
        arr, stats = normalize(arr)

        meta = var_meta.get(var, {})
        stats["units"] = str(da.attrs.get("units", meta.get("units", "unknown")))
        stats["long_name"] = str(da.attrs.get("long_name", meta.get("long_name", var)))
        stats["display_units"] = str(meta.get("display_units", stats["units"]))
        norm_stats[var] = stats

        channel_arrays.append(arr)
        print(f"  processed '{var}': {arr.shape}, range=[{stats['min']:.4g}, {stats['max']:.4g}] {stats['units']}")

    full_tensor = np.stack(channel_arrays, axis=1)
    print(f"Final tensor shape: {full_tensor.shape}")

    train_idx, val_idx, test_idx = split_indices(
        full_tensor.shape[0],
        data_cfg["train_split"],
        data_cfg["val_split"],
        seed=cfg["train"]["seed"],
    )

    os.makedirs(data_cfg["processed_dir"], exist_ok=True)
    for split_name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        split_path = os.path.join(data_cfg["processed_dir"], split_name)
        os.makedirs(split_path, exist_ok=True)
        np.save(os.path.join(split_path, "data.npy"), full_tensor[idx])
        np.save(os.path.join(split_path, "labels.npy"), month_labels[idx])
        print(f"  saved {split_name}: {full_tensor[idx].shape} -> {split_path}/")

    stats_path = os.path.join(data_cfg["processed_dir"], "norm_stats.yaml")
    with open(stats_path, "w") as f:
        yaml.safe_dump(norm_stats, f, sort_keys=False)
    print(f"Saved normalization stats to {stats_path}")
    print("Preprocessing complete.")


if __name__ == "__main__":
    main()
